"""马赛克（像素化）区域检测。

原理（对应 Jasna 的“找出马赛克”那一步，但用纯信号处理实现，不需要额外检测模型）：

    像素化 = 把画面切成 s×s 的格子，每格填成同一个均值颜色。于是该区域同时满足：
      1) 强阶跃只出现在 s 的整数倍格线上（格线周期性）；
      2) 每一步格子内部完全死平 —— 用“块均值重建”后残差≈0；
      3) 格线两侧是硬阶跃，方块边对比明显。

    单看“格线占比”会把平涂画面上的单根长边误判成马赛克，所以这里把
    **块内残差≈0** 和 **强阶跃只在格线上** 两个条件叠加，并且置信度按
    “满足条件的面积”给分，而不是按单点最大值。

流程：
    A. 用强阶跃直方图估出 s 的相位（对背景纹理不敏感）；
    B. 逐候选 s 算“合格区域”面积 -> 置信度，选出最可信的 s；
    C. 生成蒙版：形态学清理 + 连通域过滤 + 块对齐 + 外扩；
    D. 约数消歧：12 的码块容易被 6 抢先命中，用重建残差把真实尺寸找回来。
"""
from __future__ import annotations

import math

import numpy as np

from .utils import box_blur_2d, clamp_box, mask_from_boxes

try:  # scipy 在 ComfyUI 环境里基本都有；没有时自动降级
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


# 像素化格子可以是任意整数尺寸：AI 出图/视频常把低分辨率马赛克放大，格子会落在
# 30~60 这类“非标准值”上（实测 38、42 都见过），所以不再用离散候选表，而是
# 在 [BLOCK_MIN, BLOCK_MAX] 上逐 lag 扫一遍自相关尖峰。
BLOCK_MIN = 5
BLOCK_MAX = 128

# 强阶跃阈值（0~1 浮点图，约 5/255）
STEP_TAU = 0.02

# 块内残差上限：像素化块内部应该几乎完全平坦
FLAT_TOL = 0.030

# 合格面积达到画面 1% 即认为置信度满分
AREA_REF = 0.01

MIN_CONFIDENCE = 0.38

# 投影剖面里参与自相关的梯度上限：压掉背景里的零星强边，保留码块之间的整条阶跃
STEP_CLIP = 0.10

# 投影自相关 lag=s 处的“局部尖峰”最小强度
PERIOD_MIN = 0.06

# 合格面积低于该值时就认为投影相位可能跑偏，需要实测几个备选相位
Q_RETRY_AREA = 0.002

_RNG = np.random.default_rng(20261128)


def _rng():
    return _RNG


# --------------------------------------------------------------------------
# 相位 / 证据图
# --------------------------------------------------------------------------

def _acf_curve(profile: np.ndarray, max_lag: int) -> np.ndarray:
    """一次 FFT 求出投影剖面 0..max_lag 的自相关（等价于逐 lag 的内积均值）。"""
    p = np.asarray(profile, dtype=np.float64)
    n = p.size
    out = np.zeros(max_lag + 1, dtype=np.float64)
    if n < 4:
        return out
    p = p - p.mean()
    var = float((p * p).mean())
    if var <= 1e-12:
        return out
    size = 1
    while size < 2 * n:
        size <<= 1
    f = np.fft.rfft(p, size)
    ac = np.fft.irfft(f * np.conj(f), size)[: max_lag + 1]
    lags = np.arange(out.size)
    overlap = np.maximum(n - lags, 1)
    out = ac / (overlap * var)
    out[0] = 1.0
    return out


def _period_spikes(profile: np.ndarray, max_lag: int) -> dict:
    """把自相关曲线转成“每个 lag 的局域尖峰强度” {lag: score}。

    像素化区域会在每条格线上留下等间距的强阶跃，剖面自相关因此在 lag=s 上冒尖；
    自然纹理只会单调衰减。用 k 处减去左右邻居的均值，把“整体相关性强”与
    “只在这个周期上强”区分开。
    """
    ac = _acf_curve(profile, max_lag + 2)
    scores = {}
    for k in range(2, max_lag + 1):
        # 末尾几个 lag 的右邻居会被截断成 0，尖峰会虚高，所以多算两格再丢弃尾部
        left = ac[k - 1]
        right = ac[k + 1]
        scores[k] = float(ac[k] - 0.5 * (left + right))
    return scores



def _grid_axes(n: int, s: float, phase: float) -> np.ndarray:
    """一维格子编号：边界在 phase + k*s 处（s 允许小数，用来吸收缩放带来的漂移）。"""
    idx = np.floor((np.arange(n, dtype=np.float64) - float(phase)) / float(s)).astype(np.int64)
    return idx - idx.min()


def _block_recon(gray: np.ndarray, s: float, phase_x: float, phase_y: float) -> np.ndarray:
    """按 s 与相位做“格内均值 -> 铺回原尺寸”，得到像素化重建图。

    s 用浮点数：像素化图被整体缩放/放大过（很常见）时，格子间距不是整数，
    用整数 s 会在画幅另一端累积 1~2 像素的相位漂移，格线判据随之失效。
    """
    h, w = gray.shape
    s = max(1e-3, float(s))
    cy = _grid_axes(h, s, phase_y)
    cx = _grid_axes(w, s, phase_x)
    nx = int(cx.max()) + 1
    idx = (cy[:, None] * nx + cx[None, :]).ravel()
    total = np.bincount(idx, weights=gray.ravel(), minlength=int(cy.max() + 1) * nx)
    count = np.bincount(idx, minlength=int(cy.max() + 1) * nx)
    means = (total / np.maximum(count, 1)).astype(np.float32)
    return means[idx].reshape(h, w)


def _maps(gray: np.ndarray, s: float, phase_x: float, phase_y: float):
    """返回 (gridness, total, resid)。"""
    h, w = gray.shape
    s = max(1e-3, float(s))
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        dx[:, 1:] = np.abs(np.diff(gray, axis=1))
    if h > 1:
        dy[1:, :] = np.abs(np.diff(gray, axis=0))

    cx = _grid_axes(w, s, phase_x)
    cy = _grid_axes(h, s, phase_y)
    # 边界两侧各放宽 B 像素：像素化图被缩放 / JPEG 压过之后，原本的硬阶跃会摊成
    # 2~3 像素的斜坡，只认“正好压在格线上”的那一列会把 70% 的边缘能量漏掉。
    # 放宽的宽度必须很小且与 s 基本无关：一旦按 s 同比放大，2s / 3s 这类倍频
    # 会因为覆盖面更宽而拿到更高的“合格面积”，把真实周期顶掉。
    # 小格子（s<=9）本来就是清晰硬边，不放宽，否则 6 px 的假格子会被一起放过。
    band = 0 if s <= 9 else (1 if s < 32 else 2)
    col_on = np.zeros(w, dtype=np.float32)
    row_on = np.zeros(h, dtype=np.float32)
    px_b = np.nonzero(cx[1:] != cx[:-1])[0] + 1
    py_b = np.nonzero(cy[1:] != cy[:-1])[0] + 1
    for p in px_b:
        col_on[max(0, p - band): min(w, p + band + 1)] = 1.0
    for p in py_b:
        row_on[max(0, p - band): min(h, p + band + 1)] = 1.0

    k = int(max(3, round(2 * s + 1)))
    on = box_blur_2d(dx * col_on[None, :], k) + box_blur_2d(dy * row_on[:, None], k)
    total = box_blur_2d(dx, k) + box_blur_2d(dy, k)
    gridness = on / np.maximum(total, 1e-6)

    recon = _block_recon(gray, s, phase_x, phase_y)
    resid = np.abs(gray - recon)
    return gridness, total, resid


def _qualified_mask(gray, s, px, py, grid_thr=0.50):
    g, total, resid = _maps(gray, s, px, py)
    q = (g >= grid_thr) & (resid <= FLAT_TOL) & ((total * s) >= (2.0 * STEP_TAU))
    return q, g, total, resid


def _q_area(gray, s, px, py) -> float:
    """给定 s 与相位时“合格像素”占全画面的比例 —— 相位是否正确的最直接证据。"""
    q, _, _, _ = _qualified_mask(gray, s, px, py)
    return float(q.mean())


# --------------------------------------------------------------------------
# 相位精修：像素化块内部必须等于块均值，哪个相位让残差最小就是它
# --------------------------------------------------------------------------

def _profile_phase(profile: np.ndarray, s: int) -> int:
    """投影剖面上相位能量最大的位置（剖面比像素左移一格，0 号对应列 1）。"""
    e = np.zeros(profile.size + 1, dtype=np.float64)
    e[1:] = np.maximum(profile, 0.0)
    sums = [float(e[p::s].sum()) for p in range(s)]
    return int(np.argmax(sums))

def estimate_grid(gray: np.ndarray, block_size: int = 0):
    """估计像素化块尺寸与相位，返回 dict(scale, phase_x, phase_y, confidence, per_scale)。

    尺寸：先在梯度投影剖面上做自相关，找“等间距尖峰”——像素化区域的格线会在
    某个 lag 上冒出明显的局域极大值，自然纹理只会单调衰减，因此不依赖全局阶跃
    浓度，纹理会多的照片也不会被稀释。
    相位：先取投影剖面能量最大的相位，再用“合格面积”实测校验；面积几乎为零时
    才试少量备选相位（JPEG 的 8×8 网格会把峰值拉到半周期或四分之一周期）。
    """
    gray = np.asarray(gray, dtype=np.float32)
    if gray.ndim != 2 or gray.shape[0] < 8 or gray.shape[1] < 8:
        return {"scale": 0, "phase_x": 0, "phase_y": 0, "confidence": 0.0, "per_scale": {}}

    dx = np.abs(np.diff(gray, axis=1)).astype(np.float32)
    dy = np.abs(np.diff(gray, axis=0)).astype(np.float32)

    prof_x = np.minimum(dx, STEP_CLIP).sum(axis=0).astype(np.float64)
    prof_y = np.minimum(dy, STEP_CLIP).sum(axis=1).astype(np.float64)

    fixed = bool(block_size and int(block_size) >= 2)
    max_lag = int(min(BLOCK_MAX, max(BLOCK_MIN + 1, min(gray.shape) // 3)))
    if fixed:
        max_lag = max(max_lag, int(block_size) + 2)

    sx_all = _period_spikes(prof_x, max_lag)
    sy_all = _period_spikes(prof_y, max_lag)
    scores = {s: (sx_all.get(s, 0.0), sy_all.get(s, 0.0))
              for s in range(BLOCK_MIN, max_lag + 1)}

    if fixed:
        s_fix = int(block_size)
        scores.setdefault(s_fix, (sx_all.get(s_fix, 0.0), sy_all.get(s_fix, 0.0)))
        shortlist = [s_fix]
    else:
        ranked = sorted(scores.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
        top_score = ranked[0][1][0] + ranked[0][1][1]
        shortlist = [s for s, (sx, sy) in ranked
                     if max(sx, sy) >= PERIOD_MIN
                     and (sx + sy) >= 0.5 * max(top_score, 1e-6)][:3]
        # 真实周期 s 的自相关在 2s / 3s 上同样会尖；块均值重建能区分二者
        # （2s 上会留下残差），所以把倍频一并纳入候选，交给合格面积裁决。
        for mult in (2, 3):
            if not shortlist:
                break
            m = shortlist[0] * mult
            if 0 < m <= max_lag and m not in shortlist:
                shortlist.append(m)

    per_scale = {}
    best = None
    for s in shortlist:
        sx, sy = scores.get(s, (0.0, 0.0))
        px = _profile_phase(prof_x, s)
        py = _profile_phase(prof_y, s)

        area = _q_area(gray, s, px, py)
        # 投影相位通常就是对的；只有合格面积几乎为零时才怀疑相位跑偏
        # （JPEG 的 8×8 网格会让峰值落到半个周期，压缩抹边会让峰值偏一格），
        # 这时把少量备选相位按“合格面积”实测一遍，取最大的。
        if area < Q_RETRY_AREA:
            cands = [(px + 1, py), (px - 1, py), (px, py + 1), (px, py - 1)]
            if s % 2 == 0:
                cands += [(px + s // 2, py + s // 2), (px + s // 2, py), (px, py + s // 2)]
            if s % 4 == 0:
                q4 = s // 4
                cands += [(px - q4, py - q4), (px + q4, py + q4),
                          (px - q4, py + q4), (px + q4, py - q4),
                          (px - q4, py), (px + q4, py), (px, py - q4), (px, py + q4)]
            seen = set()
            for cx_, cy_ in cands:
                cx_ %= s
                cy_ %= s
                if (cx_, cy_) in seen:
                    continue
                seen.add((cx_, cy_))
                a = _q_area(gray, s, cx_, cy_)
                if a > area + 1e-5:
                    area, px, py = a, cx_, cy_

        conf = math.sqrt(min(1.0, area / AREA_REF))
        per_scale[s] = {"conf": conf, "phx": int(px), "phy": int(py),
                        "cx": round(sx, 4), "cy": round(sy, 4), "area": round(area, 5)}
        # 排序用**原始合格面积**而不是封顶后的 conf：真码区动辄几十个百分点，
        # 用 conf 会让 2s / 3s 倍频同样满分，再被“同分取大”顶掉真实周期。
        if best is None or area > best[0] + 1e-6 or (abs(area - best[0]) <= 1e-6 and s > best[1]):
            best = (area, s, px, py)

    if best is None:
        return {"scale": 0, "phase_x": 0, "phase_y": 0, "confidence": 0.0, "per_scale": per_scale}

    area_best, s, px, py = best
    conf = math.sqrt(min(1.0, float(area_best) / AREA_REF))
    # 整数周期 -> 浮点周期（吸收缩放造成的格距漂移），只有合格面积明显变大才采纳
    area0 = float(per_scale.get(s, {}).get("area", 0.0))
    area2, s2, px2, py2 = _refine_grid(gray, s, px, py, area0)
    if area2 > area0 * 1.02:
        conf = math.sqrt(min(1.0, area2 / AREA_REF))
        s, px, py = s2, px2, py2
        per_scale[s] = {"conf": conf, "phx": px, "phy": py,
                        "cx": 0.0, "cy": 0.0, "area": round(area2, 5)}
    return {"scale": float(s), "phase_x": float(px), "phase_y": float(py),
            "confidence": float(conf), "per_scale": per_scale}


def _refine_grid(gray, s, px, py, area0):
    """把整数周期细化为浮点周期：像素化图被缩放过后，格距常是 37.9 这种小数。

    只在 ±1 px 内粗搜 + 0.1 步长细搜，避免把 8 px 的码格“优化”成 6.8 这种
    只在小尺度上凑出来的假周期；相位只在合格面积很小时才补试。
    """
    best = (float(area0), float(s), float(px), float(py))
    if area0 <= 0:
        return best

    def try_one(cs, cx_, cy_):
        nonlocal best
        a = _q_area(gray, cs, cx_, cy_)
        if a > best[0] + 1e-6:
            best = (a, float(cs), float(cx_), float(cy_))

    coarse = [float(s) + d for d in (-1.0, -0.5, 0.5, 1.0)]
    for cs in coarse:
        if cs >= 3:
            try_one(cs, px, py)
    if best[1] != float(s):
        fine_base = best[1]
        for d in (-0.1, 0.1):
            if fine_base + d >= 3:
                try_one(fine_base + d, px, py)
    if best[0] >= 0.02:
        return best
    s2, px2, py2 = best[1], best[2], best[3]
    for dpx in (-1, 0, 1):
        for dpy in (-1, 0, 1):
            if dpx == 0 and dpy == 0:
                continue
            try_one(s2, px2 + dpx, py2 + dpy)
    return best


def refine_scale(gray: np.ndarray, info: dict, mask: np.ndarray, max_residual: float = 0.015) -> dict:
    """消歧：真实块尺寸可能被检测成它的约数。取“重建残差仍≈0 的最大尺寸”。"""
    per_scale = info.get("per_scale") or {}
    if not per_scale or mask is None or float(mask.sum()) <= 0:
        return info
    best_conf = max(v["conf"] for v in per_scale.values())
    m = mask > 0.5
    for s in sorted(per_scale.keys(), reverse=True):
        item = per_scale[s]
        if item["conf"] <= 0 or item["conf"] < max(0.25, 0.5 * best_conf):
            continue
        rec = _block_recon(gray, s, item["phx"], item["phy"])
        if float(np.abs(gray - rec)[m].mean()) > max_residual:
            continue
        if int(s) != int(info.get("scale", 0)):
            info = dict(info)
            info["refined_from"] = int(info.get("scale", 0))
            info["scale"] = int(s)
            info["phase_x"] = int(item["phx"])
            info["phase_y"] = int(item["phy"])
        return info
    return info


# --------------------------------------------------------------------------
# 蒙版 / 框
# --------------------------------------------------------------------------

def _clean_mask(binary: np.ndarray, s: float, min_area: int) -> np.ndarray:
    m = (binary > 0).astype(np.uint8)
    if _ndi is None:
        return m
    k = max(3, int(round(float(s))) + 1)
    m = _ndi.binary_closing(m, structure=np.ones((k, k), dtype=bool))
    m = _ndi.binary_fill_holes(m).astype(np.uint8)
    lab, n = _ndi.label(m)
    if n > 1:
        areas = _ndi.sum(m, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=np.uint8)
        for i, a in enumerate(areas, start=1):
            if a >= float(min_area):
                keep[i] = 1
        m = keep[lab]
    return m.astype(np.uint8)


def _align_to_grid(v0: int, v1: int, s: float, phase: float, limit: int):
    s = max(1e-3, float(s))
    lo = int(math.floor((v0 - phase) / s)) * s + phase
    hi = int(math.ceil((v1 - phase) / s)) * s + phase
    return max(0, min(limit, int(lo))), max(0, min(limit, int(hi)))


def mask_to_boxes(mask: np.ndarray, s: float = 1, phase_x: float = 0, phase_y: float = 0,
                  expand: int = 0, min_area: int = 0, max_regions: int = 16):
    """连通域 -> 块对齐、可外扩的矩形框列表（按面积降序）。"""
    m = (np.asarray(mask) > 0.5)
    h, w = m.shape[:2]
    raw = []

    if _ndi is None:
        ys, xs = np.nonzero(m)
        if ys.size:
            raw.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, ys.size])
    else:
        lab, n = _ndi.label(m)
        if n == 0:
            return []
        objs = _ndi.find_objects(lab)
        areas = _ndi.sum(m, lab, index=np.arange(1, n + 1))
        for i, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            area = float(areas[i - 1])
            if area < float(max(min_area, 1)):
                continue
            raw.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop, area])

    out = []
    for x0, y0, x1, y1, area in raw:
        x0, x1 = _align_to_grid(x0, x1, s, phase_x, w)
        y0, y1 = _align_to_grid(y0, y1, s, phase_y, h)
        # 多留半格：低对比块常被判据漏掉，宁可多盖一点再羽化回去
        pad = int(expand) + int(round(float(s))) // 2
        x0, y0 = x0 - pad, y0 - pad
        x1, y1 = x1 + pad, y1 + pad
        x0, x1 = _align_to_grid(max(0, x0), min(w, x1), s, phase_x, w)
        y0, y1 = _align_to_grid(max(0, y0), min(h, y1), s, phase_y, h)
        box = clamp_box([x0, y0, x1, y1], w, h)
        if box:
            out.append((area, box))

    out.sort(key=lambda t: t[0], reverse=True)
    return [b for _, b in out[: max(1, int(max_regions))]]


def _boxes_close(a, b, s: int) -> bool:
    """两个框是否属于同一片码区（低对比块会让连通域断开成几段）。"""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    gap = max(2, int(s))
    oy = min(ay1, by1) - max(ay0, by0)
    ox = min(ax1, bx1) - max(ax0, bx0)
    hmin = max(1, min(ay1 - ay0, by1 - by0))
    wmin = max(1, min(ax1 - ax0, bx1 - bx0))
    x_close = (bx0 - ax1 <= gap and ax0 - bx1 <= gap) and oy >= 0.4 * hmin
    y_close = (by0 - ay1 <= gap and ay0 - by1 <= gap) and ox >= 0.4 * wmin
    return x_close or y_close


def _merge_boxes(boxes, s: int):
    """把贴得近的框合并成一片码区；并限制合并后不要张成巨大的空框。"""
    def area(b):
        return max(1, (b[2] - b[0]) * (b[3] - b[1]))

    items = [tuple(int(v) for v in b) for b in boxes]
    changed = True
    while changed and len(items) > 1:
        changed = False
        out = []
        while items:
            a = items.pop(0)
            i = 0
            while i < len(items):
                b = items[i]
                union = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                # 合并后包围盒面积不应远大于两者之和，否则说明只是“链式”串成一大片
                if _boxes_close(a, b, s) and area(union) <= 1.8 * (area(a) + area(b)):
                    items.pop(i)
                    a = union
                    changed = True
                else:
                    i += 1
            out.append(a)
        items = out
    return items


def _validate_box(gray, box, s, recon, gridness):
    x0, y0, x1, y1 = box
    if (x1 - x0) < 2 * s or (y1 - y0) < 2 * s:
        return False
    resid = np.abs(gray[y0:y1, x0:x1] - recon[y0:y1, x0:x1])
    g = gridness[y0:y1, x0:x1]
    # JPEG / 视频编码会把方块边抹成渐变，块内残差和格线覆盖率都会掉一截，
    # 因此阈值放宽到“明显好于背景”即可，宁可放过也不要把真码区丢掉。
    if float((resid <= FLAT_TOL).mean()) < 0.40:
        return False
    if float((g >= 0.45).mean()) < 0.30:
        return False
    patch = gray[y0:y1, x0:x1]
    sh = max(1, int(round(float(s))))
    step = 0.0
    if patch.shape[1] > sh:
        step = float(np.abs(patch[:, sh:] - patch[:, :-sh]).mean())
    if patch.shape[0] > sh:
        step = max(step, float(np.abs(patch[sh:, :] - patch[:-sh, :]).mean()))
    if step < 0.03:
        return False
    # 整块重建后的“块颜色离散度”：纯白边/纯色平涂的块几乎一样，码区不会
    if float(np.std(recon[y0:y1, x0:x1])) < 0.020:
        return False
    return True


def build_mask(gray: np.ndarray, s: float, phase_x: float, phase_y: float, sensitivity: float = 0.5,
               min_area: int = 64, expand: int = 8, max_regions: int = 16):
    """按已估计的网格生成蒙版与框。"""
    gray = np.asarray(gray, dtype=np.float32)
    h, w = gray.shape[:2]
    if float(s) < 2.0:
        return np.zeros((h, w), dtype=np.float32), []
    thr = float(np.clip(0.80 - 0.38 * float(sensitivity), 0.34, 0.85))

    gridness, total, resid = _maps(gray, s, phase_x, phase_y)
    m = (gridness >= thr) & (resid <= FLAT_TOL) & ((total * s) >= (2.0 * STEP_TAU))
    m = _clean_mask(m, s, min_area)

    boxes = mask_to_boxes(m, s=s, phase_x=phase_x, phase_y=phase_y,
                          expand=expand, min_area=min_area, max_regions=max_regions * 2)
    recon = _block_recon(gray, s, phase_x, phase_y)

    def _box_ok(b) -> bool:
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        # 至少 2.5 个格：“一片码区”不可能只有一条单格带
        if min(bw, bh) < 2.5 * float(s):
            return False
        # 大面积误判（白边环、整幅平涂）没有意义，也绝不该整块重画；
        # 整幅马赛克是合法目标，但它必须被蒙版真正填满
        fill = float(m[y0:y1, x0:x1].mean())
        if float(bw * bh) > 0.60 * float(h * w) and fill < 0.45:
            return False
        # 蒙版必须真的填满框：白边/纯色框是“细环”，填充率极低
        if fill < 0.18:
            return False
        return _validate_box(gray, b, s, recon, gridness)

    boxes = [b for b in boxes if _box_ok(b)]
    # 校验通过后再合并：低对比方块会让同一片码区断成几段，合并后回贴更完整
    boxes = _merge_boxes(boxes, s)
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    boxes = boxes[: max(1, int(max_regions))]

    if not boxes:
        return np.zeros((h, w), dtype=np.float32), []
    return mask_from_boxes((h, w), boxes), boxes


def detect(gray, sensitivity: float = 0.5, block_size: int = 0,
           min_area: int = 64, expand: int = 8, max_regions: int = 16):
    """一步到位：先跑“量化小块+点阵”检测（判旋转/纯色量化），失败再退回 ACF 周期法。

    参数 `gray` 允许是 (H,W,3) 的 RGB 或 (H,W) 的灰度；RGB 才能识别“只有颜色被
    量化”的马赛克。
    """
    img = np.asarray(gray, dtype=np.float32)
    if img.ndim == 3:
        gray2d = img[..., :3].mean(axis=2) if img.shape[2] >= 3 else img[..., 0]
    else:
        gray2d = img

    empty = {
        "scale": 0, "phase_x": 0, "phase_y": 0,
        "confidence": 0.0,
        "mask": np.zeros(gray2d.shape, dtype=np.float32),
        "boxes": [],
        "per_scale": {},
    }

    # ---- 引擎 B：ACF 周期法（轴对齐、压缩噪声大的码区，精度最高）----
    h, w = gray2d.shape[:2]
    info = estimate_grid(gray2d, block_size=block_size)
    empty["confidence"] = float(info["confidence"])
    empty["per_scale"] = info.get("per_scale", {})
    if info["confidence"] >= MIN_CONFIDENCE and info["scale"] > 0:
        # 先用“合格区域”把真实块尺寸定下来（约数消歧），再建最终蒙版
        if not block_size:
            q, _, _, _ = _qualified_mask(gray2d, info["scale"], info["phase_x"], info["phase_y"])
            if float(q.sum()) >= float(min_area):
                info = refine_scale(gray2d, info, q.astype(np.float32))
        mask, boxes = build_mask(gray2d, info["scale"], info["phase_x"], info["phase_y"],
                                 sensitivity=sensitivity, min_area=min_area,
                                 expand=expand, max_regions=max_regions)
        if boxes:
            info["mask"] = mask
            info["boxes"] = boxes
            info["engine"] = "grid"
            return info

    # ---- 引擎 A：量化小块 + 点阵拟合（旋转无关、能认纯色量化码区）----
    # ACF 找不到（或找到的框被“白边/平涂”校验打回）时才走这里：
    # 轴对齐的码区交给 B 更准，B 失效的旋转/纯色码区由 A 兜底。
    if not block_size:
        try:
            from .blocky import detect_blocky
            rb = detect_blocky(img, sensitivity=sensitivity, min_area=min_area,
                               expand=expand, max_regions=max_regions)
        except Exception:
            rb = None
        if rb and rb.get("boxes") and float(rb.get("confidence", 0.0)) >= 0.5:
            rb["per_scale"] = {}
            rb["phase_x"] = 0.0
            rb["phase_y"] = 0.0
            return rb
    return empty


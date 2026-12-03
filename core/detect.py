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


BLOCK_CANDIDATES = (6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32)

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

def _profile_period_score(profile: np.ndarray, s: int) -> float:
    """投影剖面在 lag=s 处的自相关“局部尖峰”强度。

    像素化区域会在每条格线上留下连续的强阶跃，投影剖面因此出现等间距尖峰；
    自然纹理的自相关只会单调衰减，不会在某个特定 lag 上冒尖。
    """
    p = np.asarray(profile, dtype=np.float64)
    if p.size < 2 * s + 4:
        return 0.0
    p = p - p.mean()
    var = float((p * p).mean())
    if var <= 1e-12:
        return 0.0

    def acf(k: int) -> float:
        if k <= 0 or k >= p.size:
            return 0.0
        return float((p[k:] * p[:-k]).mean() / var)

    a = acf(s)
    left = acf(s - 1)
    right = acf(s + 1)
    return a - 0.5 * (left + right)


def _block_recon(gray: np.ndarray, s: int, phase_x: int, phase_y: int) -> np.ndarray:
    """按 s 与相位做“块均值 -> 重复上采样”，得到像素化重建图。"""
    h, w = gray.shape
    s = max(1, int(s))
    pl, pt = int(phase_x) % s, int(phase_y) % s
    g = np.pad(gray, ((pt, 0), (pl, 0)), mode="edge")
    ph, pw = g.shape
    H = int(math.ceil(ph / s)) * s
    W = int(math.ceil(pw / s)) * s
    g = np.pad(g, ((0, H - ph), (0, W - pw)), mode="edge")
    blocks = g.reshape(H // s, s, W // s, s).mean(axis=(1, 3))
    rec = np.repeat(np.repeat(blocks, s, axis=0), s, axis=1)
    return rec[pt:pt + h, pl:pl + w].astype(np.float32)


def _maps(gray: np.ndarray, s: int, phase_x: int, phase_y: int):
    """返回 (gridness, total, resid)。"""
    h, w = gray.shape
    s = max(1, int(s))
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        dx[:, 1:] = np.abs(np.diff(gray, axis=1))
    if h > 1:
        dy[1:, :] = np.abs(np.diff(gray, axis=0))

    xs = np.arange(w)
    ys = np.arange(h)
    col_on = ((xs % s) == (phase_x % s)).astype(np.float32)[None, :]
    row_on = ((ys % s) == (phase_y % s)).astype(np.float32)[:, None]

    k = int(max(3, 2 * s + 1))
    on = box_blur_2d(dx * col_on, k) + box_blur_2d(dy * row_on, k)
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
    candidates = [int(block_size)] if fixed else list(BLOCK_CANDIDATES)

    scores = {}
    for s in candidates:
        sx = _profile_period_score(prof_x, s)
        sy = _profile_period_score(prof_y, s)
        scores[s] = (sx, sy)

    if fixed:
        shortlist = candidates
    else:
        ranked = sorted(scores.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
        shortlist = [s for s, (sx, sy) in ranked
                     if max(sx, sy) >= PERIOD_MIN and (0.5 * (sx + sy)) >= 0.5 * max(
                         scores[ranked[0][0]][0] + scores[ranked[0][0]][1], 1e-6)][:2]

    per_scale = {}
    best = None
    for s in candidates:
        sx, sy = scores[s]
        if s not in shortlist:
            per_scale[s] = {"conf": 0.0, "phx": 0, "phy": 0, "cx": round(sx, 4),
                            "cy": round(sy, 4), "area": 0.0}
            continue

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
        if best is None or conf > best[0] + 1e-6 or (abs(conf - best[0]) <= 1e-6 and s > best[1]):
            best = (conf, s, px, py)

    if best is None:
        return {"scale": 0, "phase_x": 0, "phase_y": 0, "confidence": 0.0, "per_scale": per_scale}

    conf, s, px, py = best
    return {"scale": int(s), "phase_x": int(px), "phase_y": int(py),
            "confidence": float(conf), "per_scale": per_scale}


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

def _clean_mask(binary: np.ndarray, s: int, min_area: int) -> np.ndarray:
    m = (binary > 0).astype(np.uint8)
    if _ndi is None:
        return m
    k = max(3, int(s) + 1)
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


def _align_to_grid(v0: int, v1: int, s: int, phase: int, limit: int):
    s = max(1, int(s))
    lo = int(math.floor((v0 - phase) / s)) * s + phase
    hi = int(math.ceil((v1 - phase) / s)) * s + phase
    return max(0, min(limit, lo)), max(0, min(limit, hi))


def mask_to_boxes(mask: np.ndarray, s: int = 1, phase_x: int = 0, phase_y: int = 0,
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
        pad = int(expand) + int(s) // 2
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
    step = 0.0
    if patch.shape[1] > s:
        step = float(np.abs(patch[:, s:] - patch[:, :-s]).mean())
    if patch.shape[0] > s:
        step = max(step, float(np.abs(patch[s:, :] - patch[:-s, :]).mean()))
    return step >= 0.03


def build_mask(gray: np.ndarray, s: int, phase_x: int, phase_y: int, sensitivity: float = 0.5,
               min_area: int = 64, expand: int = 8, max_regions: int = 16):
    """按已估计的网格生成蒙版与框。"""
    gray = np.asarray(gray, dtype=np.float32)
    h, w = gray.shape[:2]
    thr = float(np.clip(0.80 - 0.38 * float(sensitivity), 0.34, 0.85))

    gridness, total, resid = _maps(gray, s, phase_x, phase_y)
    m = (gridness >= thr) & (resid <= FLAT_TOL) & ((total * s) >= (2.0 * STEP_TAU))
    m = _clean_mask(m, s, min_area)

    boxes = mask_to_boxes(m, s=s, phase_x=phase_x, phase_y=phase_y,
                          expand=expand, min_area=min_area, max_regions=max_regions * 2)
    recon = _block_recon(gray, s, phase_x, phase_y)
    boxes = [b for b in boxes if _validate_box(gray, b, s, recon, gridness)]
    # 校验通过后再合并：低对比方块会让同一片码区断成几段，合并后回贴更完整
    boxes = _merge_boxes(boxes, s)
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    boxes = boxes[: max(1, int(max_regions))]

    if not boxes:
        return np.zeros((h, w), dtype=np.float32), []
    return mask_from_boxes((h, w), boxes), boxes


def detect(gray: np.ndarray, sensitivity: float = 0.5, block_size: int = 0,
           min_area: int = 64, expand: int = 8, max_regions: int = 16):
    """一步到位：估网格 -> 建蒙版。返回 dict(scale, phase, confidence, mask, boxes)。"""
    gray = np.asarray(gray, dtype=np.float32)
    h, w = gray.shape[:2]
    info = estimate_grid(gray, block_size=block_size)
    empty = {
        "scale": 0, "phase_x": 0, "phase_y": 0,
        "confidence": float(info["confidence"]),
        "mask": np.zeros((h, w), dtype=np.float32),
        "boxes": [],
        "per_scale": info.get("per_scale", {}),
    }
    if info["confidence"] < MIN_CONFIDENCE or info["scale"] <= 0:
        return empty

    # 先用“合格区域”把真实块尺寸定下来（约数消歧），再建最终蒙版
    if not block_size:
        q, _, _, _ = _qualified_mask(gray, info["scale"], info["phase_x"], info["phase_y"])
        if float(q.sum()) >= float(min_area):
            info = refine_scale(gray, info, q.astype(np.float32))

    mask, boxes = build_mask(gray, info["scale"], info["phase_x"], info["phase_y"],
                             sensitivity=sensitivity, min_area=min_area,
                             expand=expand, max_regions=max_regions)
    if not boxes:
        return empty

    info["mask"] = mask
    info["boxes"] = boxes
    return info

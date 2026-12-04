"""马赛克检测 v6：量化小块 + 点阵拟合。

为什么再加一套检测：
    `detect.py` 的 ACF 周期法只认**轴对齐**的格线。真实素材里码区常常被整体
    旋转（人物斜躺、镜头倾斜）、被缩放到非整数格距，或者只有**颜色**被量化而
    亮度几乎连续 —— 这时全局自相关找不到周期，反而会被画面白边、纯色 UI 框
    这类“平涂 + 长直边”骗到，返回错误框（表现为“没找到码区、却把别的地方
    重画了”）。

v6 的判据与旋转无关：
    1) 像素化 = 画面被切成一批**等大的小块**，块内像素严格相等。用很严的
       平坦阈值找连通“小平面”，平滑皮肤/渐变只会碎成一两个像素的小屑。
    2) 这些块心的**排列必须是正方点阵**（两条互相垂直、等长的基矢）。这一条
       把“平坦但散乱”的误检（纯色 UI 面、皮肤、阴影斑）全部挡掉。
    3) 点阵铺开的范围至少 2×2 个格，块间有明显色阶。

点阵拟合同时给出真实格距 s 与方向（旋转码区也能算准），回贴时对齐更稳。
"""
from __future__ import annotations

import math

import numpy as np

from .utils import clamp_box

try:
    from scipy import ndimage as _ndi
    from scipy.spatial import cKDTree as _KDTree
except Exception:  # pragma: no cover
    _ndi = None
    _KDTree = None

# 平坦判据（0~1 浮点图）：0.004 ≈ 1 个灰阶，足以把真码块整块圈出来
TOL_LIST = (0.0025, 0.0040, 0.0060)

# 点阵拟合容差（单位：格距）
FIT_TOL = 0.34


def _grad_energy(rgb: np.ndarray) -> np.ndarray:
    """逐像素最大跨通道阶跃。

    只算亮度会漏掉“纯色量化”型马赛克（格子之间只有色相/饱和度差）。
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    g = rgb.mean(axis=2)
    gx = np.zeros(g.shape, dtype=np.float32)
    gy = np.zeros(g.shape, dtype=np.float32)
    for ch in (g, rgb[..., 0], rgb[..., 1], rgb[..., 2]):
        gx[:, :-1] = np.maximum(gx[:, :-1], np.abs(np.diff(ch, axis=1)))
        gy[:-1, :] = np.maximum(gy[:-1, :], np.abs(np.diff(ch, axis=0)))
    return np.maximum(gx, gy)


def _cells(grad: np.ndarray, tol: float, s_max: int):
    """找“小平面”（严格平坦的连通域），只保留尺寸像码格的。"""
    lab, n = _ndi.label(grad < tol)
    if n == 0:
        return lab, []
    objs = _ndi.find_objects(lab)
    areas = _ndi.sum(np.ones_like(grad, dtype=np.float32), lab, index=np.arange(1, n + 1))
    out = []
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        hh = sl[0].stop - sl[0].start
        ww = sl[1].stop - sl[1].start
        a = float(areas[i - 1])
        if a < 16.0 or a > 1.05 * s_max * s_max:
            continue
        if ww < 4 or hh < 4 or ww > s_max or hh > s_max:
            continue
        if max(ww, hh) / float(max(1, min(ww, hh))) > 2.6:
            continue
        if a / float(ww * hh) < 0.40:
            continue
        out.append({"id": i, "area": a, "x0": sl[1].start, "y0": sl[0].start,
                    "x1": sl[1].stop, "y1": sl[0].stop,
                    "cx": (sl[1].start + sl[1].stop) / 2.0,
                    "cy": (sl[0].start + sl[0].stop) / 2.0,
                    "s": float(max(ww, hh))})
    return lab, out


def _lattice_fit(centers: np.ndarray):
    """块心 -> 正方点阵（基矢 v1/v2、格距 s、内点）。不是点阵就返回 None。"""
    c = np.asarray(centers, dtype=np.float64)
    n = len(c)
    if n < 5 or _KDTree is None:
        return None
    d = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1])
    np.fill_diagonal(d, np.inf)
    s0 = float(np.median(np.min(d, axis=1)))
    if s0 < 4.0:
        return None

    iu = np.triu_indices(n, 1)
    vec = c[iu[1]] - c[iu[0]]
    ln = np.hypot(vec[:, 0], vec[:, 1])
    vec = vec[(ln > 0.75 * s0) & (ln < 1.3 * s0)]
    if len(vec) < max(6, n // 2):
        return None

    ang = (np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 180.0)
    bins = np.floor(ang / 20.0).astype(int)
    cnt = np.bincount(bins, minlength=9)
    order = np.argsort(-cnt)
    b1 = int(order[0])
    b2 = next((int(b) for b in order[1:]
               if min(abs(int(b) - b1), 9 - abs(int(b) - b1)) >= 3 and cnt[b] >= 2), None)
    if b2 is None:
        return None
    v1 = vec[bins == b1].mean(axis=0)
    v2 = vec[bins == b2].mean(axis=0)
    s1, s2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if min(s1, s2) < 4.0 or max(s1, s2) / min(s1, s2) > 1.35:
        return None
    # 像素化格是正方形：两条基矢必须基本垂直
    if abs(float(np.dot(v1, v2)) / (s1 * s2)) > 0.35:
        return None

    M = np.array([[v1[0], v2[0]], [v1[1], v2[1]]], dtype=np.float64)
    p0 = c[0]
    q = (c - p0) @ np.linalg.inv(M).T
    ij = np.round(q)
    res = np.hypot(q[:, 0] - ij[:, 0], q[:, 1] - ij[:, 1])
    inl = res < FIT_TOL
    uniq = len({(int(a), int(b)) for a, b in ij[inl]})
    if inl.mean() < 0.6 or uniq < 5:
        return None
    return {"s": (s1 + s2) / 2.0, "v1": v1, "v2": v2, "inlier": float(inl.mean()),
            "uniq": uniq, "n": n}


def _groups_by_lattice(cells, s_max: int):
    """先按“局部支撑度”筛掉孤立平面，再按邻近聚成候选片。"""
    if len(cells) < 5:
        return []
    C = np.array([[c["cx"], c["cy"]] for c in cells])
    S = np.array([c["s"] for c in cells])
    tree = _KDTree(C)
    support = np.zeros(len(cells), dtype=int)
    for i in range(len(cells)):
        nb = tree.query_ball_point(C[i], 3.0 * S[i])
        support[i] = sum(1 for j in nb
                         if j != i and abs(S[j] - S[i]) / S[i] <= 0.45)
    keep_idx = np.nonzero(support >= 3)[0]
    if keep_idx.size < 5:
        return []

    centers = C[keep_idx]
    s_ref = float(np.median(S[keep_idx]))
    pairs = _KDTree(centers).query_pairs(r=1.8 * s_ref)
    parent = list(range(len(keep_idx)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    comp = {}
    for i in range(len(keep_idx)):
        comp.setdefault(find(i), []).append(int(keep_idx[i]))
    return [[cells[i] for i in m] for m in comp.values() if len(m) >= 5]


def _region_from_lattice(cells, fit, grad, lab):
    """把落在点阵节点上的块收成一片，生成蒙版与外接框。"""
    c = np.array([[x["cx"], x["cy"]] for x in cells])
    p0 = c[0]
    M = np.array([[fit["v1"][0], fit["v2"][0]], [fit["v1"][1], fit["v2"][1]]])
    q = (c - p0) @ np.linalg.inv(M).T
    ij = np.round(q)
    res = np.hypot(q[:, 0] - ij[:, 0], q[:, 1] - ij[:, 1])
    keep = [x for x, r in zip(cells, res) if r < FIT_TOL]
    if len(keep) < 5:
        return None

    s = float(fit["s"])
    x0 = min(x["x0"] for x in keep); y0 = min(x["y0"] for x in keep)
    x1 = max(x["x1"] for x in keep); y1 = max(x["y1"] for x in keep)
    bw, bh = x1 - x0, y1 - y0
    if bw < 2.0 * s or bh < 2.0 * s:
        return None

    span_i = max(ij[:, 0]) - min(ij[:, 0])
    span_j = max(ij[:, 1]) - min(ij[:, 1])
    if span_i < 1 or span_j < 1:
        return None

    strong = float((grad[y0:y1, x0:x1] > 0.03).mean())
    if strong < 0.04:
        return None

    union = np.zeros(lab.shape, dtype=bool)
    for x in keep:
        union[x["y0"]:x["y1"], x["x0"]:x["x1"]] |= (lab[x["y0"]:x["y1"], x["x0"]:x["x1"]] == x["id"])
    k = max(3, int(round(s)) | 1)
    m = _ndi.binary_dilation(union, np.ones((k, k), dtype=bool))
    m = _ndi.binary_closing(m, np.ones((k, k), dtype=bool))
    m = _ndi.binary_fill_holes(m)

    cov = float(union[y0:y1, x0:x1].sum()) / float(max(1, bw * bh))
    conf = float(np.clip(0.42
                         + 0.26 * min(1.0, len(keep) / 12.0)
                         + 0.20 * min(1.0, (cov - 0.30) / 0.45)
                         + 0.12 * min(1.0, strong / 0.10), 0.0, 1.0))
    return {"mask": m, "scale": s, "conf": conf, "cells": len(keep),
            "cellsFit": int(fit["uniq"]), "coverage": cov, "strong": strong,
            "box": (x0, y0, x1, y1), "grid": (span_i + 1, span_j + 1),
            "angle": float(np.degrees(np.arctan2(fit["v1"][1], fit["v1"][0])) % 90.0)}


def detect_blocky(rgb: np.ndarray, sensitivity: float = 0.5, min_area: int = 64,
                  expand: int = 8, max_regions: int = 16):
    """检测“量化小块”型马赛克。返回 dict(scale, mask, boxes, confidence, detail) 或 None。"""
    if _ndi is None or _KDTree is None:
        return None
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    h, w = rgb.shape[:2]
    if min(h, w) < 40:
        return None

    sens = float(np.clip(sensitivity, 0.0, 1.0))
    grad = _grad_energy(rgb)
    s_max = int(np.clip(min(h, w) * 0.30, 24, 160))

    regions = []
    for tol in TOL_LIST:
        lab, cells = _cells(grad, tol * (1.0 + 0.6 * sens), s_max)
        if len(cells) < 5:
            continue
        for grp in _groups_by_lattice(cells, s_max):
            fit = _lattice_fit(np.array([[x["cx"], x["cy"]] for x in grp]))
            if fit is None:
                continue
            reg = _region_from_lattice(grp, fit, grad, lab)
            if reg is not None:
                regions.append(reg)
        if regions:
            break

    if not regions:
        return None

    # 去重（同一片码区在不同容差下会被重复检出）
    kept = []
    for r in sorted(regions, key=lambda r: -r["conf"]):
        if all(_iou(r["box"], k["box"]) < 0.3 for k in kept):
            kept.append(r)
    kept = kept[: max(1, int(max_regions))]

    mask = np.zeros((h, w), dtype=np.float32)
    for r in kept:
        mask = np.maximum(mask, r["mask"].astype(np.float32))
    boxes = _mask_to_boxes(mask, expand=expand, min_area=min_area, max_regions=max_regions)
    if not boxes:
        return None
    best = kept[0]
    return {"scale": float(round(best["scale"], 2)), "mask": mask, "boxes": boxes,
            "confidence": float(best["conf"]),
            "detail": {"cells": best["cells"], "grid": list(best["grid"]),
                       "coverage": round(best["coverage"], 3),
                       "strong": round(best["strong"], 3),
                       "angle": round(best["angle"], 1),
                       "regions": len(kept), "engine": "blocky"}}


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, float(ua))


def _mask_to_boxes(mask, expand=0, min_area=0, max_regions=16):
    m = (np.asarray(mask) > 0.5)
    if not m.any():
        return []
    lab, n = _ndi.label(m)
    objs = _ndi.find_objects(lab)
    areas = _ndi.sum(m, lab, index=np.arange(1, n + 1))
    h, w = m.shape[:2]
    out = []
    for i, sl in enumerate(objs, start=1):
        if sl is None or areas[i - 1] < max(1.0, float(min_area)):
            continue
        e = int(expand)
        box = clamp_box([sl[1].start - e, sl[0].start - e, sl[1].stop + e, sl[0].stop + e], w, h)
        if box:
            out.append((float(areas[i - 1]), box))
    out.sort(key=lambda t: -t[0])
    return [b for _, b in out[: max(1, int(max_regions))]]

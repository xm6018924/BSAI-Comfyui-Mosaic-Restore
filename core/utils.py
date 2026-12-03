"""BSAI-Comfyui-Mosaic-Restore 通用工具。

只依赖 numpy，不引入 cv2 / PIL，方便在任意 ComfyUI 环境里跑。
坐标约定：图像数组一律 HWC、float32、0~1；框一律 [x0, y0, x1, y1)（右下开区间）。
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 基础滤波
# --------------------------------------------------------------------------

def box_sum_1d(x: np.ndarray, k: int) -> np.ndarray:
    """沿最后一维的滑动窗口求和（边界按 edge 复制），O(N)。"""
    x = np.asarray(x, dtype=np.float32)
    k = int(max(1, k))
    if k % 2 == 0:
        k += 1
    r = k // 2
    if x.size == 0:
        return x
    pad = [(0, 0)] * (x.ndim - 1) + [(r, r)]
    p = np.pad(x, pad, mode="edge")
    zeros = np.zeros(x.shape[:-1] + (1,), dtype=np.float32)
    cs = np.concatenate((zeros, np.cumsum(p, axis=-1, dtype=np.float32)), axis=-1)
    out = cs[..., k:] - cs[..., :-k]
    return out.astype(np.float32)


def box_blur_1d(x: np.ndarray, k: int) -> np.ndarray:
    """一维滑动窗口均值滤波（沿最后一维）。"""
    s = box_sum_1d(x, k)
    kk = int(max(1, k))
    if kk % 2 == 0:
        kk += 1
    return s / float(kk)


def box_blur_2d(x: np.ndarray, k: int) -> np.ndarray:
    """二维盒式均值滤波（可分离，两次一维）。"""
    if x.ndim != 2:
        raise ValueError("box_blur_2d 只接受二维数组")
    y = box_blur_1d(x, k)
    y = box_blur_1d(np.ascontiguousarray(y.T), k).T
    return y


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """把二值蒙版羽化成 0~1 的 alpha，三次盒滤波近似高斯。"""
    m = np.asarray(mask, dtype=np.float32)
    r = int(radius)
    if r <= 0:
        return np.clip(m, 0.0, 1.0)
    k = int(max(3, 2 * r + 1))
    for _ in range(3):
        m = box_blur_2d(m, k)
    return np.clip(m, 0.0, 1.0)


# --------------------------------------------------------------------------
# 颜色 / 蒙版辅助
# --------------------------------------------------------------------------

def to_gray(rgb: np.ndarray) -> np.ndarray:
    """HWC(>=3) 或 HW -> HW 灰度，Rec.601 亮度。"""
    a = np.asarray(rgb, dtype=np.float32)
    if a.ndim == 2:
        return a
    if a.shape[-1] == 1:
        return a[..., 0]
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32)


def mask_from_boxes(shape, boxes) -> np.ndarray:
    """按框生成 0/1 蒙版。"""
    h, w = int(shape[0]), int(shape[1])
    m = np.zeros((h, w), dtype=np.float32)
    for b in boxes or []:
        x0, y0, x1, y1 = [int(round(v)) for v in b[:4]]
        x0, y0 = max(0, min(w, x0)), max(0, min(h, y0))
        x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = 1.0
    return m


def draw_boxes(rgb: np.ndarray, boxes, color=(1.0, 0.15, 0.15), thickness: int = 2) -> np.ndarray:
    """在图像副本上画框（调试预览用），不依赖 cv2。"""
    out = np.array(rgb, dtype=np.float32, copy=True)
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=-1)
    h, w = out.shape[:2]
    color = np.asarray(color, dtype=np.float32)
    t = max(1, int(thickness))
    for b in boxes or []:
        x0, y0, x1, y1 = [int(round(v)) for v in b[:4]]
        x0, x1 = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
        y0, y1 = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
        out[max(0, y0):min(h, y0 + t), x0:x1 + 1] = color
        out[max(0, y1 - t + 1):min(h, y1 + 1), x0:x1 + 1] = color
        out[y0:y1 + 1, max(0, x0):min(w, x0 + t)] = color
        out[y0:y1 + 1, max(0, x1 - t + 1):min(w, x1 + 1)] = color
    return np.clip(out, 0.0, 1.0)


def parse_boxes(text: str, width: int = 0, height: int = 0):
    """解析手填框：``x0,y0,x1,y1``，多个用分号 / 换行分隔。"""
    boxes = []
    if not text:
        return boxes
    for chunk in str(text).replace("；", ";").replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.replace("，", ",").split(",") if p.strip()]
        if len(parts) < 4:
            continue
        try:
            x0, y0, x1, y1 = [int(float(v)) for v in parts[:4]]
        except ValueError:
            continue
        if width > 0:
            x0, x1 = max(0, min(width, x0)), max(0, min(width, x1))
        if height > 0:
            y0, y1 = max(0, min(height, y0)), max(0, min(height, y1))
        if x1 > x0 and y1 > y0:
            boxes.append([x0, y0, x1, y1])
    return boxes


def clamp_box(box, width: int, height: int):
    x0, y0, x1, y1 = [int(round(v)) for v in box[:4]]
    x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
    y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]

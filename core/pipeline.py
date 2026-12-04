"""回贴与整帧流水线：检测 -> 裁块 -> 修复 -> 羽化回贴。

只改马赛克那一块，画面其余部分逐像素保持原样（alpha 为 0 处严格等于原图）。
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .detect import detect, mask_to_boxes
from .restore import restore_patch
from .utils import clamp_box, draw_boxes, feather_mask, mask_from_boxes, parse_boxes, to_gray


# --------------------------------------------------------------------------
# 单次回贴
# --------------------------------------------------------------------------

def paste_region(original: np.ndarray, patch: np.ndarray, box, mask_crop: np.ndarray,
                 strength: float = 1.0, feather: int = 6) -> None:
    """把 patch 羽化回贴到 original（原地修改）。"""
    x0, y0, x1, y1 = box
    target = original[y0:y1, x0:x1]
    if target.size == 0:
        return
    th, tw = target.shape[:2]

    p = torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32)).permute(2, 0, 1)[None]
    if p.shape[-2] != th or p.shape[-1] != tw:
        p = F.interpolate(p, size=(th, tw), mode="bicubic", align_corners=False, antialias=True)
    p = p[0].permute(1, 2, 0).numpy()

    alpha = feather_mask(mask_crop, feather)[..., None] * float(np.clip(strength, 0.0, 1.0))
    target[...] = np.clip(target * (1.0 - alpha) + p * alpha, 0.0, 1.0)


# --------------------------------------------------------------------------
# 批量检测
# --------------------------------------------------------------------------

def _mask_tensor_to_np(mask: torch.Tensor, index: int, h: int, w: int) -> np.ndarray:
    if mask is None:
        return np.zeros((h, w), dtype=np.float32)
    m = mask
    if m.ndim == 4:
        m = m[..., 0]
    i = min(index, m.shape[0] - 1)
    a = m[i].detach().cpu().float().numpy()
    if a.shape != (h, w):
        t = torch.from_numpy(a)[None, None]
        t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        a = t[0, 0].numpy()
    return (a > 0.5).astype(np.float32)


def detect_batch(images, sensitivity=0.5, block_size=0, scope="first_frame",
                 min_area=64, expand=8, max_regions=16, manual_boxes="", mask=None,
                 progress=None):
    """对一批帧做检测，返回 list[dict(mask, boxes, scale, phase_x, phase_y, confidence)]。"""
    results = []
    n = len(images)
    heights = [im.shape[0] for im in images]
    widths = [im.shape[1] for im in images]

    manual = parse_boxes(manual_boxes, widths[0] if widths else 0, heights[0] if heights else 0)
    if manual:
        for i, im in enumerate(images):
            h, w = im.shape[:2]
            boxes = [b for b in (clamp_box(x, w, h) for x in manual) if b]
            results.append({
                "mask": mask_from_boxes((h, w), boxes), "boxes": boxes,
                "scale": block_size or 0, "phase_x": 0, "phase_y": 0, "confidence": 1.0,
                "source": "manual",
            })
        return results

    if mask is not None:
        for i, im in enumerate(images):
            h, w = im.shape[:2]
            m = _mask_tensor_to_np(mask, i, h, w)
            s = int(block_size) if block_size else 8
            boxes = mask_to_boxes(m, s=s, expand=expand, min_area=min_area, max_regions=max_regions)
            if boxes:
                m = mask_from_boxes((h, w), boxes)
            results.append({
                "mask": m, "boxes": boxes,
                "scale": s, "phase_x": 0, "phase_y": 0, "confidence": 1.0,
                "source": "mask",
            })
        return results

    def _detect_one(idx):
        im = images[idx]
        # 传 RGB：有一部分马赛克只在色度上被量化，只看亮度会漏
        rgb = im[..., :3] if im.ndim == 3 and im.shape[2] >= 3 else im
        t0 = time.time()
        d = detect(rgb, sensitivity=sensitivity, block_size=block_size,
                   min_area=min_area, expand=expand, max_regions=max_regions)
        d["source"] = "auto"
        d["ms"] = int((time.time() - t0) * 1000)
        d["shape"] = d["mask"].shape
        return d

    scope = (scope or "first_frame").lower()
    if n == 0:
        return results

    if scope == "per_frame":
        for i in range(n):
            d = _detect_one(i)
            d.pop("shape", None)
            results.append(d)
            if progress:
                progress(i + 1, n)
        return results

    if scope == "batch_union" and n > 1:
        picks = sorted({0, n // 2, n - 1})
        dets = [_detect_one(i) for i in picks]
        h, w = images[0].shape[:2]
        union = np.zeros((h, w), dtype=np.float32)
        best = None
        for d in dets:
            if d["mask"].shape == (h, w):
                union = np.maximum(union, d["mask"])
            if best is None or d["confidence"] > best["confidence"]:
                best = d
        if best is None:
            best = dets[0]
        s = best["scale"] or 8
        boxes = mask_to_boxes(union, s=s, expand=expand, min_area=min_area, max_regions=max_regions)
        union = mask_from_boxes((h, w), boxes) if boxes else union
        for _ in range(n):
            results.append({
                "mask": union.copy(), "boxes": list(boxes), "scale": best["scale"],
                "phase_x": best["phase_x"], "phase_y": best["phase_y"],
                "confidence": best["confidence"], "source": "batch_union",
            })
        return results

    # first_frame：只测首帧，整批共用（视频最稳，也最快）
    d = _detect_one(0)
    d.pop("shape", None)
    for i in range(n):
        h, w = images[i].shape[:2]
        item = dict(d)
        if item["mask"].shape != (h, w):
            t = torch.from_numpy(item["mask"])[None, None]
            t = F.interpolate(t, size=(h, w), mode="nearest")
            item["mask"] = t[0, 0].numpy()
            item["boxes"] = [clamp_box(b, w, h) for b in item["boxes"]]
            item["boxes"] = [b for b in item["boxes"] if b]
        results.append(item)
    return results


# --------------------------------------------------------------------------
# 整帧修复
# --------------------------------------------------------------------------

def restore_frame(image: np.ndarray, det: dict, engine="lanczos", upscale_model=None,
                  work_side=512, sharpen=0.15, deblock=0.5, color_match=True,
                  strength=1.0, feather=6) -> np.ndarray:
    """在一帧上完成“裁块 -> 修复 -> 回贴”，返回新图。"""
    out = np.array(image, dtype=np.float32, copy=True)
    if not det or not det.get("boxes"):
        return out

    h, w = out.shape[:2]
    for box in det["boxes"]:
        x0, y0, x1, y1 = box
        crop = out[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        mask_crop = det["mask"][y0:y1, x0:x1]
        if mask_crop.shape != crop.shape[:2]:  # 保险
            mask_crop = np.ones(crop.shape[:2], dtype=np.float32)

        patch = torch.from_numpy(np.ascontiguousarray(crop))[None]
        fixed = restore_patch(patch, block_size=det.get("scale") or 8, engine=engine,
                              upscale_model=upscale_model, work_side=work_side,
                              sharpen=sharpen, deblock=deblock, color_match=color_match)
        paste_region(out, fixed[0].numpy(), box, mask_crop, strength=strength, feather=feather)
    return out


def summarize(results, elapsed_ms=0, extra=None) -> str:
    payload = {
        "frames": len(results),
        "detected_frames": sum(1 for r in results if r.get("boxes")),
        "regions": sum(len(r.get("boxes", [])) for r in results),
        "scales": sorted({int(r.get("scale") or 0) for r in results if r.get("boxes")}),
        "confidence": round(float(max([r.get("confidence", 0.0) for r in results] or [0.0])), 3),
        "boxes": [b for r in results[:1] for b in r.get("boxes", [])],
        "ms": int(elapsed_ms),
    }
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def preview_frame(image: np.ndarray, det: dict) -> np.ndarray:
    return draw_boxes(image, det.get("boxes", []) if det else [])

"""BSAI-Comfyui-Mosaic-Restore 自测脚本。

不依赖 ComfyUI 服务：直接构造“已知真值”的像素化样本，量化
  1) 检测 IoU；
  2) 修复后的 PSNR 提升（区域内）；
  3) 检测框以外像素是否严格未被改动；
  4) 干净画面上的误检数；
  5) 经过 JPEG 压缩（模拟视频码流）后是否仍能检出。

用法（在本目录下）：
    python tools/self_test.py
    python tools/self_test.py --model "C:/.../4x-UltraSharp.pth"
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from core.pipeline import detect_batch, restore_frame   # noqa: E402
from core.utils import box_blur_2d, to_gray              # noqa: E402

OUT_DIR = os.path.join(HERE, "tools", "_out")


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------

def load_image(path: str, width: int = 1280) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.width > width:
        h = int(round(im.height * width / im.width))
        im = im.resize((width, h), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def jpeg_roundtrip(img: np.ndarray, quality: int = 85) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0


def pixelate(img: np.ndarray, box, s: int, ox: int = 0, oy: int = 0) -> np.ndarray:
    """按全局网格（锚点 ox,oy）把 box 区域像素化。"""
    out = img.copy()
    x0, y0, x1, y1 = box
    gx0 = (x0 - ox) // s * s + ox
    gy0 = (y0 - oy) // s * s + oy
    for by in range(gy0, y1, s):
        for bx in range(gx0, x1, s):
            ys, ye = max(by, y0), min(by + s, y1)
            xs, xe = max(bx, x0), min(bx + s, x1)
            if ye <= ys or xe <= xs:
                continue
            mean = img[ys:ye, xs:xe].reshape(-1, 3).mean(axis=0)
            out[ys:ye, xs:xe] = mean
    return out


def psnr(a: np.ndarray, b: np.ndarray, mask=None) -> float:
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() == 0:
            return float("nan")
        mse = d[m].mean()
    else:
        mse = d.mean()
    if mse <= 1e-12:
        return 99.0
    return float(10 * np.log10(1.0 / mse))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a > 0.5
    b = b > 0.5
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def detailed_box(img: np.ndarray, bw: int, bh: int):
    """在细节最多的位置放码区，贴近真实使用（不会放在纯色天空上）。"""
    g = to_gray(img)
    dx = np.zeros_like(g)
    dy = np.zeros_like(g)
    dx[:, 1:] = np.abs(np.diff(g, axis=1))
    dy[1:, :] = np.abs(np.diff(g, axis=0))
    e = box_blur_2d(dx + dy, 33)
    h, w = g.shape
    bw, bh = min(bw, w), min(bh, h)
    # 只在能完整放下的范围内搜索
    view = e[: h - bh + 1, : w - bw + 1]
    if view.size == 0:
        return [0, 0, bw, bh]
    iy, ix = np.unravel_index(int(np.argmax(view)), view.shape)
    return [int(ix), int(iy), int(ix) + bw, int(iy) + bh]


def boxes_mask(boxes, shape):
    m = np.zeros(shape, np.float32)
    for x0, y0, x1, y1 in boxes:
        m[max(0, y0):y1, max(0, x0):x1] = 1
    return m


def dilate_mask(m, r):
    if r <= 0:
        return m
    return (box_blur_2d(m.astype(np.float32), int(2 * r + 1)) > 0).astype(np.float32)


# --------------------------------------------------------------------------
# 用例
# --------------------------------------------------------------------------

def build_cases(img: np.ndarray):
    h, w = img.shape[:2]
    cases = []

    def add(name, bw, bh, s, ox=0, oy=0, jpeg=0):
        box = detailed_box(img, bw, bh)
        p = pixelate(img, box, s, ox, oy)
        if jpeg:
            p = jpeg_roundtrip(p, jpeg)
        mask = np.zeros((h, w), np.float32)
        mask[box[1]:box[3], box[0]:box[2]] = 1.0
        cases.append({"name": name, "box": box, "s": s, "phase": (ox, oy), "img": p,
                      "gt": img, "mask": mask})

    scale = max(0.10, 380.0 / max(w, h))
    add("大码区 s=12", int(w * 0.34), int(h * 0.36), 12)
    add("中码区 s=16 相位5", int(w * 0.18), int(h * 0.24), 16, 5, 5)
    add("小码区 s=8 相位3", int(w * 0.13), int(h * 0.13), 8, 3, 3)
    add("大码区 s=24", int(w * 0.26), int(h * 0.30), 24, 7, 2)
    add("JPEG85 s=16", int(w * 0.22), int(h * 0.28), 16, 4, 4, jpeg=85)
    add("整帧 s=20", w, h, 20)
    cases.append({"name": "干净画面（应 0 框）", "box": None, "s": 0, "img": img.copy(),
                  "gt": img.copy(), "mask": np.zeros((h, w), np.float32)})
    return cases


def load_model(path: str):
    if not path:
        return None
    try:
        from spandrel import ModelLoader
        sd = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("params_ema", "params"):
            if isinstance(sd, dict) and key in sd:
                sd = sd[key]
                break
        model = ModelLoader().load_from_state_dict(sd).eval()
        return model
    except Exception as e:  # pragma: no cover
        print(f"[warn] 超分模型加载失败：{e}")
        return None


def run(case, engine, model):
    t0 = time.time()
    dets = detect_batch([case["img"]], sensitivity=0.5, block_size=0,
                        scope="first_frame", min_area=64, expand=4, max_regions=8)
    det = dets[0]
    t_det = (time.time() - t0) * 1000

    t1 = time.time()
    restored = restore_frame(case["img"], det, engine=engine, upscale_model=model,
                             work_side=512, sharpen=0.15, deblock=0.5,
                             strength=1.0, feather=4)
    t_res = (time.time() - t1) * 1000

    # “不该动”的区域 = 检测框外（框内边缘羽化属于正常）
    h, w = case["img"].shape[:2]
    allowed = boxes_mask(det.get("boxes", []), (h, w))
    allowed = dilate_mask(allowed, 6)
    outside = (allowed < 0.5)
    if outside.any():
        outside_diff = float(np.abs(restored - case["img"])[outside].max())
    else:
        outside_diff = 0.0

    return {
        "name": case["name"],
        "scale": det.get("scale"),
        "blocks": case["s"],
        "conf": round(float(det.get("confidence", 0)), 3),
        "boxes": len(det.get("boxes", [])),
        "iou": round(iou(det.get("mask"), case["mask"]), 3),
        "psnr_in": round(psnr(case["img"], case["gt"], case["mask"]), 2),
        "psnr_out": round(psnr(restored, case["gt"], case["mask"]), 2),
        "outside_diff": round(outside_diff, 6),
        "ms_detect": int(t_det),
        "ms_restore": int(t_res),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--engine", default="", choices=["", "lanczos", "upscale_model", "none"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个用例")
    args = ap.parse_args()

    img_path = args.image
    if not img_path:
        root = os.path.dirname(os.path.dirname(HERE))  # .../ComfyUI
        for cand in ("input/Krea2-20260804124231_00014_.png",
                     "input/Krea2-20260803002158_00001_.png",
                     "input/example.png"):
            p = os.path.join(root, cand)
            if os.path.isfile(p):
                img_path = p
                break
    if not img_path or not os.path.isfile(img_path):
        print("找不到测试图，请用 --image 指定")
        return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    img = load_image(img_path)
    print(f"测试图：{img_path}  {img.shape[1]}x{img.shape[0]}")

    cases = build_cases(img)
    if args.limit:
        cases = cases[: args.limit]
    model = load_model(args.model)
    engine = args.engine or ("upscale_model" if model is not None else "lanczos")

    print(f"引擎：{engine}" + (f"（{os.path.basename(args.model)}）" if model else ""))
    rows = []
    for case in cases:
        r = run(case, engine, model)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))

    # 保存样张：GT / 原始像素化 / 修复后
    worst = max((c for c in cases if c["box"]), key=lambda c: np.abs(c["img"] - c["gt"]).mean())
    det = detect_batch([worst["img"]], scope="first_frame")[0]
    fixed = restore_frame(worst["img"], det, engine=engine, upscale_model=model)
    stack = np.concatenate([worst["gt"], worst["img"], fixed], axis=0)
    Image.fromarray((np.clip(stack, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(OUT_DIR, "compare_gt_origin_fixed.jpg"), quality=92)

    ok = True
    # 用 GAN 超分模型时 PSNR 不是合适的指标（模型会“补”出纹理，和真值必然有偏差），
    # 只要求不比输入更差；纯信号处理路径（lanczos / none）要求确有提升。
    tol = -0.05 if engine == "upscale_model" else 0.05
    for r in rows:
        if r["name"].startswith("干净"):
            ok &= (r["boxes"] == 0)
        else:
            good = (r["iou"] >= 0.6 and r["psnr_out"] >= r["psnr_in"] + tol
                    and r["outside_diff"] <= 1e-6)
            ok &= good
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

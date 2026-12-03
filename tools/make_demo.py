"""生成 README 用的「修复前 / 修复后」对照样张。

    python tools/make_demo.py [--model 路径]

输出（examples/）：
    demo_full.jpg  上=马赛克原图，下=修复后
    demo_zoom.jpg  码区 2 倍放大：左=原图，中=马赛克，右=修复
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core.pipeline import detect_batch, restore_frame  # noqa: E402

from tools.self_test import detailed_box, load_image, pixelate  # noqa: E402

OUT = os.path.join(ROOT, "examples")
DEFAULT_IMG = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "input",
                           "Krea2-20260804124231_00014_.png")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "models",
                             "upscale_models", "4x-UltraSharp.pth")


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=DEFAULT_IMG)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--size", type=int, default=14)
    args = ap.parse_args()

    img = load_image(args.image)
    h, w = img.shape[:2]
    box = detailed_box(img, int(w * 0.30), int(h * 0.34))
    pix = pixelate(img, box, args.size)

    model = None
    if args.model and os.path.isfile(args.model):
        try:
            from spandrel import ModelLoader
            model = ModelLoader().load_from_file(args.model)
        except Exception as e:  # pragma: no cover
            print("[warn] 模型加载失败，退回 lanczos：", e)
    print("模型：", "4x-UltraSharp" if model is not None else "lanczos（无模型基线）")

    det = detect_batch([pix], sensitivity=0.5, block_size=0, scope="first_frame",
                       min_area=64, expand=8, max_regions=8)[0]
    print("检测：scale=%s conf=%.2f boxes=%s" % (det["scale"], det["confidence"], det["boxes"]))

    fixed = restore_frame(pix, det, engine="upscale_model" if model else "lanczos",
                          upscale_model=model, work_side=512, sharpen=0.15,
                          deblock=0.5, strength=1.0, feather=6)

    os.makedirs(OUT, exist_ok=True)

    # 1) 全图上下对照
    gap = np.ones((8, w, 3), np.float32)
    stack = np.concatenate([pix, gap, fixed], axis=0)
    Image.fromarray(to_u8(stack)).save(os.path.join(OUT, "demo_full.jpg"), quality=92)

    # 2) 码区放大：原图 / 马赛克 / 修复
    x0, y0, x1, y1 = box
    pad = 12
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    scale = 2
    crops = []
    for src in (img, pix, fixed):
        c = src[y0:y1, x0:x1]
        c = np.repeat(np.repeat(c, scale, axis=0), scale, axis=1)
        crops.append(c)
    gapv = np.ones((crops[0].shape[0], 6, 3), np.float32)
    row = np.concatenate([crops[0], gapv, crops[1], gapv, crops[2]], axis=1)
    Image.fromarray(to_u8(row)).save(os.path.join(OUT, "demo_zoom.jpg"), quality=94)

    print("已输出：", os.path.join(OUT, "demo_full.jpg"))
    print("已输出：", os.path.join(OUT, "demo_zoom.jpg"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

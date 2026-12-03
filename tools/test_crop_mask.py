"""Crop 节点 masks 输出 + Paste 回贴闭环的离线自测。

用法：python tools/test_crop_mask.py [图片路径]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.node_smoke import load_package  # noqa: E402

pkg = load_package()
BSAIMosaicCrop = pkg.NODE_CLASS_MAPPINGS["BSAIMosaicCrop"]
BSAIMosaicPaste = pkg.NODE_CLASS_MAPPINGS["BSAIMosaicPaste"]


def load_tensor(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default = r"C:\BSAI\ComfyUI-BSAI_pro_v43\ComfyUI\input\f65e6b7c253238cc593ecccc85912e01.jpeg"
    path = sys.argv[1] if len(sys.argv) > 1 else default
    if not os.path.exists(path):
        path = os.path.join(here, "examples", "demo_full.jpg")
    img = load_tensor(path)
    print("image", tuple(img.shape), os.path.basename(path))

    crop = BSAIMosaicCrop()
    res = crop.run(img, expand=12, work_side=768, sensitivity=0.5, block_size="auto",
                   detect_scope="first_frame", max_regions=4, mask=None, boxes="")
    assert len(res) == 4, f"Crop 应返回 4 项，实际 {len(res)}"
    patches, ctx, info, masks = res
    print("patches", tuple(patches.shape), "masks", tuple(masks.shape), "ctx.items", ctx["count"])
    print("info", info)
    assert patches.shape[0] == masks.shape[0] == ctx["count"], "batch 不一致"
    assert masks.shape[1:] == patches.shape[1:3], "mask 与 patch 尺寸不一致"
    assert float(masks.max()) > 0.0, "mask 全 0，Flux Fill 会不重绘"

    for i, it in enumerate(ctx["items"]):
        m = masks[i]
        ratio = float((m > 0.5).float().mean())
        print(f"  patch{i} box={it['box']} crop={it['crop_hw']} mask_ratio={ratio:.3f}")

    # masks 用最近邻缩放后仍是硬边 0/1，检查取值域
    vals = torch.unique((masks * 255).round())
    print("mask uniq(0..255) sample", vals[:6].tolist(), "count", int(vals.numel()))

    # 回贴闭环：work_side=0（不缩放时）把 patches 原样贴回，应与原图几乎无损
    patches0, ctx0, _i0, masks0 = crop.run(img, 12, 0, 0.5, "auto", "first_frame", 4, None, "")
    print("no-resize patches", tuple(patches0.shape), "masks", tuple(masks0.shape))
    paste = BSAIMosaicPaste()
    out, = paste.run(img, patches0, ctx0, strength=1.0, feather=8)
    diff = float((out - img).abs().max())
    print("paste 恒等回贴 max diff", f"{diff:.6f}")
    assert diff < 0.02, "patches 原样回贴偏差过大，ctx 对位有问题"
    print("PASS")


if __name__ == "__main__":
    main()

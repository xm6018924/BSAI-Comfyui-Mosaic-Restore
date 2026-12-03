"""节点级冒烟测试：不走 ComfyUI 服务，直接加载插件包并逐个跑节点类。

    python tools/node_smoke.py

验证：
  1) 包能被 importlib 正确加载（等价于 ComfyUI 启动时加载 custom_nodes 的方式）；
  2) 5 个节点都能实例化并吃进真实张量跑通；
  3) 裁切 → 回贴 的数据流能闭环（ctx 结构对得上）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core.detect import detect  # noqa: E402
from core.utils import to_gray  # noqa: E402

from tools.self_test import detailed_box, load_image, pixelate  # noqa: E402


def load_package():
    spec = importlib.util.spec_from_file_location(
        "bsai_mosaic_restore",
        os.path.join(ROOT, "__init__.py"),
        submodule_search_locations=[ROOT],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bsai_mosaic_restore"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    pkg = load_package()
    classes = pkg.NODE_CLASS_MAPPINGS
    names = pkg.NODE_DISPLAY_NAME_MAPPINGS
    print("节点数：", len(classes))
    for k, v in names.items():
        print(f"  {k} -> {v}")

    img_path = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "input",
                            "Krea2-20260804124231_00014_.png")
    if not os.path.isfile(img_path):
        print("找不到测试图：", img_path)
        return 1
    img = load_image(img_path)
    box = detailed_box(img, 420, 240)
    pix = pixelate(img, box, 12)
    images = torch.from_numpy(pix[None].astype(np.float32))

    det_node = classes["BSAIMosaicDetect"]()
    mask, boxes_json, preview, info = det_node.run(images, 0.5, "auto", "first_frame",
                                                  64, 8, 8, None, "")
    print("detect:", mask.shape, preview.shape, json.loads(boxes_json), info.replace("\n", " | "))
    assert mask.shape[-2:] == images.shape[1:3]
    assert len(json.loads(boxes_json)) >= 1

    restore_node = classes["BSAIMosaicRestore"]()
    out, m2, prev2, info2 = restore_node.run(images, "lanczos", 0.5, "auto", "first_frame",
                                             512, 0.5, 0.15, 1.0, 6, 64, 8, 8, "", None, None)
    print("restore:", out.shape, m2.shape, info2.replace("\n", " | "))
    assert out.shape == images.shape

    # flux3 引擎：没接模型时必须给明确报错，而不是崩在采样里
    try:
        restore_node.run(images, "flux3", 0.5, "auto", "first_frame", 512, 0.5, 0.15,
                         1.0, 6, 64, 8, 8, "", None, None)
    except ValueError as e:
        msg = str(e)
        assert "engine=flux3" in msg and "model" in msg, msg
        print("flux3 guard:", msg[:80], "...")
    else:
        raise AssertionError("engine=flux3 缺模型时应当抛 ValueError")
    # 框外必须原样不动
    h, w = pix.shape[:2]
    keep = (mask[0].cpu().numpy() < 0.02)
    d = np.abs(out[0].cpu().numpy() - pix)[keep].max() if keep.any() else 0.0
    print("框外最大改动：", float(d))
    assert d <= 1e-6

    bbox = classes["BSAIMosaicBBoxMask"]()
    bm, bprev, binfo = bbox.run(w, h, "100,120,300,260", 6, None)
    print("bboxmask:", bm.shape, binfo)
    assert float(bm.min()) >= 0.0 and float(bm.max()) <= 1.0

    crop = classes["BSAIMosaicCrop"]()
    patches, ctx, cinfo, pmasks = crop.run(images, 8, 512, 0.5, "auto", "first_frame", 8, None, "")
    print("crop:", patches.shape, pmasks.shape, cinfo)
    assert pmasks.shape[0] == patches.shape[0]
    assert pmasks.shape[1:] == patches.shape[1:3]
    paste = classes["BSAIMosaicPaste"]()
    (back,) = paste.run(images, patches, ctx, 1.0, 6)
    print("paste:", back.shape)
    assert back.shape == images.shape
    diff = float(np.abs(back[0].cpu().numpy() - pix).max())
    print("回贴后与原图最大差：", diff)

    print("SMOKE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

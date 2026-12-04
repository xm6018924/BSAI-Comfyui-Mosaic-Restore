"""flux3 参考重绘引擎：把码区整块交给参考图编辑模型重画，再羽化回贴。

只在 ComfyUI 运行时可用（依赖 comfy.sample / comfy.samplers / node_helpers），
自测脚本不会 import 本模块，除非真的走 engine="flux3"。

两个关键点（之前踩过的坑）：
1. 工作分辨率必须是「长边 = work_side」，**向上也要放大**。原实现只缩不放，
   小码区（例如 158×122）会以极低分辨率进模型，出来大片纯色块。
2. 裁切要带上下文边距，模型必须看到码区周围的皮肤/衣服，否则只会在框内瞎猜。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .pipeline import paste_region
from .utils import clamp_box

# 送进模型的边长对齐（flux2 VAE 下采样 8，patch 再 ×2）
_ALIGN = 16


def _encode(clip, text):
    """文本 → CONDITIONING（兼容新旧 CLIP 接口）。"""
    tokens = clip.tokenize(text or "")
    if hasattr(clip, "encode_from_tokens_scheduled"):
        return clip.encode_from_tokens_scheduled(tokens)
    return clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)[0]


def _fit_tensor(t: torch.Tensor, long_side: int) -> torch.Tensor:
    """把 HxW 张量的长边拉到 long_side（可放大可缩小），并对齐到 _ALIGN。"""
    th, tw = int(t.shape[-2]), int(t.shape[-1])
    scale = float(long_side) / float(max(th, tw))
    nh = max(_ALIGN, int(round(th * scale / _ALIGN)) * _ALIGN)
    nw = max(_ALIGN, int(round(tw * scale / _ALIGN)) * _ALIGN)
    if (nh, nw) != (th, tw):
        t = F.interpolate(t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    return t


def restore_frame_flux3(frame: np.ndarray, det: dict, model, clip, vae, prompt: str = "",
                        steps: int = 20, cfg: float = 1.0, denoise: float = 1.0,
                        feather: int = 8, strength: float = 1.0, work_side: int = 768,
                        seed: int = 0) -> np.ndarray:
    """逐框做「裁切(带上下文) → VAEEncode → reference_latents → 采样 → 解码 → 羽化回贴」。"""
    import comfy.sample
    import node_helpers

    out = frame.copy()
    h, w = frame.shape[:2]
    if not det.get("boxes"):
        return out

    work_side = int(work_side) if work_side and work_side > 0 else 768
    cond_pos = _encode(clip, prompt)
    cond_neg = _encode(clip, "")

    for bi, box in enumerate(det["boxes"]):
        b = clamp_box(box, w, h)
        if not b:
            continue
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        # 太小或极端长条的框，模型只会产出色块，直接跳过（保留原图）
        if min(bw, bh) < 24 or max(bw, bh) / float(min(bw, bh)) > 6.0:
            continue

        # ---------------- 带上下文裁切 ----------------
        margin = int(round(0.3 * max(bw, bh)))
        pb = clamp_box([x0 - margin, y0 - margin, x1 + margin, y1 + margin], w, h)
        if not pb:
            continue
        px0, py0, px1, py1 = pb
        patch = np.ascontiguousarray(frame[py0:py1, px0:px1, :3], dtype=np.float32)

        t = torch.from_numpy(patch).permute(2, 0, 1)[None]
        t = _fit_tensor(t, work_side)
        patch_in = t[0].permute(1, 2, 0).numpy()

        # ---------------- 参考图编辑 ----------------
        px = torch.from_numpy(np.ascontiguousarray(patch_in))[None]
        ref = vae.encode(px[:, :, :, :3])
        if isinstance(ref, dict):
            ref = ref["samples"]

        pos = node_helpers.conditioning_set_values(cond_pos, {"reference_latents": [ref]}, append=True)
        neg = node_helpers.conditioning_set_values(cond_neg, {"reference_latents": [ref]}, append=True)

        latent = ref * 0.0
        noise = comfy.sample.prepare_noise(latent, int(seed) + bi)
        samples = comfy.sample.sample(model, noise, int(steps), float(cfg), "euler", "simple",
                                      pos, neg, latent, denoise=float(denoise))
        img = vae.decode(samples)
        rec = img[0].detach().float().cpu().numpy()

        # ---------------- 只把框内部分贴回去 ----------------
        rh, rw = rec.shape[:2]
        sx = rw / float(px1 - px0)
        sy = rh / float(py1 - py0)
        ix0, ix1 = int(round((x0 - px0) * sx)), int(round((x1 - px0) * sx))
        iy0, iy1 = int(round((y0 - py0) * sy)), int(round((y1 - py0) * sy))
        inner = rec[iy0:max(iy0 + 1, iy1), ix0:max(ix0 + 1, ix1), :3]

        paste_region(out, inner, b, det["mask"][y0:y1, x0:x1].copy(),
                     strength=strength, feather=feather)

    return out

"""flux3 参考重绘引擎：把码区整块交给参考图编辑模型重画，再羽化回贴。

只在 ComfyUI 运行时可用（依赖 comfy.sample / comfy.samplers / node_helpers），
自测脚本不会 import 本模块，除非真的走 engine="flux3"。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .pipeline import paste_region
from .utils import clamp_box


def _encode(clip, text):
    """文本 → CONDITIONING（兼容新旧 CLIP 接口）。"""
    tokens = clip.tokenize(text or "")
    if hasattr(clip, "encode_from_tokens_scheduled"):
        return clip.encode_from_tokens_scheduled(tokens)
    return clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)[0]


def restore_frame_flux3(frame: np.ndarray, det: dict, model, clip, vae, prompt: str = "",
                        steps: int = 20, cfg: float = 1.0, denoise: float = 1.0,
                        feather: int = 8, strength: float = 1.0, work_side: int = 768,
                        seed: int = 0) -> np.ndarray:
    """逐框做「VAEEncode → reference_latents → KSampler → VAEDecode → 回贴」。"""
    import comfy.sample
    import node_helpers

    out = frame.copy()
    h, w = frame.shape[:2]
    if not det.get("boxes"):
        return out

    cond_pos = _encode(clip, prompt)
    cond_neg = _encode(clip, "")

    for bi, box in enumerate(det["boxes"]):
        b = clamp_box(box, w, h)
        if not b:
            continue
        x0, y0, x1, y1 = b
        patch = np.ascontiguousarray(frame[y0:y1, x0:x1], dtype=np.float32)
        th, tw = patch.shape[:2]

        # 统一缩到 work_side，避免每个框分辨率乱跳
        if work_side and work_side > 0 and max(th, tw) > work_side:
            t = torch.from_numpy(patch).permute(2, 0, 1)[None]
            scale = float(work_side) / float(max(th, tw))
            nh, nw = max(8, int(round(th * scale))), max(8, int(round(tw * scale)))
            t = F.interpolate(t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
            patch_in = t[0].permute(1, 2, 0).numpy()
        else:
            patch_in = patch

        px = torch.from_numpy(np.ascontiguousarray(patch_in))[None]  # 1,H,W,3
        ref = vae.encode(px[:, :, :, :3])
        if isinstance(ref, dict):  # 部分 VAE 返回 {"samples": ...}
            ref = ref["samples"]

        pos = node_helpers.conditioning_set_values(cond_pos, {"reference_latents": [ref]}, append=True)
        neg = node_helpers.conditioning_set_values(cond_neg, {"reference_latents": [ref]}, append=True)

        latent = ref * 0.0
        noise = comfy.sample.prepare_noise(latent, int(seed) + bi)
        samples = comfy.sample.sample(model, noise, int(steps), float(cfg), "euler", "simple",
                                      pos, neg, latent, denoise=float(denoise))
        img = vae.decode(samples)
        rec = img[0].detach().float().cpu().numpy()

        paste_region(out, rec, b, det["mask"][y0:y1, x0:x1].copy(),
                     strength=strength, feather=feather)

    return out

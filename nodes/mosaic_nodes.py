"""BSAI 马赛克修复节点。

5 个节点，对应 Jasna 的那条流水线，但完全跑在 ComfyUI 图里：

    BSAI 马赛克检测        → 自动找码区，输出 MASK / BOXES / 预览
    BSAI 马赛克修复（一键）  → 检测 + 裁块 + 超分重建 + 羽化回贴
    BSAI 马赛克区域裁切     → 只把码区裁成小图（给外部重绘 / 放大 / 换模型）
    BSAI 马赛克区域回贴     → 把修好的小块按原位羽化贴回
    BSAI 马赛克框选蒙版     → 手填坐标生成 MASK
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..core.detect import BLOCK_MAX, BLOCK_MIN
from ..core.pipeline import (detect_batch, paste_region, preview_frame, restore_frame,
                             summarize)
from ..core.utils import clamp_box, draw_boxes, feather_mask, mask_from_boxes, parse_boxes

try:
    from comfy.utils import ProgressBar
except Exception:  # 允许脱离 ComfyUI 直接跑自测
    ProgressBar = None


# 检测本身支持 BLOCK_MIN~BLOCK_MAX 之间任意整数（含被缩放后的非整数格距），
# 这里给出常用档位；拿不准就选 auto。
BLOCK_CHOICES = ["auto"] + [str(v) for v in
                            (6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96, 128)
                            if BLOCK_MIN <= v <= BLOCK_MAX]

_ENGINE_TIP = ("修复引擎：auto=接了超分模型就用模型，否则用 lanczos；"
               "upscale_model=Load Upscale Model（4x-UltraSharp / RealESRGAN，细节最好）；"
               "lanczos=无模型基线；none=只回贴不改像素；"
               "flux3=接 flux3 参考重绘模型（model+clip+prompt），整块重画，细节最真但最慢")


def _to_np(images: torch.Tensor) -> np.ndarray:
    return images.detach().cpu().float().numpy()


def _to_img(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _parse_block(v) -> int:
    try:
        return 0 if str(v).lower() == "auto" else int(float(v))
    except Exception:
        return 0


def _split_alpha(images: torch.Tensor):
    if images.shape[-1] == 4:
        return images[..., :3], images[..., 3:4]
    return images, None


def _progress(total: int):
    if ProgressBar is None:
        return None
    try:
        return ProgressBar(max(1, int(total)))
    except Exception:
        return None


# --------------------------------------------------------------------------
# 1) 检测
# --------------------------------------------------------------------------

class BSAIMosaicDetect:
    """自动检测画面里的马赛克区域。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "sensitivity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "越高越容易判为马赛克，误检也更多；默认 0.5"}),
                "block_size": (BLOCK_CHOICES, {"default": "auto",
                                               "tooltip": "马赛克格子边长（像素）；auto=自动估计"}),
                "detect_scope": (["first_frame", "per_frame", "batch_union"], {"default": "first_frame",
                                 "tooltip": "视频批处理时：只测首帧（最稳）/ 每帧都测 / 取整批并集"}),
                "min_area": ("INT", {"default": 64, "min": 8, "max": 262144, "step": 8,
                                     "tooltip": "小于该像素面积的区域丢弃"}),
                "expand": ("INT", {"default": 8, "min": 0, "max": 256, "step": 1,
                                   "tooltip": "框外扩像素，盖住码区边缘的半格"}),
                "max_regions": ("INT", {"default": 16, "min": 1, "max": 64, "step": 1}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "手绘/外部蒙版，给了就优先用它，不再自动检测"}),
                "manual_boxes": ("STRING", {"default": "", "multiline": True,
                                            "tooltip": "手填框 x0,y0,x1,y1；多个用分号分隔"}),
            },
        }

    RETURN_TYPES = ("MASK", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("mask", "boxes", "preview", "info")
    FUNCTION = "run"
    CATEGORY = "BSAI/MosaicRestore"

    def run(self, images, sensitivity, block_size, detect_scope, min_area, expand, max_regions,
            mask=None, manual_boxes=""):
        t0 = time.time()
        rgb, alpha = _split_alpha(images)
        frames = _to_np(rgb)
        dets = detect_batch(frames, sensitivity=sensitivity, block_size=_parse_block(block_size),
                            scope=detect_scope, min_area=min_area, expand=expand,
                            max_regions=max_regions, manual_boxes=manual_boxes, mask=mask)

        masks = np.stack([d["mask"] for d in dets], axis=0) if dets else np.zeros((0, 1, 1), np.float32)
        previews = [preview_frame(f, d) for f, d in zip(frames, dets)]

        info = summarize(dets, elapsed_ms=(time.time() - t0) * 1000,
                         extra={"confidence_by_scale": dets[0].get("per_scale", {}) if dets else {}})
        boxes_json = json.dumps([d.get("boxes", []) for d in dets], ensure_ascii=False)

        return (_to_img(masks), boxes_json, _to_img(np.stack(previews, 0)), info)


# --------------------------------------------------------------------------
# 2) 一键修复
# --------------------------------------------------------------------------

class BSAIMosaicRestore:
    """检测 + 裁块 + 重建 + 回贴，一次跑完。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "engine": (["auto", "upscale_model", "lanczos", "none", "flux3"],
                           {"default": "auto", "tooltip": _ENGINE_TIP}),
                "sensitivity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "检测灵敏度，越高越激进"}),
                "block_size": (BLOCK_CHOICES, {"default": "auto",
                                               "tooltip": "马赛克格子边长；auto=自动估计"}),
                "detect_scope": (["first_frame", "per_frame", "batch_union"], {"default": "first_frame",
                                 "tooltip": "视频批处理：首帧检测最稳；镜头切换多时用 per_frame"}),
                "work_side": ("INT", {"default": 512, "min": 0, "max": 1024, "step": 32,
                                      "tooltip": "修复时把码块缩到该长边再重建（Jasna 默认 256）"}),
                "deblock": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "先软化硬方块边再重建，太高会糊"}),
                "sharpen": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "回贴前轻度 USM"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "回贴不透明度，想保留一点原码可调低"}),
                "feather": ("INT", {"default": 6, "min": 0, "max": 64, "step": 1,
                                    "tooltip": "边缘羽化半径，避免方块接缝"}),
                "min_area": ("INT", {"default": 64, "min": 8, "max": 262144, "step": 8}),
                "expand": ("INT", {"default": 8, "min": 0, "max": 256, "step": 1}),
                "max_regions": ("INT", {"default": 16, "min": 1, "max": 64, "step": 1}),
                "manual_boxes": ("STRING", {"default": "", "multiline": True,
                                            "tooltip": "手填框 x0,y0,x1,y1；多个用分号分隔，填了就跳过自动检测"}),
                "flux3_prompt": ("STRING", {"default": "去马赛克，恢复清晰细节，保持原构图、原光线与原肤色",
                                            "multiline": True,
                                            "tooltip": "engine=flux3 时的提示词：写“要重画成什么”，构图靠参考 latent 锚住"}),
                "flux3_steps": ("INT", {"default": 20, "min": 1, "max": 100, "step": 1,
                                        "tooltip": "flux3 采样步数"}),
                "flux3_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                                        "tooltip": "flux3 用 1.0（蒸馏模型不吃 CFG）"}),
                "flux3_denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05,
                                            "tooltip": "越低越贴近原码区（1.0=整块重画）"}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "外部蒙版（手绘），优先于自动检测"}),
                "upscale_model": ("UPSCALE_MODEL", {"tooltip": "接 Load Upscale Model，engine=auto 时自动启用"}),
                "model": ("MODEL", {"tooltip": "engine=flux3：接 flux3 的 UNETLoader 输出"}),
                "clip": ("CLIP", {"tooltip": "engine=flux3：接 CLIPLoader(type=flux3) + qwen3vl_4b"}),
                "vae": ("VAE", {"tooltip": "engine=flux3：接 flux2-vae.safetensors"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "mask", "preview", "info")
    FUNCTION = "run"
    CATEGORY = "BSAI/MosaicRestore"

    def run(self, images, engine, sensitivity, block_size, detect_scope, work_side, deblock,
            sharpen, strength, feather, min_area, expand, max_regions, manual_boxes="",
            flux3_prompt="去马赛克，恢复清晰细节，保持原构图、原光线与原肤色",
            flux3_steps=20, flux3_cfg=1.0, flux3_denoise=1.0,
            mask=None, upscale_model=None, model=None, clip=None, vae=None):
        t0 = time.time()
        rgb, alpha = _split_alpha(images)
        frames = _to_np(rgb)
        n = len(frames)

        dets = detect_batch(frames, sensitivity=sensitivity, block_size=_parse_block(block_size),
                            scope=detect_scope, min_area=min_area, expand=expand,
                            max_regions=max_regions, manual_boxes=manual_boxes, mask=mask)

        eng = engine.lower()
        if eng == "auto":
            eng = "upscale_model" if upscale_model is not None else "lanczos"
        if eng == "upscale_model" and upscale_model is None:
            eng = "lanczos"
        if eng == "flux3":
            missing = [k for k, v in (("model", model), ("clip", clip), ("vae", vae)) if v is None]
            if missing:
                raise ValueError(
                    "engine=flux3 需要同时接上 " + " / ".join(missing) +
                    "：UNETLoader(Flux3 模型) → model、CLIPLoader(type=flux3 + qwen3vl_4b) → clip、"
                    "VAELoader(flux2-vae.safetensors) → vae")

        pbar = _progress(n)
        outs = []
        for i, (frame, det) in enumerate(zip(frames, dets)):
            if eng == "flux3":
                from ..core.flux3_ref import restore_frame_flux3
                outs.append(restore_frame_flux3(frame, det, model, clip, vae,
                                                prompt=flux3_prompt, steps=flux3_steps,
                                                cfg=flux3_cfg, denoise=flux3_denoise,
                                                feather=feather, strength=strength,
                                                work_side=work_side, seed=20261203 + i * 97))
            else:
                outs.append(restore_frame(frame, det, engine=eng, upscale_model=upscale_model,
                                          work_side=work_side, sharpen=sharpen, deblock=deblock,
                                          strength=strength, feather=feather))
            if pbar is not None:
                pbar.update(1)

        out_np = np.stack(outs, 0) if outs else frames
        out_t = _to_img(out_np)
        if alpha is not None:
            out_t = torch.cat([out_t, alpha.to(out_t.dtype)], dim=-1)

        masks = np.stack([d["mask"] for d in dets], 0) if dets else np.zeros((0, 1, 1), np.float32)
        previews = [preview_frame(f, d) for f, d in zip(frames, dets)]
        info = summarize(dets, elapsed_ms=(time.time() - t0) * 1000,
                         extra={"engine": eng, "images": n})
        return (out_t, _to_img(masks), _to_img(np.stack(previews, 0)), info)


# --------------------------------------------------------------------------
# 3) 裁块 / 4) 回贴
# --------------------------------------------------------------------------

class BSAIMosaicCrop:
    """把码区裁成小图，方便在外面用任意模型重绘 / 超分。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "expand": ("INT", {"default": 8, "min": 0, "max": 256, "step": 1}),
                "work_side": ("INT", {"default": 256, "min": 0, "max": 2048, "step": 32,
                                      "tooltip": "裁块缩放到该长边；0=保持原始像素"}),
                "sensitivity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "block_size": (BLOCK_CHOICES, {"default": "auto"}),
                "detect_scope": (["first_frame", "per_frame", "batch_union"], {"default": "first_frame"}),
                "max_regions": ("INT", {"default": 16, "min": 1, "max": 64, "step": 1}),
            },
            "optional": {
                "mask": ("MASK",),
                "boxes": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "外部框 JSON / x0,y0,x1,y1；留空则自动检测"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "BSAI_MOSAIC_CTX", "STRING", "MASK")
    RETURN_NAMES = ("patches", "ctx", "info", "masks")
    FUNCTION = "run"
    CATEGORY = "BSAI/MosaicRestore"

    def run(self, images, expand, work_side, sensitivity, block_size, detect_scope, max_regions,
            mask=None, boxes=""):
        rgb, _ = _split_alpha(images)
        frames = _to_np(rgb)
        dets = detect_batch(frames, sensitivity=sensitivity, block_size=_parse_block(block_size),
                            scope=detect_scope, min_area=32, expand=expand,
                            max_regions=max_regions, manual_boxes=boxes, mask=mask)

        patches = []
        patch_masks = []
        items = []
        for i, (frame, det) in enumerate(zip(frames, dets)):
            h, w = frame.shape[:2]
            for box in det.get("boxes", []):
                b = clamp_box(box, w, h)
                if not b:
                    continue
                x0, y0, x1, y1 = b
                crop = frame[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                p = torch.from_numpy(np.ascontiguousarray(crop))[None].movedim(-1, -3)
                oh, ow = ch, cw
                if work_side and work_side > 0:
                    scale = float(work_side) / float(max(ch, cw))
                    if abs(scale - 1.0) > 0.02:
                        oh = max(8, int(round(ch * scale)))
                        ow = max(8, int(round(cw * scale)))
                        p = F.interpolate(p, size=(oh, ow), mode="bicubic", align_corners=False,
                                          antialias=True)
                patches.append(p[0].movedim(-3, -1).numpy())
                # 供外接 inpaint 用的码区蒙版：和 patch 同尺寸、同缩放
                m_crop = det["mask"][y0:y1, x0:x1].copy()
                if (oh, ow) != (ch, cw):
                    mt = torch.from_numpy(np.ascontiguousarray(m_crop))[None, None]
                    mt = F.interpolate(mt, size=(oh, ow), mode="nearest")
                    m_crop = mt[0, 0].numpy()
                patch_masks.append(np.ascontiguousarray(m_crop, dtype=np.float32))
                items.append({
                    "img": i, "box": b, "crop_hw": [ch, cw],
                    "mask": det["mask"][y0:y1, x0:x1].copy(),
                })

        if patches:
            ph = max(p.shape[0] for p in patches)
            pw = max(p.shape[1] for p in patches)
            padded = []
            padded_masks = []
            for p, m in zip(patches, patch_masks):
                if p.shape[0] == ph and p.shape[1] == pw:
                    padded.append(p)
                    padded_masks.append(m)
                else:
                    ph_pad = np.pad(p, ((0, ph - p.shape[0]), (0, pw - p.shape[1]), (0, 0)), mode="edge")
                    padded.append(ph_pad)
                    padded_masks.append(np.pad(m, ((0, ph - m.shape[0]), (0, pw - m.shape[1])),
                                               mode="constant", constant_values=0.0))
            patch_t = _to_img(np.stack(padded, 0))
            mask_t = torch.from_numpy(np.stack(padded_masks, 0).astype(np.float32))
        else:
            patch_t = torch.zeros((0, 8, 8, 3), dtype=torch.float32)
            mask_t = torch.zeros((0, 8, 8), dtype=torch.float32)

        ctx = {"items": items, "count": len(items)}
        info = json.dumps({"patches": len(items),
                           "boxes": [it["box"] for it in items][:32]}, ensure_ascii=False)
        return (patch_t, ctx, info, mask_t)


class BSAIMosaicPaste:
    """把修好的小块按原位置羽化贴回整帧，其余像素不动。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "patches": ("IMAGE",),
                "ctx": ("BSAI_MOSAIC_CTX",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "feather": ("INT", {"default": 6, "min": 0, "max": 64, "step": 1,
                                    "tooltip": "羽化半径，和修复节点的 feather 保持一致"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "BSAI/MosaicRestore"

    def run(self, images, patches, ctx, strength, feather):
        rgb, alpha = _split_alpha(images)
        frames = _to_np(rgb)
        patch_np = _to_np(patches) if patches is not None and patches.shape[0] > 0 else []

        out = []
        for i, frame in enumerate(frames):
            canvas = np.array(frame, dtype=np.float32, copy=True)
            h, w = canvas.shape[:2]
            for j, item in enumerate(ctx.get("items", [])):
                if item["img"] != i or j >= len(patch_np):
                    continue
                box = clamp_box(item["box"], w, h)
                if not box:
                    continue
                ch, cw = item["crop_hw"]
                p = torch.from_numpy(np.ascontiguousarray(patch_np[j])).permute(2, 0, 1)[None]
                if p.shape[-2] != ch or p.shape[-1] != cw:
                    p = F.interpolate(p, size=(ch, cw), mode="bicubic", align_corners=False,
                                      antialias=True)
                patch = p[0].permute(1, 2, 0).numpy()
                mask_crop = item.get("mask")
                if mask_crop is None or mask_crop.shape != (ch, cw):
                    mask_crop = np.ones((ch, cw), dtype=np.float32)
                paste_region(canvas, patch, box, mask_crop, strength=strength, feather=feather)
            out.append(canvas)

        result = _to_img(np.stack(out, 0) if out else frames)
        if alpha is not None:
            result = torch.cat([result, alpha.to(result.dtype)], dim=-1)
        return (result,)


# --------------------------------------------------------------------------
# 5) 手填框 -> 蒙版
# --------------------------------------------------------------------------

class BSAIMosaicBBoxMask:
    """手填坐标生成蒙版 / 预览，用于自动检测失灵的画面。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1920, "min": 16, "max": 16384, "step": 8}),
                "height": ("INT", {"default": 1080, "min": 16, "max": 16384, "step": 8}),
                "boxes": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "x0,y0,x1,y1；多个用分号分隔"}),
                "feather": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "可选：接原图则按它的尺寸并叠加框预览"}),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("mask", "preview", "info")
    FUNCTION = "run"
    CATEGORY = "BSAI/MosaicRestore"

    def run(self, width, height, boxes, feather, image=None):
        if image is not None:
            h, w = int(image.shape[1]), int(image.shape[2])
        else:
            w, h = int(width), int(height)
            image = torch.zeros((1, h, w, 3), dtype=torch.float32)

        bl = parse_boxes(boxes, w, h)
        m = mask_from_boxes((h, w), bl)
        alpha = feather_mask(m, feather) if feather > 0 else m
        preview = draw_boxes(_to_np(image)[0], bl)
        info = json.dumps({"boxes": bl, "area": float(m.mean())}, ensure_ascii=False)
        return (torch.from_numpy(np.ascontiguousarray(alpha, dtype=np.float32))[None],
                _to_img(preview[None]), info)


NODE_CLASS_MAPPINGS = {
    "BSAIMosaicDetect": BSAIMosaicDetect,
    "BSAIMosaicRestore": BSAIMosaicRestore,
    "BSAIMosaicCrop": BSAIMosaicCrop,
    "BSAIMosaicPaste": BSAIMosaicPaste,
    "BSAIMosaicBBoxMask": BSAIMosaicBBoxMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAIMosaicDetect": "BSAI 马赛克检测",
    "BSAIMosaicRestore": "BSAI 马赛克修复（一键）",
    "BSAIMosaicCrop": "BSAI 马赛克区域裁切",
    "BSAIMosaicPaste": "BSAI 马赛克区域回贴",
    "BSAIMosaicBBoxMask": "BSAI 马赛克框选蒙版",
}

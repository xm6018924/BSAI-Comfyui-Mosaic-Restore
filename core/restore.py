"""马赛克区域修复（单块）。

对齐 Jasna 的做法：
    裁出的马赛克块先缩到固定尺度（默认 256 长边）→ 送超分/重建引擎 →
    缩回原块尺寸 → 轻度锐化 → 回贴。

引擎：
    * ``upscale_model``：接 ComfyUI 的 Load Upscale Model（4x-UltraSharp / RealESRGAN 等），
      细节最好，推荐；
    * ``lanczos``：无模型基线，双三次 4x + 面积回缩 + USM，只负责抹掉方块边；
    * ``none``：只做颜色对齐与回贴，用于外部已经修好的图。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# 张量工具
# --------------------------------------------------------------------------

def blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """可分离高斯模糊，x: (B,C,H,W)。"""
    if sigma is None or sigma <= 0:
        return x
    r = max(1, int(round(float(sigma) * 2.5)))
    taps = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-(taps * taps) / (2.0 * float(sigma) * float(sigma)))
    kernel = kernel / kernel.sum()
    c = x.shape[1]
    kx = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky, groups=c)
    return x


def unsharp(x: torch.Tensor, amount: float, sigma: float = 1.2) -> torch.Tensor:
    if amount <= 0:
        return x
    return torch.clamp(x + float(amount) * (x - blur2d(x, sigma)), 0.0, 1.0)


def match_color(patch: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """把修复块的均值/标准差对齐到原块，避免模型偏色导致回贴出现色块。

    patch / reference: (B,C,H,W) 0~1；mask: (B,1,H,W) 参与统计的区域（可为 None）。
    """
    if mask is None:
        dims = (2, 3)
        m = None
    else:
        dims = (2, 3)
        m = (mask > 0.5).to(patch.dtype)

    if m is None:
        src_mean = reference.mean(dim=dims, keepdim=True)
        src_std = reference.std(dim=dims, keepdim=True) + 1e-6
        dst_mean = patch.mean(dim=dims, keepdim=True)
        dst_std = patch.std(dim=dims, keepdim=True) + 1e-6
    else:
        wsum = m.sum(dim=dims, keepdim=True).clamp_min(1.0)
        src_mean = (reference * m).sum(dim=dims, keepdim=True) / wsum
        dst_mean = (patch * m).sum(dim=dims, keepdim=True) / wsum
        src_var = (((reference - src_mean) ** 2) * m).sum(dim=dims, keepdim=True) / wsum
        dst_var = (((patch - dst_mean) ** 2) * m).sum(dim=dims, keepdim=True) / wsum
        src_std = torch.sqrt(src_var + 1e-8)
        dst_std = torch.sqrt(dst_var + 1e-8)

    out = (patch - dst_mean) / dst_std * src_std + src_mean
    return torch.clamp(out, 0.0, 1.0)


# --------------------------------------------------------------------------
# 超分引擎
# --------------------------------------------------------------------------

def run_upscale_model(model_desc, image: torch.Tensor, max_side: int = 512) -> torch.Tensor:
    """用 ComfyUI 的 UPSCALE_MODEL 跑一次前向。image: (B,H,W,C) 0~1。"""
    try:
        import comfy.model_management as mm
        get_device = mm.get_torch_device
        load_models = mm.load_models_gpu
    except Exception:  # 脱离 ComfyUI（单测 / 脚本）时的兜底
        mm = None
        get_device = lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")  # noqa: E731
        load_models = None

    patcher = getattr(model_desc, "patcher", None)
    if patcher is not None and load_models is not None:
        load_models([patcher])
    device = get_device()

    inner = getattr(model_desc, "model", model_desc)
    inner = inner.to(device).eval()

    x = image.movedim(-1, -3).to(device=device, dtype=torch.float32)
    if max_side and max(x.shape[-2], x.shape[-1]) > max_side:
        scale = float(max_side) / float(max(x.shape[-2], x.shape[-1]))
        nh = max(8, int(round(x.shape[-2] * scale)))
        nw = max(8, int(round(x.shape[-1] * scale)))
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)

    with torch.inference_mode():
        y = inner(x)
    y = torch.clamp(y, 0.0, 1.0).to(torch.float32).cpu()
    return y.movedim(-3, -1)


def restore_patch(patch: torch.Tensor, block_size: int = 8, engine: str = "lanczos",
                  upscale_model=None, work_side: int = 512, sharpen: float = 0.15,
                  deblock: float = 0.5, color_match: bool = True):
    """修复单个（或一批同尺寸）马赛克块。

    patch: (B,H,W,C) 0~1，返回同尺寸。
    """
    if patch.shape[0] == 0:
        return patch

    h, w = int(patch.shape[1]), int(patch.shape[2])
    x = patch.movedim(-1, -3).to(torch.float32)
    ref = x

    # 0) 先把“马赛克”投回它的真实分辨率：一块 s×s 只有一个颜色，取格心均值再
    #    双三次插回去，硬方块就变成平滑过渡（等效于把信息量还原到 w/s × h/s），
    #    后面的超分模型拿到的是一张“低清照片”而不是“一堆色块”，出图才不是糊块。
    s_int = int(round(float(block_size or 8)))
    if s_int >= 6 and h >= 2 * s_int and w >= 2 * s_int:
        ch = max(1, int(round(h / s_int)))
        cw = max(1, int(round(w / s_int)))
        small = F.interpolate(x, size=(ch, cw), mode="area")
        x = F.interpolate(small, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        deblock = 0.0  # 已经没有硬边可软化了

    # 1) 软化硬方块边：像素化块是“硬阶跃”，先轻度模糊，超分时更容易长出自然细节
    #    sigma 要封顶：大码格（30~60px）按比例算会到 4~6px，那等于把整块抹平，
    #    修复后只剩一团糊 —— 只需要把 1~2px 的硬边化开就够了。
    if deblock and deblock > 0:
        sigma = min(2.5, max(0.6, float(block_size or 8) * 0.22 * float(deblock)))
        x = blur2d(x, sigma)

    engine = (engine or "lanczos").lower()
    if engine == "none":
        y = x
    else:
        # 2) 统一到工作尺度（对齐 Jasna 的“原生 256 修复”）
        xin = x
        if engine == "upscale_model" and upscale_model is not None and work_side and work_side > 0:
            scale = float(work_side) / float(max(h, w))
            if abs(scale - 1.0) > 0.02:
                nh = max(8, int(round(h * scale)))
                nw = max(8, int(round(w * scale)))
                xin = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)

        if engine == "upscale_model" and upscale_model is not None:
            # 3) 超分重建（4x）
            y4 = run_upscale_model(upscale_model, xin.movedim(-3, -1))
            y4 = y4.movedim(-1, -3).to(torch.float32)
        else:
            y4 = F.interpolate(xin, scale_factor=4, mode="bicubic", align_corners=False, antialias=True)

        # 4) 回到原块尺寸（面积降采样，去掉超分带来的过冲）
        y = F.interpolate(y4, size=(h, w), mode="area")

    # 5) 颜色对齐 + 轻锐化
    if color_match:
        y = match_color(y, ref)
    y = unsharp(y, sharpen)
    return y.movedim(-3, -1)

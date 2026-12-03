# 生成 examples/flux_fill_inpaint_workflow.json（ComfyUI UI 格式）
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "examples", "flux_fill_inpaint_workflow.json")

nodes = []
links = []
_lid = [0]


def node(nid, ntype, pos, size, order, widgets=None, inputs=None, outputs=None, title=None):
    n = {
        "id": nid, "type": ntype, "pos": pos, "size": size,
        "flags": {}, "order": order, "mode": 0,
        "inputs": inputs or [], "outputs": outputs or [],
        "properties": {"Node name for S&R": ntype},
        "widgets_values": widgets or [],
    }
    if title:
        n["title"] = title
    nodes.append(n)
    return n


def link(src, src_slot, dst, dst_slot, typ, dst_input_name):
    _lid[0] += 1
    lid = _lid[0]
    links.append([lid, src, src_slot, dst, dst_slot, typ])
    for n in nodes:
        if n["id"] == src:
            n["outputs"][src_slot]["links"] = (n["outputs"][src_slot].get("links") or []) + [lid]
        if n["id"] == dst:
            for inp in n["inputs"]:
                if inp["name"] == dst_input_name:
                    inp["link"] = lid
    return lid


def inp(name, typ):
    return {"name": name, "type": typ, "link": None}


def out(name, typ, slot):
    return {"name": name, "type": typ, "slot_index": slot, "links": []}


# 1 载入原图
node(1, "LoadImage", [40, 320], [320, 380], 0,
     widgets=["f65e6b7c253238cc593ecccc85912e01.jpeg", "image"],
     outputs=[out("IMAGE", "IMAGE", 0), out("MASK", "MASK", 1)])

# 2 裁切码区（自动检测）
node(2, "BSAIMosaicCrop", [400, 300], [360, 300], 1,
     widgets=[12, 768, 0.5, "auto", "first_frame", 4, ""],
     inputs=[inp("images", "IMAGE"), inp("mask", "MASK")],
     outputs=[out("patches", "IMAGE", 0), out("ctx", "BSAI_MOSAIC_CTX", 1),
              out("info", "STRING", 2), out("masks", "MASK", 3)])

# 3 Flux Fill 模型
node(3, "UNETLoader", [40, 40], [340, 100], 2,
     widgets=["flux1-fill-dev.safetensors", "fp8_e4m3fn"],
     outputs=[out("MODEL", "MODEL", 0)])

# 4 双文本编码器
node(4, "DualCLIPLoader", [40, 170], [340, 110], 3,
     widgets=["t5xxl_fp16.safetensors", "clip_l.safetensors", "flux"],
     outputs=[out("CLIP", "CLIP", 0)])

# 5 VAE
node(5, "VAELoader", [40, 740], [340, 60], 4,
     widgets=["ae.safetensors"],
     outputs=[out("VAE", "VAE", 0)])

# 6 正向提示词
node(6, "CLIPTextEncode", [400, 40], [380, 160], 5,
     widgets=["高清人像照片，清晰五官与发丝，自然皮肤纹理，真实光影，与周围画面无缝衔接，无马赛克无方块"],
     inputs=[inp("clip", "CLIP")],
     outputs=[out("CONDITIONING", "CONDITIONING", 0)],
     title="正向提示词（Flux 用自然语言）")

# 7 负向提示词
node(7, "CLIPTextEncode", [400, 220], [380, 90], 6,
     widgets=[""],
     inputs=[inp("clip", "CLIP")],
     outputs=[out("CONDITIONING", "CONDITIONING", 0)],
     title="负向提示词（Flux 基本留空）")

# 8 Flux 引导强度
node(8, "FluxGuidance", [810, 40], [260, 60], 7,
     widgets=[30.0],
     inputs=[inp("conditioning", "CONDITIONING")],
     outputs=[out("CONDITIONING", "CONDITIONING", 0)])

# 9 Inpaint 条件
node(9, "InpaintModelConditioning", [810, 140], [300, 160], 8,
     widgets=[True],
     inputs=[inp("positive", "CONDITIONING"), inp("negative", "CONDITIONING"),
             inp("vae", "VAE"), inp("pixels", "IMAGE"), inp("mask", "MASK")],
     outputs=[out("positive", "CONDITIONING", 0), out("negative", "CONDITIONING", 1),
              out("latent", "LATENT", 2)])

# 10 采样
node(10, "KSampler", [1150, 40], [320, 260], 9,
     widgets=[20261203, "randomize", 20, 1.0, "euler", "simple", 1.0],
     inputs=[inp("model", "MODEL"), inp("positive", "CONDITIONING"),
             inp("negative", "CONDITIONING"), inp("latent_image", "LATENT")],
     outputs=[out("LATENT", "LATENT", 0)])

# 11 解码
node(11, "VAEDecode", [1150, 340], [220, 60], 10,
     inputs=[inp("samples", "LATENT"), inp("vae", "VAE")],
     outputs=[out("IMAGE", "IMAGE", 0)])

# 12 回贴
node(12, "BSAIMosaicPaste", [1410, 160], [300, 150], 11,
     widgets=[1.0, 8],
     inputs=[inp("images", "IMAGE"), inp("patches", "IMAGE"), inp("ctx", "BSAI_MOSAIC_CTX")],
     outputs=[out("image", "IMAGE", 0)])

# 13 保存
node(13, "SaveImage", [1750, 40], [420, 400], 12,
     widgets=["mosaic_flux_fixed/fixed"],
     inputs=[inp("images", "IMAGE")])

# 14 预览
node(14, "PreviewImage", [1750, 480], [420, 400], 13,
     inputs=[inp("images", "IMAGE")])

# 15 说明
node(15, "MarkdownNote", [830, 340], [560, 320], 14,
     widgets=["## Flux Fill 重绘示例\n\n"
              "1. `BSAI 马赛克区域裁切` 自动找码区，输出 **patches / masks / ctx**；\n"
              "2. Flux Fill 在 patch 内按 mask 重绘（模型：`flux1-fill-dev.safetensors`）；\n"
              "3. `BSAI 马赛克区域回贴` 用 ctx 把结果羽化贴回，**码区外像素不动**。\n\n"
              "**必须**把 `flux1-fill-dev.safetensors` 放到 `models/diffusion_models/`，\n"
              "`t5xxl_fp16` / `clip_l` / `ae.safetensors` 已有可直用。\n\n"
              "提示词里写清主体（人/物体 + 场景），Flux 会照着重绘；\n"
              "步数 20、cfg 1、guidance 30 是编辑任务的常用组合。"],
     title="使用说明")

# 连线
link(1, 0, 2, 0, "IMAGE", "images")
link(4, 0, 6, 0, "CLIP", "clip")
link(4, 0, 7, 0, "CLIP", "clip")
link(6, 0, 8, 0, "CONDITIONING", "conditioning")
link(8, 0, 9, 0, "CONDITIONING", "positive")
link(7, 0, 9, 1, "CONDITIONING", "negative")
link(5, 0, 9, 2, "VAE", "vae")
link(2, 0, 9, 3, "IMAGE", "pixels")
link(2, 3, 9, 4, "MASK", "mask")
link(3, 0, 10, 0, "MODEL", "model")
link(9, 0, 10, 1, "CONDITIONING", "positive")
link(9, 1, 10, 2, "CONDITIONING", "negative")
link(9, 2, 10, 3, "LATENT", "latent_image")
link(10, 0, 11, 0, "LATENT", "samples")
link(5, 0, 11, 1, "VAE", "vae")
link(1, 0, 12, 0, "IMAGE", "images")
link(11, 0, 12, 1, "IMAGE", "patches")
link(2, 1, 12, 2, "BSAI_MOSAIC_CTX", "ctx")
link(12, 0, 13, 0, "IMAGE", "images")
link(12, 0, 14, 0, "IMAGE", "images")

wf = {
    "last_node_id": 15,
    "last_link_id": _lid[0],
    "nodes": nodes,
    "links": links,
    "groups": [],
    "config": {},
    "extra": {"ds": {"scale": 0.75, "offset": [0, 0]}},
    "version": 0.4,
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(wf, f, ensure_ascii=False, indent=2)
print("written", OUT, "nodes", len(nodes), "links", len(links))

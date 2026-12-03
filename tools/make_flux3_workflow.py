# 生成 examples/flux3_edit_workflow.json（flux3-image-klein 参考重绘版）
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "examples", "flux3_edit_workflow.json")

nodes, links = [], []
_lid = [0]


def node(nid, ntype, pos, size, order, widgets=None, inputs=None, outputs=None, title=None):
    n = {"id": nid, "type": ntype, "pos": pos, "size": size, "flags": {}, "order": order,
         "mode": 0, "inputs": inputs or [], "outputs": outputs or [],
         "properties": {"Node name for S&R": ntype}, "widgets_values": widgets or []}
    if title:
        n["title"] = title
    nodes.append(n)
    return n


def inp(name, typ):
    return {"name": name, "type": typ, "link": None}


def out(name, typ, slot):
    return {"name": name, "type": typ, "slot_index": slot, "links": []}


def link(src, sslot, dst, dslot, typ, name):
    _lid[0] += 1
    lid = _lid[0]
    links.append([lid, src, sslot, dst, dslot, typ])
    for n in nodes:
        if n["id"] == src:
            lst = n["outputs"][sslot].get("links") or []
            n["outputs"][sslot]["links"] = lst + [lid]
        if n["id"] == dst:
            for port in n["inputs"]:
                if port["name"] == name:
                    port["link"] = lid


node(1, "LoadImage", [20, 300], [320, 380], 0,
     widgets=["example.png", "image"],
     outputs=[out("IMAGE", "IMAGE", 0), out("MASK", "MASK", 1)])

node(2, "BSAIMosaicCrop", [380, 290], [360, 300], 1,
     widgets=[12, 768, 0.5, "auto", "first_frame", 4, ""],
     inputs=[inp("images", "IMAGE"), inp("mask", "MASK")],
     outputs=[out("patches", "IMAGE", 0), out("ctx", "BSAI_MOSAIC_CTX", 1),
              out("info", "STRING", 2), out("masks", "MASK", 3)])

node(3, "UNETLoader", [20, 30], [360, 82], 2,
     widgets=["Flux3\\flux3-image-klein-int8-convrot.safetensors", "default"],
     outputs=[out("MODEL", "MODEL", 0)], title="UNet（flux3 不是 fill 模型）")

node(4, "CLIPLoader", [20, 140], [360, 106], 3,
     widgets=["qwen3vl_4b_bf16.safetensors", "flux3", "default"],
     outputs=[out("CLIP", "CLIP", 0)], title="CLIP（type 必须选 flux3）")

node(5, "VAELoader", [20, 700], [360, 58], 4,
     widgets=["flux2-vae.safetensors"],
     outputs=[out("VAE", "VAE", 0)])

node(6, "CLIPTextEncode", [400, 30], [380, 150], 5,
     widgets=["去马赛克，恢复清晰细节，保持原构图、原光线、原肤色与背景"],
     inputs=[inp("clip", "CLIP")],
     outputs=[out("CONDITIONING", "CONDITIONING", 0)], title="正向提示词")

node(7, "CLIPTextEncode", [400, 200], [380, 80], 6,
     widgets=[""],
     inputs=[inp("clip", "CLIP")],
     outputs=[out("CONDITIONING", "CONDITIONING", 0)], title="负向提示词（留空）")

node(8, "VAEEncode", [800, 330], [220, 46], 7,
     inputs=[inp("pixels", "IMAGE"), inp("vae", "VAE")],
     outputs=[out("LATENT", "LATENT", 0)], title="码区 → latent（同时当参考图）")

node(9, "ReferenceLatent", [800, 130], [300, 80], 8,
     inputs=[inp("conditioning", "CONDITIONING"), inp("latent", "LATENT")],
     outputs=[out("CONDITIONING", "CONDITIONING", 0)], title="Set Reference Latent")

node(10, "KSampler", [1140, 30], [320, 262], 9,
     widgets=[20261203, "randomize", 20, 1.0, "euler", "simple", 1.0],
     inputs=[inp("model", "MODEL"), inp("positive", "CONDITIONING"),
             inp("negative", "CONDITIONING"), inp("latent_image", "LATENT")],
     outputs=[out("LATENT", "LATENT", 0)])

node(11, "VAEDecode", [1140, 330], [220, 46], 10,
     inputs=[inp("samples", "LATENT"), inp("vae", "VAE")],
     outputs=[out("IMAGE", "IMAGE", 0)])

node(12, "BSAIMosaicPaste", [1400, 150], [300, 150], 11,
     widgets=[1.0, 8],
     inputs=[inp("images", "IMAGE"), inp("patches", "IMAGE"), inp("ctx", "BSAI_MOSAIC_CTX")],
     outputs=[out("image", "IMAGE", 0)])

node(13, "SaveImage", [1740, 30], [420, 380], 12,
     widgets=["mosaic_flux3_fixed/fixed"],
     inputs=[inp("images", "IMAGE")])

node(14, "PreviewImage", [1740, 450], [420, 380], 13,
     inputs=[inp("images", "IMAGE")])

node(15, "MarkdownNote", [800, 470], [560, 260], 14,
     widgets=["## flux3 参考重绘（无 fill 权重也能出图）\n\n"
              "链路：`裁切 → VAEEncode → Set Reference Latent → KSampler → 解码 → 回贴`。\n\n"
              "- flux3-image-klein 是**参考图重绘**模型，不是 fill：靠 `reference_latents` 把码区原图丢给模型整块重画；\n"
              "- CLIP 必须是 `CLIPLoader` + `type=flux3` + `qwen3vl_4b_*`（8 层拼接 20480 维），**不能**用 t5xxl+clip_l 的 flux 组合；\n"
              "- VAE 用 `flux2-vae.safetensors`，不是 `ae.safetensors`；\n"
              "- `work_side` 决定重绘分辨率，flux3 吃 768~1024 比较稳；`feather` 控制贴回接缝。\n\n"
              "提示词负责“重画成什么”，Flux 会保留参考图的构图与配色。"],
     title="使用说明")

link(1, 0, 2, 0, "IMAGE", "images")
link(4, 0, 6, 0, "CLIP", "clip")
link(4, 0, 7, 0, "CLIP", "clip")
link(2, 0, 8, 0, "IMAGE", "pixels")
link(5, 0, 8, 1, "VAE", "vae")
link(8, 0, 9, 1, "LATENT", "latent")
link(6, 0, 9, 0, "CONDITIONING", "conditioning")
link(3, 0, 10, 0, "MODEL", "model")
link(9, 0, 10, 1, "CONDITIONING", "positive")
link(7, 0, 10, 2, "CONDITIONING", "negative")
link(8, 0, 10, 3, "LATENT", "latent_image")
link(10, 0, 11, 0, "LATENT", "samples")
link(5, 0, 11, 1, "VAE", "vae")
link(1, 0, 12, 0, "IMAGE", "images")
link(11, 0, 12, 1, "IMAGE", "patches")
link(2, 1, 12, 2, "BSAI_MOSAIC_CTX", "ctx")
link(12, 0, 13, 0, "IMAGE", "images")
link(12, 0, 14, 0, "IMAGE", "images")

wf = {"last_node_id": 15, "last_link_id": _lid[0], "nodes": nodes, "links": links,
      "groups": [], "config": {}, "extra": {"ds": {"scale": 0.7, "offset": [0, 0]}}, "version": 0.4}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(wf, f, ensure_ascii=False, indent=2)
print("written", OUT, "nodes", len(nodes), "links", len(links))

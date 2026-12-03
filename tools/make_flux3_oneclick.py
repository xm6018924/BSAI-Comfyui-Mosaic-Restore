# 生成 examples/flux3_oneclick_workflow.json（一键修复 engine=flux3 版）
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "examples", "flux3_oneclick_workflow.json")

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
            n["outputs"][sslot]["links"] = (n["outputs"][sslot].get("links") or []) + [lid]
        if n["id"] == dst:
            for port in n["inputs"]:
                if port["name"] == name:
                    port["link"] = lid


node(1, "LoadImage", [20, 360], [320, 380], 0,
     widgets=["example.png", "image"],
     outputs=[out("IMAGE", "IMAGE", 0), out("MASK", "MASK", 1)])

node(2, "UNETLoader", [20, 20], [360, 82], 1,
     widgets=["Flux3\\flux3-image-klein-int8-convrot.safetensors", "default"],
     outputs=[out("MODEL", "MODEL", 0)], title="flux3 UNet")

node(3, "CLIPLoader", [20, 120], [360, 106], 2,
     widgets=["qwen3vl_4b_bf16.safetensors", "flux3", "default"],
     outputs=[out("CLIP", "CLIP", 0)], title="CLIPLoader（type=flux3）")

node(4, "VAELoader", [20, 250], [360, 58], 3,
     widgets=["flux2-vae.safetensors"],
     outputs=[out("VAE", "VAE", 0)])

node(5, "BSAIMosaicRestore", [420, 20], [420, 700], 4,
     widgets=["flux3", 0.5, "auto", "first_frame", 768, 0.5, 0.15, 1.0, 8, 64, 12, 8, "",
              "去马赛克，恢复清晰细节，保持原构图、原光线与原肤色", 20, 1.0, 1.0],
     inputs=[inp("images", "IMAGE"), inp("mask", "MASK"), inp("upscale_model", "UPSCALE_MODEL"),
             inp("model", "MODEL"), inp("clip", "CLIP"), inp("vae", "VAE")],
     outputs=[out("image", "IMAGE", 0), out("mask", "MASK", 1),
              out("preview", "IMAGE", 2), out("info", "STRING", 3)],
     title="BSAI 马赛克修复（engine=flux3）")

node(6, "SaveImage", [880, 20], [420, 380], 5,
     widgets=["mosaic_flux3_oneclick/fixed"],
     inputs=[inp("images", "IMAGE")])

node(7, "PreviewImage", [880, 430], [420, 380], 6,
     inputs=[inp("images", "IMAGE")])

node(8, "MarkdownNote", [880, 830], [500, 220], 7,
     widgets=["## 一键 flux3 修复\n\n"
              "`BSAI 马赛克修复` 把 engine 选成 **flux3**，再接三个模型输入：\n\n"
              "- `model`：`UNETLoader` → `Flux3\\flux3-image-klein-int8-convrot.safetensors`\n"
              "- `clip`：`CLIPLoader` + `type=flux3` + `qwen3vl_4b_bf16.safetensors`\n"
              "- `vae`：`flux2-vae.safetensors`\n\n"
              "检测、逐框重绘、羽化回贴都在节点内部完成；`flux3_denoise` 调低可让结果更贴原图。"],
     title="使用说明")

link(1, 0, 5, 0, "IMAGE", "images")
link(2, 0, 5, 3, "MODEL", "model")
link(3, 0, 5, 4, "CLIP", "clip")
link(4, 0, 5, 5, "VAE", "vae")
link(5, 0, 6, 0, "IMAGE", "images")
link(5, 0, 7, 0, "IMAGE", "images")

wf = {"last_node_id": 8, "last_link_id": _lid[0], "nodes": nodes, "links": links,
      "groups": [], "config": {}, "extra": {"ds": {"scale": 0.7, "offset": [0, 0]}}, "version": 0.4}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(wf, f, ensure_ascii=False, indent=2)
print("written", OUT, "nodes", len(nodes), "links", len(links))

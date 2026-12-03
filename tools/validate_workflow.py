"""把 examples 里的 UI 工作流转成 API prompt 并提交给本地 ComfyUI，检查图能否通过校验。

用法：python tools/validate_workflow.py examples\flux_fill_inpaint_workflow.json [--port 8181] [--dry]
"""
from __future__ import annotations

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8181"

# 仅 UI 有、后端没有的控件
UI_ONLY = {"KSampler": {"control_after_generate"},
           "KSamplerAdvanced": {"control_after_generate"},
           "SaveImage": set(), "LoadImage": set()}

SCALARS = ("INT", "FLOAT", "STRING", "BOOLEAN")


def api(url, data=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def widget_inputs(info, node_type):
    inp = info["input"]
    names = []
    for sect in ("required", "optional"):
        for k, v in (inp.get(sect) or {}).items():
            t = v[0]
            if isinstance(t, list) or t in SCALARS:
                names.append(k)
    drop = UI_ONLY.get(node_type, set())
    return [n for n in names if n not in drop]


def build(wf):
    nodes = {n["id"]: n for n in wf["nodes"] if n["type"] != "MarkdownNote"}
    types = {n["type"] for n in nodes.values()}
    info = {}
    for t in types:
        info[t] = api(f"{BASE}/object_info/{t}")[t]

    prompt = {}
    for nid, n in nodes.items():
        t = n["type"]
        wnames = widget_inputs(info[t], t)
        wv = list(n.get("widgets_values") or [])
        # KSampler 的 control_after_generate 是 UI 插进去的
        if t in ("KSampler", "KSamplerAdvanced") and len(wv) == len(wnames) + 1:
            wv = wv[:1] + wv[2:]
        ins = {}
        if len(wv) != len(wnames):
            print(f"[warn] {t}#{nid} widget 数 {len(wv)} != 定义 {len(wnames)} ({wnames})")
        for k, v in zip(wnames, wv):
            ins[k] = v
        for i, port in enumerate(n.get("inputs") or []):
            if port.get("link") is None:
                continue
            lid = port["link"]
            src = next((l for l in wf["links"] if l[0] == lid), None)
            if not src:
                raise SystemExit(f"link {lid} 不存在（{t}#{nid}.{port['name']}）")
            ins[port["name"]] = [str(src[1]), src[2]]
        prompt[str(nid)] = {"class_type": t, "inputs": ins}
    return prompt


def main():
    path = sys.argv[1]
    with open(path, encoding="utf-8") as f:
        wf = json.load(f)
    prompt = build(wf)
    print("API 节点数", len(prompt))
    if "--dry" in sys.argv:
        print(json.dumps(prompt, ensure_ascii=False, indent=2)[:3000])
        return
    try:
        r = api(f"{BASE}/prompt", {"prompt": prompt, "client_id": "bsai-validate"})
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print("HTTP", e.code)
        try:
            j = json.loads(body)
            print("error:", j.get("error"))
            for nid, err in (j.get("node_errors") or {}).items():
                print(f"  node {nid} ({err.get('class_type')}):")
                for x in err.get("errors", []):
                    print("    -", x.get("message"), "|", x.get("details"))
        except Exception:
            print(body[:2000])
        return 1
    print("已入队 prompt_id", r.get("prompt_id"))


if __name__ == "__main__":
    raise SystemExit(main() or 0)

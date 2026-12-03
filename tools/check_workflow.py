r"""离线结构校验：不开 ComfyUI，检查 UI 工作流 JSON 的连线自洽性。

用法：python tools/check_workflow.py examples\*.json
"""
import glob
import json
import os
import sys


def check(path):
    with open(path, encoding="utf-8") as f:
        wf = json.load(f)
    nodes = {n["id"]: n for n in wf["nodes"]}
    links = {l[0]: l for l in wf["links"]}
    errs = []

    if wf.get("last_node_id") != max(nodes):
        errs.append(f"last_node_id={wf.get('last_node_id')} 与实际最大 id {max(nodes)} 不一致")
    if wf.get("last_link_id") != max(links):
        errs.append(f"last_link_id={wf.get('last_link_id')} 与实际最大 link {max(links)} 不一致")

    for lid, src, sslot, dst, dslot, typ in wf["links"]:
        if src not in nodes:
            errs.append(f"link {lid}: 源节点 {src} 不存在")
            continue
        if dst not in nodes:
            errs.append(f"link {lid}: 目标节点 {dst} 不存在")
            continue
        so = nodes[src]["outputs"]
        if sslot >= len(so):
            errs.append(f"link {lid}: {nodes[src]['type']}#{src} 没有输出槽 {sslot}")
            continue
        if so[sslot]["type"] != typ:
            errs.append(f"link {lid}: 输出类型 {so[sslot]['type']} != 连线类型 {typ}")
        if lid not in (so[sslot].get("links") or []):
            errs.append(f"link {lid}: 源端 {nodes[src]['type']}#{src}.{so[sslot]['name']} 未登记该连线")

        di = nodes[dst]["inputs"]
        if dslot >= len(di):
            errs.append(f"link {lid}: {nodes[dst]['type']}#{dst} 没有输入槽 {dslot}")
            continue
        if di[dslot]["type"] not in (typ, "*"):
            errs.append(f"link {lid}: 输入类型 {di[dslot]['type']} != {typ}")
        if di[dslot].get("link") != lid:
            errs.append(f"link {lid}: 目标端 {nodes[dst]['type']}#{dst}.{di[dslot]['name']} 未指向该连线")

    for nid, n in nodes.items():
        for i, port in enumerate(n.get("inputs") or []):
            lid = port.get("link")
            if lid is not None and lid not in links:
                errs.append(f"{n['type']}#{nid}.{port['name']} 引用了不存在的 link {lid}")
            if lid is not None and lid in links and links[lid][3] != nid:
                errs.append(f"{n['type']}#{nid}.{port['name']} 的 link {lid} 指向别的节点")

    print(f"{os.path.basename(path)}: {len(nodes)} 节点 / {len(links)} 连线 -> "
          + ("OK" if not errs else f"{len(errs)} 个问题"))
    for e in errs:
        print("   -", e)
    return not errs


def main():
    pats = sys.argv[1:] or [os.path.join("examples", "*.json")]
    files = []
    for p in pats:
        files += glob.glob(p)
    ok = all([check(f) for f in sorted(files)])
    print("ALL OK" if ok else "HAS ERRORS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

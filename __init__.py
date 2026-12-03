"""BSAI-Comfyui-Mosaic-Restore

视频/图片马赛克修复节点包（纯 ComfyUI 原生实现，不需要额外推理后端）。

流水线对齐 Jasna：自动找出码区 → 裁出该块 → 缩到工作尺度重建 →
二次锐化 → 只把这一块羽化贴回，画面其余像素一律不动。

节点：
    BSAI 马赛克检测 / 马赛克修复（一键） / 区域裁切 / 区域回贴 / 框选蒙版
"""
import logging

from .nodes.mosaic_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

_LOG = logging.getLogger("BSAI.MosaicRestore")
_LOG.info("BSAI Mosaic-Restore loaded: %d nodes", len(NODE_CLASS_MAPPINGS))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

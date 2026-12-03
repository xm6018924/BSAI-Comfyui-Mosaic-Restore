# BSAI-Comfyui-Mosaic-Restore

ComfyUI 里的**马赛克（像素化）区域检测 + 修复**节点包。

思路对应 [Kruk2/jasna](https://github.com/Kruk2/jasna) 那条流水线——**先找出码区 → 只裁这一块 →
在固定尺度上重建 → 二次放大/锐化 → 羽化贴回，码区以外一个像素都不动**；但检测与重建都是本包
独立实现：

* **检测**：纯信号处理的格线分析（不需要任何检测模型、不需要 License code）；
* **重建**：直接吃 ComfyUI 现成的 `UPSCALE_MODEL`（4x-UltraSharp / RealESRGAN / …），
  或内置的 lanczos 基线，也可以用「裁切 / 回贴」两个节点外接任意重绘、放大、换脸、inpaint 流程。

> 不含 jasna / Lada 的任何代码与模型，也不依赖它们的赞助 License。

![对比](examples/demo_zoom.jpg)

左：原图 ｜ 中：12px 马赛克 ｜ 右：本插件修复（4x-UltraSharp，未改动码区外像素）

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/xm6018924/BSAI-Comfyui-Mosaic-Restore.git
```

或者直接把整个目录拷进 `ComfyUI/custom_nodes/`，重启 ComfyUI 即可。依赖只有
`numpy / torch / Pillow`，`scipy` 可选（有它会做形态学清理，没有也能跑）。

菜单分类：`BSAI / MosaicRestore`。示例流程见 `examples/mosaic_restore_workflow.json`。

---

## 五个节点

| 节点 | 作用 | 什么时候用 |
| --- | --- | --- |
| **BSAI 马赛克检测** | 自动找码区，输出 MASK / BOXES / 预览 / 诊断信息 | 想先看看检测准不准，或要把 MASK 接到别的节点 |
| **BSAI 马赛克修复（一键）** | 检测 → 裁块 → 重建 → 羽化回贴，一步出图 | 90% 的场景用这个 |
| **BSAI 马赛克区域裁切** | 只把码区裁成小图 + 上下文 | 想用别的模型重绘（Flux / SDXL inpaint / 换脸） |
| **BSAI 马赛克区域回贴** | 把修好的小块按原位羽化贴回 | 配合上一个节点，做成「裁切→外部处理→回贴」 |
| **BSAI 马赛克框选蒙版** | 手填坐标生成 MASK | 自动检测拿不准时兜底 |

### 一键修复的参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `engine` | auto | `auto` 接了超分模型就用模型，否则 lanczos；`upscale_model` 强制用模型；`lanczos` 无模型基线（只管抹方块）；`none` 只回贴 |
| `sensitivity` | 0.5 | 越高越激进，误检也更多 |
| `block_size` | auto | 格子边长；已知码块大小（6/8/12/16/20/24/32…）时直接填，检测更快更稳 |
| `detect_scope` | first_frame | 视频批次：只测首帧（最稳）/ 每帧都测 / 整批并集 |
| `work_side` | 512 | 重建前把码块缩到该长边（jasna 原生是 256；大码区用 512 细节更好） |
| `deblock` | 0.5 | 先把硬方块边软化，再交给模型，出图更自然 |
| `sharpen` | 0.15 | 回贴前轻度 USM |
| `strength` | 1.0 | 回贴不透明度；想让码区「半修复」可以调到 0.6~0.8 |
| `feather` | 6 | 边缘羽化，避免接缝 |
| `manual_boxes` | 空 | 手填 `x0,y0,x1,y1`，多个用 `;` 分隔；填了就跳过自动检测 |

### 推荐组合

* **照片 / 视频帧**：`engine=auto` + `4x-UltraSharp` + `work_side=512` + `feather=6`
* **平涂插画 / 二次元**：`engine=lanczos`（模型容易把色块啃出杂色）+ `deblock=0.7`
* **只想抹掉方块、保住画面**：`engine=lanczos` + `sharpen=0` + `strength=0.9`
* **外接重绘**：裁切 →（Flux / inpaint）→ 回贴，`work_side` 按你的重绘模型定

示例流程图：`examples/mosaic_restore_workflow.json`（LoadImage + UpscaleModelLoader + 一键修复 + SaveImage）。

---

## 检测是怎么工作的

像素化 = 把画面切成 `s×s` 格子、每格填同一个均值，于是该区域同时满足：

1. **强阶跃只出现在格线上**（格线周期性）——用梯度投影剖面的自相关找这个 `lag`，
   自然纹理的自相关只会单调衰减，不会在某个 lag 上冒尖；
2. **块内完全死平** —— 用「块均值重建残差≈0」验证，这条能排除「平涂画面上的一根长边」；
3. 置信度按**合格面积**打分，不是按单点最大值，避免一处误判拉高整图。

相位（格子从哪一列/行起算）先由投影能量定，再用合格面积实测校准；JPEG 的 8×8 网格会把峰值
拉到半周期或四分之一周期，这时会自动试几个备选相位。最后做形态学清理、块对齐、外扩、相邻框合并。

---

## 自测

```bash
python tools/self_test.py                     # 合成真值用例：IoU / 区域内 PSNR / 框外是否零改动 / 干净图误检 / JPEG 鲁棒性
python tools/self_test.py --model ".../4x-UltraSharp.pth"
python tools/node_smoke.py                    # 5 个节点类逐个跑通（不需要 ComfyUI 服务）
python tools/make_demo.py --image ...         # 生成对比样张
```

真实照片（1280×720，Krea2 出图）上的结果：

| 用例 | 检出 scale | IoU | PSNR 进 → 出 | 框外改动 |
| --- | --- | --- | --- | --- |
| 大码区 s=12 | 12 | 0.82 | 26.31 → 26.80 | 0 |
| 中码区 s=16（相位 5） | 16 | 0.76 | 23.72 → 24.15 | 0 |
| 小码区 s=8（相位 3） | 8 | 0.69 | 21.78 → 22.14 | 0 |
| 大码区 s=24 | 24 | 0.71 | 24.08 → 24.75 | 0 |
| JPEG85 压缩后 s=16 | 16 | 0.79 | 24.63 → 25.13 | 0 |
| 整帧 s=20 | 20 | 1.00 | 22.73 → 23.64 | 0 |
| 干净画面 | — | 0 框 | — | — |

（`lanczos` 引擎；接 4x-UltraSharp 时 IoU 不变，PSNR 见 `--model` 跑出来的表。用 GAN 类超分模型时
PSNR 不是合适指标——模型会「补」出纹理，和真值必然有出入，看画面更准。）

---

## 局限（重要）

* **马赛克是不可逆的信息删除**。本插件做的是「按上下文重建合理纹理」，不是「还原真相」，
  大格子（s ≥ 20）或人脸关键特征被完全覆盖时，细节只能编。
* 纯平涂、高对比的插画/卡通图：方块边界处丢了边缘信息，只能平滑过渡，看起来会略糊；
  这类内容用 `lanczos` + 低 `sharpen` 更稳。
* 检测依赖「格子规整」。如果码区被二次缩放、旋转、或者格子边长不是整数倍，
  自动检测会失手——此时用 `manual_boxes` 或 `BSAI 马赛克框选蒙版`。
* 检测耗时：1280×720 约 0.3~0.8s/帧（相位需要回退时更久）；视频长片段建议 `detect_scope=first_frame`。
* 修复耗时：每个码区一次模型前向，512 输入 4x 放大的量级。

---

## 许可

本包代码为独立实现，未包含 jasna / Lada 的代码或权重，采用 MIT 许可。
`jasna` 本身是 AGPL-3.0，如果你要把它和本包一起分发，请注意各自的许可边界。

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
| **BSAI 马赛克区域裁切** | 只把码区裁成小图 + 上下文（`patches / ctx / info / masks`） | 想用别的模型重绘（Flux Fill / SDXL inpaint / 换脸） |
| **BSAI 马赛克区域回贴** | 把修好的小块按原位羽化贴回 | 配合上一个节点，做成「裁切→外部处理→回贴」 |
| **BSAI 马赛克框选蒙版** | 手填坐标生成 MASK | 自动检测拿不准时兜底 |

### 一键修复的参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `engine` | auto | `auto` 接了超分模型就用模型，否则 lanczos；`upscale_model` 强制用模型；`lanczos` 无模型基线（只管抹方块）；`none` 只回贴；`flux3` 逐框交给 flux3 参考重绘（要接 model/clip/vae） |
| `sensitivity` | 0.5 | 越高越激进，误检也更多 |
| `block_size` | auto | 格子边长；已知码块大小（6/8/12/16/20/24/32…）时直接填，检测更快更稳 |
| `detect_scope` | first_frame | 视频批次：只测首帧（最稳）/ 每帧都测 / 整批并集 |
| `work_side` | 512 | 重建前把码块缩到该长边（jasna 原生是 256；大码区用 512 细节更好） |
| `deblock` | 0.5 | 先把硬方块边软化，再交给模型，出图更自然 |
| `sharpen` | 0.15 | 回贴前轻度 USM |
| `strength` | 1.0 | 回贴不透明度；想让码区「半修复」可以调到 0.6~0.8 |
| `feather` | 6 | 边缘羽化，避免接缝 |
| `manual_boxes` | 空 | 手填 `x0,y0,x1,y1`，多个用 `;` 分隔；填了就跳过自动检测 |
| `flux3_prompt` | 去马赛克… | 只在 `engine=flux3` 时生效：写「要重画成什么」，构图由参考 latent 锚住 |
| `flux3_steps` | 20 | flux3 采样步数 |
| `flux3_cfg` | 1.0 | flux3 是蒸馏模型，基本不吃 CFG |
| `flux3_denoise` | 1.0 | 调低（0.5~0.7）会更贴原码区，调高更"敢重画" |

### 推荐组合

* **照片 / 视频帧**：`engine=auto` + `4x-UltraSharp` + `work_side=512` + `feather=6`
* **平涂插画 / 二次元**：`engine=lanczos`（模型容易把色块啃出杂色）+ `deblock=0.7`
* **只想抹掉方块、保住画面**：`engine=lanczos` + `sharpen=0` + `strength=0.9`
* **外接重绘**：裁切 →（Flux Fill / inpaint）→ 回贴，`work_side` 按你的重绘模型定

示例流程图：`examples/mosaic_restore_workflow.json`（LoadImage + UpscaleModelLoader + 一键修复 + SaveImage）。

---

## Flux Fill 重绘（真的把细节长回来）

超分只能把「已有的色块」摊平，长不出不存在的五官。当码块很大（比如 38px 格子 → 有效分辨率只有 19×25）时，唯一出路是**让扩散模型按提示词重绘码区**，再用回贴保住码区外的像素。

`examples/flux_fill_inpaint_workflow.json` 就是这条链路：

```
LoadImage ─┬─→ BSAI 马赛克区域裁切 ─ patches ─┐
           │            └──── masks ─────────┤
           │                                ↓
           │                       InpaintModelConditioning ← VAE / ±提示词
           │                                ↓
           │                    KSampler(flux fill) → VAEDecode
           │                                ↓
           └──────────────────→ BSAI 马赛克区域回贴 → SaveImage / PreviewImage
```

* 裁切节点新加的 **`masks`** 输出就是给 inpaint 用的码区蒙版（和 `patches` 同尺寸，`work_side` 缩放同步），`ctx` 负责记住每块的原位置，回贴时不用你手动对位。
* 需要把 **`flux1-fill-dev.safetensors`** 放到 `models/diffusion_models/`（fp8 版约 12GB）；`t5xxl_fp16` / `clip_l.safetensors` / `ae.safetensors` 一般已有。
* `DualCLIPLoader` 的 `type` 必须选 `flux`；`KSampler` 用 `steps=20 / cfg=1.0 / euler+simple`，`FluxGuidance` 给 30（编辑任务的常用值，想更贴原图可降到 10~15）。
* 提示词写「主体 + 场景 + 质感」，例如「清晰人像照片，五官清晰，自然皮肤纹理，与周围画面无缝衔接，无方块」——Flux 靠这句话决定重绘内容。
* 没装 fill 模型时，图会在 `UNETLoader` 处停下报「Value not in list」，其余连线可直接复用。

---

## flux3 参考重绘（没有 fill 权重也能走）

`examples/flux3_edit_workflow.json` 是另一条路：用**参考图重绘**代替 inpaint。

```
LoadImage ─→ 裁切 ─ patches ─→ VAEEncode ─┬─→ ReferenceLatent → KSampler → VAEDecode → 回贴
                     └── ctx ─────────────┴──────────────────────────────────────────────┘
```

关键点，接错就会报 `mat1 and mat2 shapes cannot be multiplied`：

| 位置 | flux3 必须这么配 | 常见错误 |
| --- | --- | --- |
| `UNETLoader` | `Flux3\flux3-image-klein-int8-convrot.safetensors` | — |
| CLIP | `CLIPLoader` + `type=flux3` + `qwen3vl_4b_bf16`（8 层拼接 → 20480 维） | 用 `DualCLIPLoader(t5xxl+clip_l, flux)`（4096 维）必然乘不起来 |
| VAE | `flux2-vae.safetensors` | 用 `ae.safetensors`（Flux.1 的） |
| 条件 | `ReferenceLatent` 把码区 latent 挂到正向条件上 | 用 `InpaintModelConditioning`（它给的是 concat_latent + noise_mask，不是 flux3 的 reference_latents） |

flux3 拿到参考 latent 后是**整块重画**，所以 `masks` 在这条链路里不用；`work_side` 决定重绘分辨率（768~1024 较稳），`feather` 决定贴回接缝。提示词写「去马赛克 + 要保留什么」，构图和配色由参考图锚住。

### 一键版（推荐）

也可以不走「裁切 + 外部重绘」，直接用 **`BSAI 马赛克修复` 的 `engine=flux3`**：节点内部对每个检测框做 `VAEEncode → reference_latents → KSampler → VAEDecode → 羽化回贴`，只多接三个输入 `model / clip / vae`。

示例：`examples/flux3_oneclick_workflow.json`（LoadImage + 三个 Loader + 一键修复 + 保存/预览）。`flux3_denoise` 调低可让结果更贴原图，`flux3_prompt` 写清「要重画成什么」。

一键版内部有两个必须知道的处理（不做就会出现「码区没修好、旁边反而糊成白块」）：

* **裁切带 30% 上下文边距**：模型必须看见码区周围的皮肤/衣服，否则只能在框内瞎猜；
* **工作分辨率是「长边 = work_side」，向上也放大**：小码区（160×120）以前会以原分辨率进模型，
  VAE 下采样后只剩 20×15 的 latent，出来必是大片纯色块；现在统一拉到 `work_side`（并对齐到 16），
  解出来的整块再按原坐标取框内部分贴回。
* 过小（短边 <24px）或极端长条（长宽比 >6）的框会被跳过，保留原图，避免模型产出色块。

---

## 检测是怎么工作的

像素化 = 把画面切成 `s×s` 格子、每格填同一个均值，于是该区域同时满足：

1. **强阶跃只出现在格线上**（格线周期性）——用梯度投影剖面的自相关找这个 `lag`，
   自然纹理的自相关只会单调衰减，不会在某个 lag 上冒尖；
2. **块内完全死平** —— 用「块均值重建残差≈0」验证，这条能排除「平涂画面上的一根长边」；
3. 置信度按**合格面积**打分，不是按单点最大值，避免一处误判拉高整图。

相位（格子从哪一列/行起算）先由投影能量定，再用合格面积实测校准；JPEG 的 8×8 网格会把峰值
拉到半周期或四分之一周期，这时会自动试几个备选相位。

两个针对真实素材的细节：

* **格子尺寸是扫出来的，不是固定档位**：投影自相关在 5~128 之间逐 lag 找局域尖峰，
  所以 38、42 这种「AI 出图被放大后剩下的麻雀格子」也能命中；再把整数周期细化为浮点
  （37.88 这种），避免画幅另一端累积 1~2 px 相位漂移。
* **倍频不会抢走真实周期**：2s / 3s 的自相关同样会尖，但块均值重建会在那里留下残差，
  所以用「原始合格面积」排序而不是封顶后的置信度。

最后做形态学清理、块对齐、外扩、相邻框合并，并对每个框做「是不是真码区」的硬校验：
最小边至少 2.5 个格、蒙版在框内的填充率 ≥0.18（白边环/纯色平涂的填充率只有 0.02~0.06，直接打回）、
块重建后的块颜色离散度 ≥0.02（纯白边看不出块就排除）。整幅马赛克是合法目标，但它必须填充率 ≥0.45 才通过。

### 双引擎：格线 + 量化小块

单个 ACF 引擎有两个天生弱点，实测都会误判：**码区被旋转**（格线不再是水平/垂直）、
**只有颜色被量化**（灰度差太小，ACF 看不到周期）。所以 `detect()` 是双引擎：

1. **引擎 B（格线 / ACF，优先）**：适合轴对齐、压缩噪声大的码区，精度最高（合成用例 IoU 0.65~1.00）。
2. **引擎 A（量化小块 + 点阵拟合，兜底）**：在严格平坦阈值下逐个找「死平的小方块」，
   用 3σ 邻域支撑度筛掉皮肤/纯色平涂的碎屑，再对块心做二维正方点阵拟合——
   一次同时得到**格距**和**旋转角**（实测 13px 码区拟合出 `s=12.3`、两条基向量互相垂直、
   inlier 0.89），因此旋转 15~30° 的码区也能给出贴合蒙版。

只有 B 找不到框（或框被上面的硬校验打回）时才跑 A，所以干净画面不会平白多花时间。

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
| 大码区 s=12 | 12 | 0.79 | 26.31 → 27.11 | 0 |
| 中码区 s=16（相位 5） | 16 | 0.65 | 23.72 → 24.53 | 0 |
| 小码区 s=8（相位 3） | 8 | 0.69 | 21.78 → 22.38 | 0 |
| 大码区 s=24 | 24 | 0.65 | 24.08 → 25.18 | 0 |
| JPEG85 压缩后 s=16 | 16 | 0.79 | 24.63 → 25.61 | 0 |
| 整帧 s=20 | 20 | 1.00 | 22.73 → 24.73 | 0 |
| 干净画面 | — | 0 框 | — | — |

（`lanczos` 引擎；接 4x-UltraSharp 时 IoU 不变，PSNR 见 `--model` 跑出来的表。用 GAN 类超分模型时
PSNR 不是合适指标——模型会「补」出纹理，和真值必然有出入，看画面更准。）

---

## 局限（重要）

* **马赛克是不可逆的信息删除**。本插件做的是「按上下文重建合理纹理」，不是「还原真相」。
  极端情况：720×960 的图配 38 px 格子 = 有效分辨率只剩 19×25，任何算法都只能给出轮廓，
  想要「长出」五官只能交给生成式重绘（用裁切/回贴节点接 Flux / SDXL inpaint）。
* 纯平涂、高对比的插画/卡通图：方块边界处丢了边缘信息，只能平滑过渡，看起来会略糊；
  这类内容用 `lanczos` + 低 `sharpen` 更稳。
* 检测依赖「格子规整」。**轻微旋转（≤35°）现在由点阵引擎覆盖**；透视变形、或者一片码区里
  混了不同格距的格子仍会失手——此时用 `manual_boxes` 或 `BSAI 马赛克框选蒙版`。
* 检测耗时：1280×720 约 1~3s/帧，走点阵兜底时会到 4~7s；视频长片段建议
  `detect_scope=first_frame`，画面稳定时也可用 `batch_union`。已知码块大小时填 `block_size` 最快。
* 修复耗时：每个码区一次模型前向，512 输入 4x 放大的量级。

---

## 许可

本包代码为独立实现，未包含 jasna / Lada 的代码或权重，采用 MIT 许可。
`jasna` 本身是 AGPL-3.0，如果你要把它和本包一起分发，请注意各自的许可边界。

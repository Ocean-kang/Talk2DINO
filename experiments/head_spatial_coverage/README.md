# AHSC: Attention Head Spatial Coverage

只新增 `experiments/head_spatial_coverage/`，不修改原仓库任何代码，不训练，不读取 caption、CLIP、projector 或 segmentation GT。所有运行输出固定在 `outputs/head_spatial_coverage/<tag>/`。脚本禁止跨配置混用同一 tag；相同配置重跑复用每图缓存（汇总重新计算）。不要并行运行同一个 tag。

## 复用与实验口径

已对照 Ocean-kang/Talk2DINO 的 `main` 分支：直接 import `experiments.Caption_Head_Visualization.vision.DinoHeadExtractor`（它复用 `src/hooks.py` 与 `Caption_Head_Visualization/core.py::head_pool`），以及 `Caption_Head_Visualization.visualize.overlay_attention/shared_limits`。不新建 DINO 推理实现。使用最后一层 CLS→patch logits 排除 1 CLS + 4 register tokens 后，对 patch 维 softmax 得到 `[12,32,32]`（448×448 输入）。这是原 Talk2DINO head pooling 使用的权重，不是完整 token softmax 的绝对注意力，也不是 `[12,768]` feature 本身的像素级归因。

`--view crop` 默认严格复用 Resize(shorter side=448)+CenterCrop(448)。统计仅限模型看到的 crop；原图叠加中 crop 外不参与统计，不是盲区。`metrics/image_geometry.csv` 保存 crop 坐标及 observed_fraction（在 resize 后的完整视野中的观察比例）。`--view full` 仅替换已有 extractor 的 resize 为 448×448，保留其他实现不变；统计覆盖整张原图，可能引入宽高比形变，不等同原 Talk2DINO 训练预处理。建议同样 500 张对比两种视野。不对 PNG 做数值统计，所有统计基于 native patch grid，mask 最近邻映射到原图仅作显示，连续 heatmap 使用已有双线性可视化与 12 heads 共享色阶。

## 执行（Talk2DINO 根目录）

```bash
conda activate talk2dino
# 修改为你的真实 COCO2014 根目录，或直接 val2014 目录。
COCO_ROOT=/path/to/mscoco2014
# 检查导入和图片路径（不加载模型）
bash experiments/head_spatial_coverage/run.sh "$COCO_ROOT" --limit 1 --check
# 纯 CPU 数值单测
python -B -m unittest experiments.head_spatial_coverage.test_metrics -v
# 快速单图 GPU 闭环
CUDA_VISIBLE_DEVICES=0 bash experiments/head_spatial_coverage/run.sh "$COCO_ROOT" --limit 1 --visualize 1 --repeats 5 --tag smoke
# 50 张快速可视化
CUDA_VISIBLE_DEVICES=0 bash experiments/head_spatial_coverage/run.sh "$COCO_ROOT" --limit 50 --visualize 50 --tag vis50
# 500 张主实验（默认 seed=123，6 个 Top 比例，另含 60% mass）
CUDA_VISIBLE_DEVICES=0 bash experiments/head_spatial_coverage/run.sh "$COCO_ROOT" --limit 500 --visualize 50 --tag crop500 --growth
# 原图完整视野对照，同一批图片
CUDA_VISIBLE_DEVICES=0 bash experiments/head_spatial_coverage/run.sh "$COCO_ROOT" --limit 500 --visualize 50 --tag full500 --view full --growth
# 服务器离线已有 DINOv2 源码/权重缓存时（路径示例，换成真实目录）
CUDA_VISIBLE_DEVICES=0 bash experiments/head_spatial_coverage/run.sh "$COCO_ROOT" --limit 1 --tag offline_smoke --hub-source local --dinov2-repo /home/master/.cache/torch/hub/facebookresearch_dinov2_main
```

`--split val2014` 默认，只匹配 `COCO_val2014_*.jpg`，支持根目录、`coco2014/val2014` 或直接 `val2014` 目录。按排序后的文件列表使用 seed 产生固定随机排列，1/50/500 张为嵌套样本（同一目录内容不变）。`--limit 0` 全集。`--visualize 0` 禁止 PNG 逐图可视化，汇总图仍生成。`--mass` 后不跟数字可以关闭 mass 分析。`--top` 必须含 0.2（主图）。`--growth` 仅对 Top20 精确枚举 4095 个 head subsets。`--repeats` 默认 20，随机对照可加大，例如 100。相同参数（除 device）才允许复用 tag；数据文件大小、mtime、Git HEAD 变化会要求新 tag；hub 源码与权重 hash 未核验，切换模型版本务必换 tag。先完成 smoke 再扩大。DINO hub 需已有本地权重或联网下载；没有下载任何 dataset 的逻辑。

## 指标

- Top-K%：每 head 固定 `round_half_up(K*N)` patch（Top20=205/1024），同分按 raster order 确定，极端 ties 会影响结果。Mass60：每 head 选择累积概率达到 0.6 的最小前缀，面积不一定相同。
- `union`=P(K>=1), `blind`=P(K=0), `exclusive`=P(K=1), `overlap`=P(K>=2), `overlap_given_covered`=P(K>=2|K>=1), `consensus6`=P(K>=6), `consensus12`=P(K=12)。这里 K 是激活同一 patch 的 head 数，而非 Top 比例。`mean_iou`=66 个无序 head pair IoU 平均值。`unique`=该 head 独占的全视野面积；`unique_within_head`=独占面积/该 head 激活面积。
- Random：各 head 独立打乱 patch，严格保留面积；Shift：各 head 独立环形平移，保留 mask 形状但可能跨边界；Identical：复制 H1 mask 12 次作为完全冗余极端，mass 模式下不保留其余 head 原面积，不用于等面积比较。各图先对 baseline repeats 平均，再等权聚合图像，SD 为跨图像样本标准差，不是置信区间。
- 理论独立基线：按每 head 实际激活面积比例计算 Poisson-binomial 分布（Top 相同面积时为 Binomial）。Top20 理论 union 约 93.15%，不要把高 union 本身视为语义互补证据。
- `--growth` 对每张图枚举所有组合，每个 head 数报告 min/mean/max union，再跨图平均；max 是 per-image oracle，并不是全局固定最佳 head 子集。

## 输出

```text
outputs/head_spatial_coverage/crop500/
  run_config.json, manifest.json, COMPLETED
  attention_maps/<COCO_image_stem>.npz
  visualizations/<COCO_image_stem>/
    all_12_heads.png, activation_count_map.png, dino_input.png, primary_masks.npz
  metrics/
    per_image_metrics.csv, activation_distribution.csv
    pairwise_head_iou.csv, head_unique_contribution.csv
    independent_theory.csv, image_geometry.csv, coverage_growth.csv (optional)
  summary/
    summary.json, threshold_sensitivity.csv, threshold_sensitivity.png
    head_iou_matrix_top20.csv, head_iou_heatmap.png, pairwise_head_iou_mean.csv
    activation_distribution_mean.csv, activation_histogram.png
    head_unique_contribution_mean.csv, unique_contribution.png
    coverage_growth_mean.csv, coverage_growth.png (optional)
```

CSV 中概率/面积均以 0–1 比例保存（mean_count 为 head 数），绘图转为百分比。成功完成才写 `COMPLETED`，任一图片出错直接停止，不悄悄跳过。可重跑相同配置继续使用已提取的 maps；如果某个缓存损坏，删除对应 NPZ 后重试。此包实现原方案 A–E 及可选 F；不包含实例 GT 语义覆盖、layer-wise、DINOv3 或下游 OVSS，不将空间重叠等同语义冗余。

## 验证状态

数值单元测试、Bash 语法和 CLI 检查通过。实际 COCO 图像、真实 DINOv2 GPU forward 未在交付环境运行，首次必须跑 smoke。依赖与已有 Caption_Head_Visualization 一致，需有 numpy、matplotlib、Pillow、torch、torchvision 和该历史模块。

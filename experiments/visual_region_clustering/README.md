# VRC-Talk2DINO / Visual-only Region Clustering

只替换训练时视觉候选 Region 的生成方式，完全不使用 caption 进行 Region 生成。V5 是原版 baseline；V1–V4 每张图像独立产生 12 个 768 维 Region，pooling 使用原始 DINOv2 `x_norm_patchtokens`。训练时才使用 Caption-to-Region max_score 对齐。不修改原仓库任何文件，不需要安装新库（沿用原 Talk2DINO 环境）。

## 1. 实验定义

| ID | Method | Region generation |
|---|---|---|
| V1 | Spatial Grid | 3×4 网格划分，硬分配 |
| V2 | Semantic Spherical K-means | L2-normalized patch features, K=12, 20 iterations |
| V3 | Spatial-Semantic Spherical K-means | 在 V2 的目标中加空间距离；semantic center L2-normalized, spatial center mean；最小化 `2-2*cos(z,c)+lambda^2*||u-v||^2`；默认 lambda=0.3，lambda=0 严格退化到 V2（同初始化） |
| V4 | Patch Affinity Graph | 4-neighbor adjacency + Ward agglomeration on normalized features；按最小合并代价合并至 K=12，保证四邻域连通；不是 TokenCut/MaskCut 的复现 |
| V5 | Original Talk2DINO | 原始 `--extract_disentangled_self_attn` 的原生 12 个 Head 向量，原封不动 |

V1–V4 的聚类只用 DINOv2 特征与可选坐标；标签/坐标不进入最终 768 维 Region 向量。每个 Region 对原始 patch 特征取均值。原始 V5 的 native attention pooling 包含额外的常数缩放，训练中 `cosine=True` 归一化后不影响方向，因此不人为修改 V5。所有方法使用同一个固定 train/val split、Caption 特征、配置、训练预算与推理实现。验证使用原 train.py 的 `avg_self_attn_out`，所有五组共享 val，不用各自 region 聚类生成验证特征。默认原配置保存最后一轮，不按分割指标选 checkpoint。

## 2. 安装 / 运行位置

解压到 `Talk2DINO/` 根目录，ZIP 自带 `experiments/visual_region_clustering/`。原 fork `Ocean-kang/Talk2DINO` 已有以下依赖文件（本实验复用而非复制）：

- `dino_extraction_v2.py`, `text_features_extraction.py`
- `experiments/5k_rich_diversity/prepare.py` (`resolve_image`, `torch_load`)
- `experiments/full_mscoco14_ecsd/train_seeded.py`
- `train.py`, `src/dataset.py`, `src/model.py`, `src/train_util.py`
- `configs/vitb_mlp_infonce.yaml`, `src/open_vocabulary_segmentation/`

确保原来的四个 OVSS 数据集已配置完毕，原环境可运行 DINO、CLIP 与 native evaluator。实验不下载数据。默认需要 GPU；`REGION_DEVICE=cpu` 仅切换聚类设备，不会让原始 DINO/训练改为 CPU。使用可信的本地 `.pth` 文件。不要并发运行共享同一 OUT_ROOT 的多个写入任务；并行实验使用不同 OUT_ROOT 或顺序执行。

```bash
cd /path/to/Talk2DINO
conda activate /home/master/software/oymk/talk2dino
EXP=experiments/visual_region_clustering/scripts
export CUDA_VISIBLE_DEVICES=0
export DATA_DIR=data/coco2014_subset_50k
export CAPTIONS=$DATA_DIR/5k_rich_diversity.json
export OUT_ROOT=outputs/visual_region_clustering
export CAPTION_TAG=raw CAPTION_FIELD=raw_captions
python experiments/visual_region_clustering/test_regions.py
bash "$EXP/run_preprocess.sh"
SEEDS="123" bash "$EXP/04_train.sh"
PAMR=0 SEEDS="123" bash "$EXP/05_seg_eval.sh"
bash "$EXP/06_region_analysis.sh"
bash "$EXP/07_summary.sh"
```

`run_preprocess.sh` = `01_prepare.sh` + `02_extract_regions.sh` + `03_build_features.sh`，可以分开执行。默认 5,000 图、4,500 train、500 val（split seed=123），每图严格 5 captions。默认 DINO ViT-B/14 reg 448，CLIP ViT-B/16，K=12，100 epochs / batch 128 / Adam / InfoNCE 由原 YAML 决定，PAMR 关闭。`SEEDS="123 456 789" SKIP_EXISTING=1` 扩展训练与评估。只跑部分训练/评估例如 `VERSIONS="V2 V5"`；预处理总是生成所有五组。`BENCHMARKS="voc20 context59"` 缩小评估。

## 3. 新 Caption 版本与目录隔离

输入为 JSON list: `[{"image_id":9,"raw_captions":["...",...],"rich_diversity_captions":["...",...]}]`。仅检查所选字段，严格要求每图五条非空字符串，不自动补齐/删除/重写。支持独立新 JSON 文件、任意字段，只要 ID 集合和图像来源相同；不会修改输入 JSON。若要实验新 Caption 版本：

```bash
export CAPTION_TAG=rich_diversity CAPTION_FIELD=rich_diversity_captions
# 如有新 JSON, export CAPTIONS=/path/to/new.json
bash "$EXP/01_prepare.sh"
bash "$EXP/03_build_features.sh"  # 复用现成 region cache，不需重复 DINO
SEEDS="123" bash "$EXP/04_train.sh"
PAMR=0 SEEDS="123" bash "$EXP/05_seg_eval.sh"
bash "$EXP/07_summary.sh"
```

同一个 CAPTION_TAG 不允许改变 caption 文本、字段或 ID；需要新 tag。若图像集合、split、聚类超参数或训练 YAML 改变，使用新的 OUT_ROOT。若之前是另一个数据集，重新 `01` 和 `02`。所有 captions 生成/编码产物与 weights 都在 OUT_ROOT 内，不写入原 caption 目录、根 `weights/` 或根 `segmentation_results/`。

```
outputs/visual_region_clustering/
  work/manifest.json, region_config.json, images/train2014/ (symlinks)
  work/shards/*_base.pth, *_regions.pth
  captions/raw/{captions.json,metadata.json,annotations.pth,clip.pth}
  features/raw/{train_V1.pth,...,train_V5.pth,val_shared.pth,audit_report.json}
  configs/vitb_mlp_infonce.yaml
  weights/vitb_mlp_infonce_vrc_raw_v1_s123.pth (+ provenance JSON)
  logs/{dino,clip,train,seg}/...
  eval_runtime/pamr0/segmentation_results/  # native evaluator output, isolated cwd
  segmentation/pamr0/raw/V1/seed123/voc20/...
  results/pamr0/vitb_mlp_infonce_vrc_raw_v1_s123.json
  results/pamr1/...  # optional
  region_analysis/{per_image.csv,*.png}
  summary/{per_seed.csv,mean_std.csv}
```

`eval_runtime` 内含 `src`, `data`, `weights`, `configs` 等软链接，以兼容原 evaluator 的硬编码相对路径；只有数据及代码读取原 repo，模型和结果写入新目录。删除输出目录时不要使用会跟随软链接的工具。评估原始 No PAMR 不等于纯 dense similarity（仍可能有 background cleaning）。PAMR=1 选择原仓库的 `_pamr.yml`，同时显式设置 `evaluate.pamr=true`。PAMR 0/1 结果隔离。

## 4. 参数

| 环境变量 | 默认 | 说明 |
|---|---|---|
| OUT_ROOT | outputs/visual_region_clustering | 独立输出目录 |
| DATA_DIR / CAPTIONS | data/coco2014_subset_50k / 5k_rich_diversity.json | 图像及输入 |
| CAPTION_TAG / CAPTION_FIELD | raw / raw_captions | caption版本 |
| EXPECTED_IMAGES / VAL_IMAGES | 5000 / 500 | 固定 train/val 大小 |
| SPLIT_SEED / ANALYSIS_IMAGES | 123 / 50 | 固定验证与可视化抽样 |
| SHARD_SIZE | 500 | 原 DINO 每 shard 启动一次，不重复处理相同图像 |
| DINO_BATCH_SIZE / CLIP_BATCH_SIZE | 8 / 256 | 提取批量 |
| REGION_DEVICE / CPU_THREADS | cuda / 2 | V2/V3 聚类设备，V4 总在 CPU |
| REGION_SEED / KMEANS_ITERS | 123 / 20 | 每图固定聚类 seed，独立于训练 seed |
| SPATIAL_WEIGHT | 0.3 | V3 坐标项 lambda；改动使用新 OUT_ROOT |
| KEEP_DENSE | 0 | 每 shard 聚类成功后删除 dense；1 保留约 16 GB FP32 dense 全量（另加其他特征）；必须首次提取时指定，已完成 shard 不会重新提取 |
| CONFIG | configs/vitb_mlp_infonce.yaml | 原训练配置，复制到新目录供 native eval 读取 |
| SEEDS / VERSIONS | 123 / V1 V2 V3 V4 V5 | 可用空格分隔多值 |
| PAMR / BENCHMARKS | 0 / voc20 context59 coco_stuff ade20k | 分割 eval |
| SKIP_EXISTING | 0 | 训练/评估跳过已完成结果；训练校验 provenance；预处理自动复用已审计缓存 |
| MASTER_PORT / NPROC_PER_NODE | 29617 / 1 | torch.distributed.run |
| PYTHON | python | conda Python |

首次建议小闭环：准备一个包含 30–100 张真实 subset 图片的独立 JSON，设 `EXPECTED_IMAGES`、`VAL_IMAGES`、`ANALYSIS_IMAGES` 对应大小、`OUT_ROOT=outputs/vrc_smoke`。可用原配置的副本仅将 `num_epochs` 调为1并使用 `CONFIG=/path/to/smoke.yaml`，不能用其分数作为正式结果。原脚本需要完整 OVSS benchmark 数据方可真实 eval。

## 5. 机制分析与汇总

50 张固定验证图像输出 V1–V4 partition overlay 与 V5 dominant-head overlay；V5 仅展示 argmax，原生 Head 可重叠，不能据此声称 V5 是硬分区。`per_image.csv` 给出区域特征平均两两 cosine、面积统计及有效支持面积（硬分区均匀权重；head 使用逆二阶集中度）。这些是诊断指标，不是 GT mask IoU 或语义纯度；后续需要独立带 GT 的候选区域评估才能证明区域更准确。`mean_std.csv` 输出每组均值、样本标准差（单 seed 留空）、相同 seed 的配对 ΔmIoU vs V5；保留原 evaluator 数值尺度，不重新乘 100。V1–V4 的 K 固定为 12，没有引入新的训练参数，也无需推理时聚类。

## 6. 检查与限制

CPU synthetic tests: shape/原始 patch pooling、空 cluster 处理、固定种子、V3 lambda=0 等价 V2、V4 四邻域连通、完整 32×32 patch grid。Python/Bash 静态检查。实际 DINO/CLIP 提取、GPU 训练、真实分割评估必须在用户环境执行，未在本包生成环境验证。GPU reduction 可能有微小非 bitwise reproducibility。V4 CPU 合并可能较慢；分片可断点续跑。源数据不复制，仅 symlink。已读取 fork 的当前接口；本地 fork 若与线上不同，先核对上述依赖脚本。默认输入文件未在本次提供，采用已知历史路径，可通过 CAPTIONS 覆盖。

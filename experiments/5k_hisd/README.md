# HISD-Talk2DINO / Subset5K

视觉侧 CISD 的最小实现。每张图像在原始 DINOv2 ViT-B/14-reg 的 12 个 `disentangled_self_attn`（12×768）中选 5 个，不修改任何 raw caption 或 CLIP 特征。对每个 5-head 子集计算 10 对 L2-normalized head feature 的平均余弦距离，穷举 792 种组合。不添加网络、损失或一对一约束；训练仍由原 Talk2DINO `train.py` 完成，OVSS 仍由原 evaluator 完成。

## 1. 安装与检查

将 ZIP 从 Talk2DINO 根目录解压（ZIP 内含 `experiments/5k_hisd/`）。不要在 `experiments/` 下再次解压。要求已有原仓库、原 Talk2DINO conda 环境及 OVSS 数据。Linux Bash、flock、Python、PyTorch；GPU 训练/评估需原环境依赖，包括 CLIP 和 mmseg/mmcv。没有新增 Python 依赖。

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip /path/to/5k_hisd_talk2dino.zip -d .
# 激活你已经能运行 Talk2DINO 的环境（例如）
conda activate talk2dino
bash experiments/5k_hisd/run.sh check
python -B experiments/5k_hisd/test_prepare.py
```

`check` 检查上游文件及 torch/CUDA，不代表完整 GPU 依赖已验证。测试仅合成 CPU 特征。

## 2. 实验组

| Arm | 候选 head 数 | 选择规则 |
|---|---:|---|
| all12 | 12 | 原始全部 heads，公平重新训练的 raw baseline |
| random5 | 5 | 固定 selection seed，按 image_id 确定随机 5 个；不随 epoch/训练 seed 改变 |
| fixed5 | 5 | 在 train split 上最大化全数据集平均 HISD 的一个固定 5-head 子集；val 仅应用该子集 |
| min_hisd5 | 5 | 每图精确最小 HISD |
| max_hisd5 | 5 | 每图精确最大 HISD（主方法） |

所有 arm 使用完全相同的训练图像、原始 caption 顺序、CLIP ann_feats 和共享验证数据。保留原训练默认：100 epochs、batch 128、lr 1e-4、Adam、linear scheduler、warmup 0、weight_decay 0.05、InfoNCE、最终 epoch 权重（以仓库现有 config 为准）。原始 train.py 对 `disentangled_self_attn` 的验证使用 `avg_self_attn_out`，所以五组均使用同一未经筛选的验证均值特征。分析则读取验证图像的完整 12 heads。OVSS 使用原始推理，无 HISD 新模块。

## 3. 准备特征（二选一）

### A. 推荐：复用已有 raw 训练/验证 .pth（不再执行 DINO/CLIP 编码）

```bash
RAW_WORK=outputs/5k_rich_diversity/work \
RAW_REFERENCE=data/coco2014_subset_50k/5k_rich_diversity.json \
bash experiments/5k_hisd/run.sh prepare
```

也可以使用 `RAW_WORK=outputs/subset5k_caption_diversity/work`，但请将 `RAW_REFERENCE` 改为对应 5k 数据 JSON（如 `5k_diversity.json`）。`RAW_WORK` 必须包含 `raw_train.pth`、`raw_val.pth`，前者 4500 images / 22500 annotations，后者 500 images / 2500 annotations；需要 `images[*].disentangled_self_attn` 为 [12,768]，`avg_self_attn_out` 为 [768]，`annotations[*].ann_feats` 为 [512]。ID、每图 5 captions、数据尺寸、有限值均检查。`RAW_REFERENCE` 可省略，但省略时只能信任 raw 文件命名，无法独立确认文本来源；推荐明确提供对应 JSON 以逐图比对 caption 字符串。只在可信来源的 .pth 上运行（PyTorch pickle）。

如果不指定 `RAW_WORK`、`CAPTIONS`、`DINO_FEATURES`，脚本按顺序尝试 `outputs/5k_rich_diversity/work`、`outputs/subset5k_caption_diversity/work` 中的 raw 缓存；都不存在则按下面的 B 流程运行。默认是 4500/500 划分（现有缓存可能不同，此时需要显式设置 `EXPECTED_IMAGES` / `VAL_IMAGES` 并核对旧实验协议）。

### B. 无 raw 缓存：复用原始提取器和历史 prepare.py，仅执行 raw 分支

```bash
CUDA_VISIBLE_DEVICES=0 \
DATA_DIR=data/coco2014_subset_50k \
CAPTIONS=data/coco2014_subset_50k/5k_rich_diversity.json \
bash experiments/5k_hisd/run.sh prepare
```

如果只有已提取的 DINO 文件，可以加 `DINO_FEATURES=outputs/5k_rich_diversity/work/dino.pth` 复用，重新提取 raw CLIP 特征。源 JSON 支持 `raw_captions`（及 `raw`、`captions_raw` 别名），采用原历史脚本的排序、split seed 123、500 val 图像。默认 448px DINO/CLIP ViT-B/16，`DINO_BATCH_SIZE=8`、`CLIP_BATCH_SIZE=256`。`SELECT_DEVICE=cpu` 是 HISD 默认执行设备；也可 `SELECT_DEVICE=cuda:0`。`SELECT_BATCH=128` 可调。`SELECTION_SEED` 独立于训练 `SEEDS`，默认 123。

已准备成功会跳过重复 prepare。输入/划分/选择 seed 或训练 config 变化请使用新 `RUN_NAME`，以免混用不同实验；每次用相同 RUN_NAME 执行后续步骤。缓存来源记录在 `features/selection.json`（SHA256）。

## 4. 训练、评估、分析

先跑 seed 123，检验主方法和对照：

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS=123 ARMS="all12 max_hisd5" \
bash experiments/5k_hisd/run.sh train

CUDA_VISIBLE_DEVICES=0 SEEDS=123 ARMS="all12 max_hisd5" PAMR=0 \
BENCHMARKS="voc20 context59" bash experiments/5k_hisd/run.sh eval

CUDA_VISIBLE_DEVICES=0 SEEDS=123 ARMS="all12 max_hisd5" \
bash experiments/5k_hisd/run.sh analysis
```

正式实验（默认 5 arms × 3 seeds；训练完成的权重自动跳过）：

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" bash experiments/5k_hisd/run.sh train
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" PAMR=0 bash experiments/5k_hisd/run.sh eval
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" bash experiments/5k_hisd/run.sh analysis
```

默认四个 benchmark：`voc20 context59 coco_stuff ade20k`；`pc59` 是 `context59` 别名。可选 PAMR 评估（不会覆盖 No PAMR）：

```bash
CUDA_VISIBLE_DEVICES=0 SEEDS="123 456 789" PAMR=1 bash experiments/5k_hisd/run.sh eval
```

从准备到评估一键（会执行当前选择的所有 arms/seeds）：

```bash
CUDA_VISIBLE_DEVICES=0 RAW_WORK=outputs/5k_rich_diversity/work \
SEEDS=123 PAMR=0 bash experiments/5k_hisd/run.sh all
```

如需重新汇总，请使用目标完整 SEEDS、ARMS、BENCHMARKS；summary 是本次指定组合的快照（缺失指标为空），不会自动合并之前不同参数的汇总。`SKIP_EXISTING=0 OVERWRITE=1` 允许重训指定权重并清理其分割/分析缓存；仅重跑 eval 使用 `SKIP_EXISTING=0`。避免并行运行同一个 RUN_NAME（脚本加锁），不同 RUN_NAME 并行请设置不同 `MASTER_PORT`，并避免 GPU 资源冲突。

## 5. 结果目录

```text
outputs/5k_hisd/
  features/
    all12_train.pth
    random5_train.pth
    fixed5_train.pth
    min_hisd5_train.pth
    max_hisd5_train.pth
    shared_val.pth
    selection.json
    selection_summary.csv
  raw_work/                       # 仅重建 raw 特征时生成
  config_snapshot/vitb_mlp_infonce.yaml
  weights/vitb_mlp_infonce_hisd_<arm>_s<seed>.pth
  logs/
  segmentation/pamr0/seed_123/<arm>/<benchmark>/metrics.json
  segmentation/pamr1/...          # 可选
  summary/pamr0/per_seed_results.csv
  summary/pamr0/segmentation_mean_std.csv
  summary/pamr0/segmentation_summary.json
  head_analysis/
    manifest.json
    summary.csv
    seed_123/<arm>/per_image.csv
    seed_123/<arm>/per_caption.csv
    seed_123/<arm>/head_usage.csv
  runtime/                        # 仅为原始固定相对路径创建隔离 cwd
```

上游训练硬编码 `weights/`，上游 eval 硬编码 `segmentation_results/`。本实现给它们一个 `outputs/<RUN_NAME>/runtime/` 工作目录，并把 `runtime/weights` 链接到同一实验 `outputs/<RUN_NAME>/weights`；源代码和数据目录只做输入链接。不会向仓库根部原 `weights/`、`segmentation_results/` 或 `experiments/` 写入本次训练结果。`runtime/segmentation_results` 是临时原始 JSON，正式指标逐 benchmark 复制到 `segmentation/pamr*/...`。打包结果时可排除 runtime、raw_work、features、weights 等大文件/链接，保留日志、summary、selection.json、selection_summary.csv、segmentation metrics、head_analysis 即可；请勿使用跟随符号链接的打包选项。

## 6. 机制分析说明

在固定 seed=123 的 50 张 held-out 图像上运行（`HEAD_IMAGES=0` 为全部 500，`HEAD_SAMPLE_SEED` 可改；更改采样时需清除旧分析或新 RUN_NAME）。两个候选池：`all12` 是所有权重共享的公平比较；`training_policy` 是各权重训练策略在验证图像上重现的候选集合。统计 Candidate HISD、Activated HISD（五个实际匹配向量，允许重复）、Unique Heads、Coverage（/12、/K）、Entropy、Top1 cosine、Margin、Full-best retention（同一个 projector 在完整 12 头下的最佳匹配保留率）、可选 spatial union（只有缓存 self_attn_maps 才计算）。原始 head ID 始终 0-based，局部候选 index 会映射回原 ID。分析是训练后重新匹配，不是训练过程中每一步真实激活轨迹。候选 HISD 的 K=5 和 K=12 不等同于同尺寸对照，优先比较四个 5-head arms。高 HISD 不保证语义质量，必须结合 mIoU 和实际激活指标。

## 7. 实现范围与验证

- 只新增 5k_hisd 实验目录；复用原 train.py、src/model.py、src/dataset.py、原 OVSS main.py/config、原历史 seed adapter、raw prepare（只启用 raw 分支）、collector 和 head matching helpers。
- 不新增模型训练逻辑。不修改 GitHub 仓库，ZIP 为本地 sidecar。仅实现第一阶段五组核心实验（K=5）；K 敏感性和规模扩展留作后续独立实验。
- 本包完成 Python 语法、Bash 语法和 CPU 合成数据检查（含精确极值、固定子集、随机可复现、raw 字符串及 CLIP tensor 完全保留、源文件不变、验证特征不变）。未在真实 MSCOCO14 或 GPU 环境中运行训练、分割或完整 Head Analysis，依赖你服务器原环境和数据配置。

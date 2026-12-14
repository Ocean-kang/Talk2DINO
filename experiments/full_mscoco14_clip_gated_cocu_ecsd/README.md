# Full MSCOCO14 CLIP-Gated CoCu-ECSD

完整 MSCOCO2014 版本的 CLIP-Gated CoCu-ECSD 实验包。实验代码独立放在 `experiments/`，所有持续性产物统一写入 `outputs/`。

## 1. 实验目标与 Pipeline

验证 Subset5K 上观察到的 CLIP Reliability Gate + Sparse Concept Injection 能否迁移到完整 MSCOCO14，并改善 Talk2DINO 的 OVSS。

```text
Official COCO2014 Train Captions (5 raw captions/image)
                  |
                  v
       Train-only exact CoCu Gallery
                  |
                  v
     Fresh CoCu image-level retrieval
                  |
                  v
      CLIP Image-Concept Cosine Gate
       thresholds: .18/.20/.22/.24/.26
                  |
                  v
     Existing ECSD B4 candidate selector
                  |
                  v
   Baseline-protected sparse injection
                  |
                  v
 raw / ECSD / CoCu-No-Gate / Gate-threshold PTH
                  |
                  v
       Original Talk2DINO training
                  |
                  v
       OVSS: VOC20 / Context59 /
          COCO-Stuff / ADE20K
                  |
                  v
  50-image cross Weight x Caption Head analysis
```

### 数据划分

- Train2014：默认 **82,783** 张图像，用于 CoCu 概念检索、Gate、ECSD 和 Talk2DINO 训练。
- Val2014：默认 **40,504** 张图像，所有训练组共享同一份 Raw-only 验证集。
- 每张图像严格保留五条 Raw Captions。
- Raw Caption 默认由仓库已有 `experiments/full_mscoco14_ecsd/build_raw_captions.py` 从官方 COCO annotation 生成：按 annotation ID 排序，每张图保留前五条。
- CoCu gallery 只从 Train2014 Raw Captions 中 exact-match 得到。Val2014 captions 不参与 gallery 构建。

这比从 Train2014 随机扣除 500 张作为验证集更适合完整规模实验：训练数据不被人为缩减，验证集也与现有 full-MSCOCO14 实验协议一致。

## 2. Ponytail 与目录约束

不修改原始 `train.py`、`src/model.py`、`src/dataset.py`、CoCu、ECSD 或 OVSS 代码。新增的适配、调度、Head 分析代码全部放在本实验目录。

```text
Talk2DINO/
├── experiments/
│   ├── 5k_clip_gated_cocu_ecsd/             # 已有 5K Gate 模块，复用
│   ├── cocu_imagelevel_compare/              # 已有 CoCu 提取器，复用
│   ├── 5k_ecsd_v3/                           # 已有 ECSD B4，复用
│   ├── full_mscoco14_ecsd/                   # Raw 构建、Seeded Train，复用
│   ├── Caption_Head_Visualization/           # Head 匹配 core，复用
│   └── full_mscoco14_clip_gated_cocu_ecsd/   # 本次新增代码
│       ├── configs/default.json
│       ├── scripts/
│       ├── src/
│       └── README.md
└── outputs/
    └── full_mscoco14_clip_gated_cocu_ecsd/
        └── <RUN_TAG>/                        # 所有实验产物
```

默认输出路径：

```text
outputs/full_mscoco14_clip_gated_cocu_ecsd/full14_v1/
├── raw/                    # 从官方 annotation 规范化的 raw_train/raw_val
├── inputs/                 # raw 快照、官方 split、train gallery、base PTH
├── cocu/                   # 本次重新提取的 CoCu concepts 和 CLIP feature cache
├── clip_gate/              # image-concept similarity、threshold summary、人工审查 CSV
├── captions/               # ECSD 候选池、选择结果、trace、caption metrics
├── clip_text_embedding_cache/
├── features/               # DINO train/val/merged features
├── datasets/               # raw/ecsd/no-gate/threshold PTH 与 raw_val.pth
├── weights/                # 本实验训练权重
├── segmentation/           # PAMR0/PAMR1 分割结果
├── head_analysis/          # 50-image cross-head 分析和热力图
├── logs/
├── config_snapshot/
└── summary/
```

**不会把 CoCu concepts、feature cache、PTH、checkpoint、log 或 eval 结果写入 `experiments/`。** 原评估器需要仓库根目录的 `weights/` 和 `segmentation_results/`，运行时会临时创建权重 symlink，评估后把结果复制到本实验 `outputs/` 并清理临时文件。

## 3. 复用模块

| 本实验环节 | 复用的仓库代码 |
|---|---|
| Raw captions 规范化 | `experiments/full_mscoco14_ecsd/build_raw_captions.py` |
| CoCu concepts | `experiments/cocu_imagelevel_compare/build_curated_concepts.py` |
| CLIP reliability gate | `experiments/5k_clip_gated_cocu_ecsd/src/clip_gate.py` |
| ECSD candidate pool + B4 + positive-utility rollback | `experiments/5k_clip_gated_cocu_ecsd/src/select_captions.py` |
| Talk2DINO PTH assembly/audit | `experiments/5k_clip_gated_cocu_ecsd/src/assemble_datasets.py` |
| Seeded training | `experiments/full_mscoco14_ecsd/train_seeded.py` |
| OVSS evaluation | 原始 `src/open_vocabulary_segmentation/main.py` 和配置 |
| Caption-to-head cosine matching | `experiments/Caption_Head_Visualization/core.py` |

本包只新增官方 Train/Val split 适配、DINO feature merge、训练/评估调度、注入上限消融和 cross-head 汇总。

## 4. 安装与环境检查

在服务器 Talk2DINO 仓库根目录解压：

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip -n /path/to/full_mscoco14_clip_gated_cocu_ecsd.zip -d .
conda activate talk2dino
```

默认 COCO 路径沿用 `full_mscoco14_ecsd`：

```text
coco/
├── annotations/captions_train2014.json
├── annotations/captions_val2014.json
├── train2014/
└── val2014/
```

默认还会尝试复用：

```text
outputs/coco2014_b14/train.pth
outputs/coco2014_b14/val.pth
```

它们必须分别包含与官方 Train2014 / Val2014 完全一致的 image IDs，并且 train 有 `disentangled_self_attn`、val 有 `avg_self_attn_out`。若你实际路径不同，可通过 `DINO_TRAIN_SOURCE`、`DINO_VAL_SOURCE` 覆盖；若没有兼容特征，设置 `REUSE_DINO=0`，本实验会重新提取并把结果写入本实验 outputs。

先运行静态检查：

```bash
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/validate_package.sh
```

运行环境检查：

```bash
python - <<'PY'
import torch, clip
print('torch:', torch.__version__)
print('cuda:', torch.cuda.is_available())
print('clip:', clip.__file__)
PY

ls -lh ~/.cache/clip/ViT-B-16.pt
```

CoCu 原始提取器通过 OpenAI CLIP 默认路径加载权重，因此必须存在 `~/.cache/clip/ViT-B-16.pt`。`CLIP_CACHE` 环境变量用于 ECSD 文本 embedding cache；如果 CLIP 权重在其他位置，请将其放到默认目录或建立对应软链接。

## 5. 推荐执行顺序

### Step 0. Smoke Test（建议先做）

抽取 100 张 Train2014 + 20 张 Val2014，只验证 CoCu、CLIP Gate、ECSD、DINO/CLIP 特征组装和 PTH audit，不训练模型。

```bash
CUDA_VISIBLE_DEVICES=0 \
COCO_ROOT=coco \
DEVICE=cuda \
REUSE_DINO=0 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_smoke_test.sh
```

Smoke Test 会创建独立的 `outputs/full_mscoco14_clip_gated_cocu_ecsd/smoke_时间戳/`。注意：Raw Caption JSON 仍会从官方 annotation 规范化一次，但后续 CoCu 和特征阶段只使用抽样的 100/20 张图像。

### Step 1. 完整预处理

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
COCO_ROOT=coco \
DEVICE=cuda \
THRESHOLDS="0.18 0.20 0.22 0.24 0.26" \
SKIP_EXISTING=1 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_preprocess.sh
```

默认优先使用 `outputs/coco2014_b14/{train,val}.pth`。如果不存在或 image IDs 不匹配：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
REUSE_DINO=0 \
DINO_BATCH_SIZE=8 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_preprocess.sh
```

如果你已有 `data/coco2014_full/raw_train.json` 和 `raw_val.json`，也可以避免重新生成 Raw JSON：

```bash
RAW_TRAIN_SOURCE=data/coco2014_full/raw_train.json \
RAW_VAL_SOURCE=data/coco2014_full/raw_val.json \
RUN_TAG=full14_gate_v1 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_preprocess.sh
```

预处理阶段支持 `STAGE=init|cocu|gate|select|dino|assemble` 单独重跑。使用 `SKIP_EXISTING=1` 跳过已有结果；使用 `OVERWRITE=1` 强制重建当前输入快照/阶段。建议不同实验条件使用不同 `RUN_TAG`，不要让两个进程同时写同一个 RUN_TAG。

### Step 2. Threshold Sweep

先用 Seed 123 做阈值筛选，避免一开始就训练 5 个阈值 × 3 seeds。

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
WEIGHT_TAG=full14gate_full14_gate_v1 \
SEEDS="123" \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t018 clip_t020 clip_t022 clip_t024 clip_t026" \
SKIP_EXISTING=1 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_train.sh
```

No PAMR 主评估：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
WEIGHT_TAG=full14gate_full14_gate_v1 \
SEEDS="123" PAMR=0 \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t018 clip_t020 clip_t022 clip_t024 clip_t026" \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_seg_eval.sh
```

检查：

```text
outputs/full_mscoco14_clip_gated_cocu_ecsd/full14_gate_v1/
├── clip_gate/clip_gate_summary.csv
├── captions/metrics/caption_metrics_summary.csv
└── segmentation/pamr0/seed_123/<arm>/<benchmark>/result.json
```

重点结合 Gate 接受率、人工审核 Precision、每图注入数量、增量效用和四个 benchmark 的 mIoU 选择阈值。CLIP cosine 是相似度，不是概率；0.26 只是 Subset5K 的积极候选，不应预设它在 full 数据上必然最优。

### Step 3. Three-Seed Validation

如果 full threshold sweep 仍支持 0.26，进行 Raw / ECSD / CoCu-No-Gate / Gate-0.26 的三 Seed 比较：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
WEIGHT_TAG=full14gate_full14_gate_v1 \
SEEDS="123 456 789" \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t026" \
SKIP_EXISTING=1 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_train.sh
```

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
WEIGHT_TAG=full14gate_full14_gate_v1 \
SEEDS="123 456 789" PAMR=0 \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t026" \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_seg_eval.sh
```

汇总表：

```text
outputs/.../summary/pamr0_per_seed.csv
outputs/.../summary/pamr0_mean_std.csv
outputs/.../summary/pamr0_gate_minus_raw.csv
```

### Step 4. Concept Injection Ablation（Threshold=0.26）

固定 Threshold=0.26，分别限制每张图片最多注入 1、2、3 个 CoCu Concept。默认每个 cap 先跑 Seed 123；如需三 Seed，设置 `ABLATION_SEEDS="123 456 789"`。

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
WEIGHT_TAG=full14gate_full14_gate_v1 \
ABLATION_CAPS="1 2 3" \
ABLATION_SEEDS="123" \
RUN_EVAL=1 PAMR=0 \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_ablation.sh
```

每组数据独立保存在：

```text
outputs/.../ablation/max_selected_1/
outputs/.../ablation/max_selected_2/
outputs/.../ablation/max_selected_3/
outputs/.../segmentation/ablation_cap1/pamr0/...
outputs/.../segmentation/ablation_cap2/pamr0/...
outputs/.../segmentation/ablation_cap3/pamr0/...
outputs/.../summary/ablation_cap1/
```

共享 CoCu 结果、CLIP image/concept features 和 DINO features，不重复执行 CoCu 检索。只重新执行 ECSD 选择、PTH 组装和对应训练。每个注入上限的 eval 和 summary 独立存储，不会覆盖主实验结果或其他 cap。

### Step 5. Head Activation / Caption-Head Selection

在主实验的 Raw、ECSD、CoCu-No-Gate、Gate-0.26 权重完成后执行：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=full14_gate_v1 \
WEIGHT_TAG=full14gate_full14_gate_v1 \
HEAD_SEED=123 \
HEAD_ARMS="raw ecsd cocu_no_gate clip_t026" \
HEAD_SAMPLE_SIZE=50 \
HEAD_SAMPLE_SEED=123 \
HEAD_DEVICE=cuda \
bash experiments/full_mscoco14_clip_gated_cocu_ecsd/scripts/run_head_analysis.sh
```

分析协议：

1. 从四组训练 PTH 的共同 image IDs 中固定抽取 50 张 Train2014 图像。
2. 每个 Caption arm 提取这 50 张图像对应的五条 `ann_feats` 和同一份 DINO `[12,768]` head features。
3. 加载四个训练权重，分别对四种 Caption 特征执行匹配，形成 **4×4 Train Weight-Caption Cross Evaluation**。
4. 另外从官方 Val2014 的共享 Raw 验证 PTH 中固定抽取 50 张图像。将 Val DINO 的 `disentangled_self_attn` 与 Raw Val 的 `ann_feats` 合并，执行 **4×1 Held-out Weight-Raw-Caption Evaluation**。
5. 两部分都使用原 `Caption_Head_Visualization/core.py` 的 `compute_matches`：原 Talk2DINO projector 投影文本，再与 12 个 DINO heads 做 cosine similarity，取每条 Caption 的 Top-1 Head。
6. 统计 Unique Head Count、Head Coverage、Head Usage、Entropy、Top-1 Cosine 和 Top-1/Top-2 Margin。

规模：Train 4×4 × 50 × 5 = 4,000 次；Val 4×1 × 50 × 5 = 1,000 次；总计 **5,000 次 Caption-Head 匹配**。

特别注意：每张图只有五条 Caption，因此单张图像的 `unique_heads_used` 最大为 5，而不是 12。`head_coverage_12 = unique_heads_used / 12`。

这项分析是对训练图像上 Caption-to-Head 选择机制的诊断。DINO head features 在不同 arm 间固定不变；变化反映训练得到的 projector 如何改变 Caption 与 Head 的匹配，不代表冻结的 DINO 原始 Attention Map 本身发生变化。它也不是分割 mask。

Head 输出：

```text
outputs/.../head_analysis/seed_123/
├── train_cross/                 # 4x4，50 张 Train2014 图像
│   ├── manifest_50.json
│   ├── cross_evaluation_summary.csv
│   ├── per_image_metrics.csv
│   ├── per_caption_matches.csv
│   ├── head_usage_distribution.csv
│   ├── weight_effect_summary.csv
│   ├── caption_effect_summary.csv
│   ├── heatmap_*.png
│   └── interpretation.txt
├── val_raw_dataset/             # Val2014 Raw + 12-head DINO features
│   └── datasets/raw_train.pth
└── val_raw/                     # 4x1，50 张 Val2014 图像
    ├── manifest_50.json
    ├── cross_evaluation_summary.csv
    ├── per_image_metrics.csv
    ├── per_caption_matches.csv
    ├── head_usage_distribution.csv
    └── heatmap_*.png
```

Val2014 Head 分析要求 `features/dino_val.pth` 中存在 `disentangled_self_attn`。如果复用的 Val DINO PTH 只有 `avg_self_attn_out`，请设置 `REUSE_DINO=0` 重新提取 Val2014 两种特征后再运行 Head 分析。

如果只训练了部分 arms，`HEAD_ARMS` 必须同步调整，且对应权重必须存在。

## 6. 其他常用控制项

| 环境变量 | 默认值 | 作用 |
|---|---:|---|
| `RUN_TAG` | `full14_v1` | 输出子目录标识 |
| `COCO_ROOT` | `coco` | COCO2014 根目录 |
| `THRESHOLDS` | `0.18 0.20 0.22 0.24 0.26` | CLIP Gate 阈值 |
| `COCU_TOP_K` | `8` | CoCu 图像邻居数量 |
| `COCU_TOP_CONCEPTS` | `20` | 每张图 CoCu 候选上限 |
| `MAX_CONCEPTS` | `10` | Gate 后进入 ECSD 的候选上限 |
| `MAX_SELECTED` | `2` | 每张图最多选中的 CoCu Concept 数 |
| `MIN_UTILITY_GAIN` | `0.0` | 正向效用替换门槛 |
| `REUSE_DINO` | `1` | 优先复用已有 DINO PTH |
| `DINO_TRAIN_SOURCE` | `outputs/coco2014_b14/train.pth` | Train DINO 特征来源 |
| `DINO_VAL_SOURCE` | `outputs/coco2014_b14/val.pth` | Val DINO 特征来源 |
| `PAMR` | `0` | 分割评估是否启用 PAMR |
| `SKIP_EXISTING` | `0` | 跳过已完成的阶段/权重 |
| `OVERWRITE` | `0` | 允许覆盖当前 RUN_TAG 的已有产物 |

## 7. 检查边界

本包的静态 Python/Bash 语法检查与依赖路径检查可在仓库根目录执行。**当前交付环境无法访问你的 4090D 服务器、COCO 原始图像和 CUDA 训练环境，因此没有声称已经完成真实 GPU CoCu 提取、82,783 张训练或 OVSS 评估。** 首次请先跑 Smoke Test，再进行完整预处理和 Seed 123 闭环。

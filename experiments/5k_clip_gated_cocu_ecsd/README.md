# 5K CLIP-Gated CoCu-ECSD

## 1. 实验目标

本实验验证：**CoCu 从 Raw MSCOCO14 Captions 中提出的新增 Concept，经过 CLIP 图文相似度审查后，再交给 ECSD 进行语义选择，是否比不经过审查的 CoCu-ECSD 更适合 Talk2DINO OVSS。**

本实验严格使用 Raw Captions，不读取 `rich_captions`、`rich_diversity_captions` 等字段，不使用 LLM 读取图像或生成 Caption。

核心流程：

```text
Raw MSCOCO14 Captions
        |
        v
Fresh CoCu Concept Extraction
        |
        v
CLIP Image-Concept Similarity
        |
        +---- score < threshold ----> Reject
        |
        +---- score >= threshold ---> Accepted Concept Pool
                                         |
                                         v
                              Existing ECSD Candidate Builder
                                         |
                                         v
                              Existing ECSD B4 Selection
                                         |
                                         v
                         Positive-Utility / Baseline Rollback
                                         |
                                         v
                           Five Captions per Training Image
                                         |
                                         v
                         Original Talk2DINO Training / OVSS
```

## 2. Ponytail 与隔离原则

- 新增目录：`experiments/5k_clip_gated_cocu_ecsd/`。
- 不修改原有 `train.py`、`src/model.py`、`src/dataset.py`、CoCu、ECSD 和 OVSS 代码。
- 输入快照独立保存在 `experiments/5k_clip_gated_cocu_ecsd/inputs/<RUN_TAG>/`。
- 所有新生成的 CoCu 结果、CLIP 分数、Caption、训练数据、权重、日志和分割结果保存在 `experiments/5k_clip_gated_cocu_ecsd/outputs/<RUN_TAG>/`。
- 原始 COCO 图像通过 symlink 暂存，不复制大体积图像文件。
- 训练阶段复用原始训练入口适配器 `experiments/full_mscoco14_ecsd/train_seeded.py`。权重训练完成后移动到本实验 `outputs/<RUN_TAG>/weights/`。
- 分割评估时临时在仓库根目录 `weights/` 创建指向隔离权重的 symlink，评估结束自动删除。

## 3. 本次重新生成的 CoCu Concepts

**不会读取或复用之前 CoCu-ECSD 实验的 `cocu_matches.json`、候选池或 CLIP cache。**

每个 `RUN_TAG` 都会重新执行以下操作：

1. 从 Raw Captions 中创建本次实验专属的 train/val split。
2. 仅从 train Raw Captions 中匹配现有 CoCu exact-gallery 词表，形成新的 `train_gallery.json`。Validation captions 不参与 gallery 构建。
3. 调用仓库原有 `experiments/cocu_imagelevel_compare/build_curated_concepts.py`，重新计算 train image features、gallery concept features、image neighbors 和 CoCu ranking。
4. 使用 `--overwrite` 强制重算本次 RUN_TAG 的 CoCu feature cache 和 neighbor cache。
5. 输出新的 `fresh_cocu_matches.json`，默认每张图保留 CoCu 排名前 20 的新增概念。

这里复用的是**已有 CoCu 算法和 exact-gallery 词表资源**，不是复用之前实验产生的概念结果。新增概念候选由当前 RUN_TAG 的 Raw Train Captions 和当前 Train Images 重新检索得到。

CoCu 默认采用 `--exclude-self`，避免检索邻居包含图像自身。候选概念仍然来自 Raw Caption 中可 exact-match 的概念词表，不会调用 LLM。

## 4. CLIP Reliability Gate

CLIP 使用仓库已有的 OpenAI CLIP ViT-B/16 权重，图像与文本特征均做 L2 normalization：

\[
S(I,c)=\operatorname{Norm}(E_I(I))^\top\operatorname{Norm}(E_T(\text{a photo of a }c))
\]

- Prompt：`a photo of a {concept}`。
- `S(I,c)` 是图文余弦相似度，不是概率。
- `S(I,c) >= threshold`：Concept 允许进入 ECSD 候选池。
- `S(I,c) < threshold`：Concept 被拒绝。

默认探索阈值：`0.18, 0.20, 0.22, 0.24, 0.26`。这些只是初始 sweep 点，不代表已经校准的最优阈值。不同 CLIP 权重、prompt 和候选分布会改变分数范围。

Gate 直接复用刚刚 CoCu 提取时生成的 CLIP image/concept feature cache 计算候选图文相似度，不额外重复编码同一批图像。ECSD 的 Caption 文本 embedding 使用本实验独立的 `clip_text_embedding_cache`，不读取其他实验的 embedding cache。

### 人工阈值校准

`clip_gate/manual_audit_candidates.csv` 默认随机抽取 100 张 train 图像，每张导出 CoCu 排名前 5 的候选。请人工填写：

- `human_visible=1`：概念在图像中有明确视觉依据。
- `human_visible=0`：概念在图像中不存在或无法确认。

然后执行：

```bash
python experiments/5k_clip_gated_cocu_ecsd/src/calibrate_threshold.py \
  --audit-csv experiments/5k_clip_gated_cocu_ecsd/outputs/clipgate_v1/clip_gate/manual_audit_candidates.csv \
  --output experiments/5k_clip_gated_cocu_ecsd/outputs/clipgate_v1/clip_gate/threshold_calibration.json \
  --precision-target 0.90
```

脚本选择达到目标 Precision 的最低阈值。如果没有阈值达到目标，会明确返回 `selected_threshold: null`，不会伪造一个最佳值。

如果人工校准得到例如 `0.23`，可以不重新运行 CoCu 和 CLIP Gate，只重做 Caption 选择与 PTH 组装：

```bash
CUDA_VISIBLE_DEVICES=0 RUN_TAG=clipgate_v1 THRESHOLDS="0.23" STAGE=select \
  bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_preprocess.sh
CUDA_VISIBLE_DEVICES=0 RUN_TAG=clipgate_v1 THRESHOLDS="0.23" STAGE=assemble \
  bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_preprocess.sh
```

这样会生成 `clip_t023`，对应的训练数据为 `datasets/clip_t023_train.pth`。

## 5. ECSD 注入和 Baseline Protection

复用的原始模块：

- `experiments/5k_ecsd_v3/candidate_quality/build_candidate_pool_v3.py`
- `experiments/5k_ecsd_v3/candidate_quality/semantic_role_classifier.py`
- `experiments/5k_ecsd_v3/selection_ablation/selection_methods_v3.py`
- `experiments/5k_cocu_ecsd/pipeline.py` 中的 `build_pool`、`select`、`metrics`。

每张图像执行：

1. 仅用五条 Raw Captions 建立原始 ECSD 候选池。
2. 先独立运行原始 ECSD B4，得到 `baseline` 五条 Caption。
3. 将 CLIP Gate 通过的 CoCu Concept 加入候选池，最多保留前 `MAX_CONCEPTS=10` 个合格候选。
4. 复用 CoCu-ECSD 原有 B4 选择器，最多允许提出 `MAX_SELECTED=2` 个 CoCu Concept。
5. 以原始 ECSD 五条 Caption 为底稿，只允许用被选中的 CoCu Concept 替换非锚点 Caption，不重新排列或改写其他 baseline Caption。
6. 计算替换后的集合相对于原始 ECSD baseline 的增量效用。
7. 只有同时满足“至少完成一次正向替换”以及“最终增量效用大于 `MIN_UTILITY_GAIN`”时，才接受新集合。
8. 否则完整回滚到原始 ECSD 五条 Caption。

增量效用检查使用固定集合指标：

\[
U(S)=0.4C(S)+0.4D(S)+0.2R(S)-0.1Red(S)
\]

其中 `C` 由 Raw Coverage 与 CoCu Coverage 组成，`D` 为 CLIP 文本特征平均 pairwise distance，`R` 为语义角色覆盖，`Red` 为平均 weighted-Jaccard 冗余。该效用仅作为 CoCu 注入的接受/回滚判据，实际候选排序仍复用仓库已有 ECSD B4 selector。

**重要保证：** 如果没有 Concept 通过 Threshold，或者没有 Concept 被 ECSD 选中，或者没有非锚点替换带来正向效用，最终输出必须与本次同一份 Raw-only ECSD baseline 完全一致。CoCu 候选池的存在不会单独改变最终 Caption。

## 6. 安装与放置

在服务器 Talk2DINO 根目录执行。示例路径沿用当前实验仓库：

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip -n /path/to/5k_clip_gated_cocu_ecsd.zip -d experiments/
```

解压后：

```text
Talk2DINO/
└── experiments/
    └── 5k_clip_gated_cocu_ecsd/
        ├── configs/default.json
        ├── inputs/                         # 每个 RUN_TAG 的 Raw 输入快照
        ├── outputs/                        # 每个 RUN_TAG 的全部新结果
        ├── scripts/
        │   ├── run_smoke_test.sh
        │   ├── run_preprocess.sh
        │   ├── run_train.sh
        │   ├── run_seg_eval.sh
        │   ├── run_all.sh
        │   └── validate_package.sh
        ├── src/
        │   ├── prepare_inputs.py
        │   ├── clip_gate.py
        │   ├── select_captions.py
        │   ├── assemble_datasets.py
        │   ├── calibrate_threshold.py
        │   └── collect_results.py
        └── README.md
```

## 7. 环境检查

先执行静态检查（不需要 GPU）：

```bash
bash experiments/5k_clip_gated_cocu_ecsd/scripts/validate_package.sh
```

再检查运行环境：

```bash
conda activate talk2dino
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO

python -c 'import torch, clip; print(torch.__version__, torch.cuda.is_available())'
test -f ~/.cache/clip/ViT-B-16.pt && echo "CLIP cache OK"
test -f experiments/cocu_imagelevel_compare/MSCOCO14_train_gallery_exactmatch.json && echo "CoCu gallery OK"
test -f experiments/5k_ecsd_v3/configs/default.json && echo "ECSD config OK"
```

注意：原有 `build_curated_concepts.py` 使用 OpenAI CLIP 默认 cache 目录，因此本实验要求 `~/.cache/clip/ViT-B-16.pt` 存在。`CLIP_CACHE` 默认也是该目录。

## 8. 推荐执行步骤

### Step 0：先跑小规模 Smoke Test

只抽取 30 张图像，划分 25 train / 5 val。该步骤完成 CoCu、CLIP Gate、ECSD、DINO/CLIP 特征提取和 PTH audit，不启动 Talk2DINO 训练。

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_smoke_01 \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_smoke_test.sh
```

如果 Smoke Test 的 `RUN_TAG` 已经存在，请换一个新名字。

### Step 1：5K 完整预处理与 Caption 生成

默认输入优先使用：

`data/coco2014_subset_50k/5k_diversity.json`

如果不存在，则尝试：

`data/coco2014_subset_50k/5k_rich_diversity.json`

无论使用哪个 JSON，程序只读取 `raw_captions` 字段。也可以显式指定：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_v1 \
SOURCE_CAPTIONS=data/coco2014_subset_50k/5k_diversity.json \
THRESHOLDS="0.18 0.20 0.22 0.24 0.26" \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_preprocess.sh
```

如果你的源文件名不同，只修改 `SOURCE_CAPTIONS`，不需要改 Python 文件。

### Step 2：检查 Gate 和 Caption 结果

主要查看：

```text
experiments/5k_clip_gated_cocu_ecsd/outputs/clipgate_v1/
├── cocu/
│   ├── fresh_cocu_matches.json
│   └── cache/
├── clip_gate/
│   ├── clip_gate_scores.json
│   ├── clip_gate_summary.csv
│   └── manual_audit_candidates.csv
├── captions/
│   ├── selected_captions.json
│   ├── selection_metadata.json
│   ├── candidate_pool_*.jsonl
│   ├── selection_trace_*.jsonl
│   └── metrics/
│       ├── caption_metrics_per_image.csv
│       └── caption_metrics_summary.csv
├── features/dino.pth
├── datasets/
│   ├── raw_train.pth
│   ├── ecsd_train.pth
│   ├── cocu_no_gate_train.pth
│   ├── clip_t018_train.pth
│   ├── clip_t020_train.pth
│   ├── clip_t022_train.pth
│   ├── clip_t024_train.pth
│   ├── clip_t026_train.pth
│   └── raw_val.pth
└── audit_report.json
```

`clip_gate_summary.csv` 观察不同阈值的接受率。`caption_metrics_summary.csv` 观察 CISD、Raw Coverage、CoCu slots、注入率和增量效用。人工核验 CSV 是空白标注模板，需要人工填写后才能用于 Precision 校准。

### Step 3：先选择阈值，再训练

建议不要一开始就把所有阈值全部训练三遍。先检查人工审查结果、Concept Acceptance Rate 和 Caption Metrics，再选择 1 个或 2 个代表性阈值。

例如先比较 Raw、ECSD、无 Gate CoCu 和 0.22 Gate：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_v1 \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t022" \
SEEDS="123" \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_train.sh
```

### Step 4：正式三 Seed 训练

确定阈值后执行，例如选择 0.22：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_v1 \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t022" \
SEEDS="123 456 789" \
SKIP_EXISTING=1 \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_train.sh
```

如果最终阈值是 0.24，将 `clip_t022` 改为 `clip_t024`。命名规则为 `threshold * 100`，例如 0.21 对应 `clip_t021`。

### Step 5：OVSS 分割评估

No PAMR：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_v1 \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t022" \
SEEDS="123 456 789" \
PAMR=0 MASTER_PORT=29617 \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_seg_eval.sh
```

PAMR：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_v1 \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t022" \
SEEDS="123 456 789" \
PAMR=1 MASTER_PORT=29618 \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_seg_eval.sh
```

评估结果和汇总表保存在本实验 `outputs/clipgate_v1/segmentation/`、`seg_per_seed.csv`、`seg_summary.csv`。

### 一键执行

如果已经确定阈值和训练组，也可以使用：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_TAG=clipgate_v1 \
TRAIN_ARMS="raw ecsd cocu_no_gate clip_t022" \
EVAL_ARMS="raw ecsd cocu_no_gate clip_t022" \
SEEDS="123 456 789" PAMR=0 \
bash experiments/5k_clip_gated_cocu_ecsd/scripts/run_all.sh
```

## 9. 独立输入和输出目录

每个 RUN_TAG 都有独立快照：

```text
experiments/5k_clip_gated_cocu_ecsd/
├── inputs/clipgate_v1/
│   ├── raw_captions.json       # 只保留 image_id + raw_captions
│   ├── images/train2014/       # 原 COCO 图像的 symlink
│   ├── base.pth
│   ├── image_manifest.json
│   ├── split.json
│   ├── train_coco.json         # 只包含 train raw captions
│   ├── train_gallery.json      # 从 train raw captions 过滤出的 CoCu gallery
│   └── input_manifest.json
└── outputs/clipgate_v1/
    ├── cocu/                   # 本次重新提取的 CoCu Concepts 和 cache
    ├── clip_gate/              # CLIP 相似度、阈值统计、人工审查模板
    ├── captions/               # ECSD 候选池、选择结果、trace、指标
    ├── clip_text_embedding_cache/
    ├── features/dino.pth
    ├── datasets/               # Talk2DINO PTH + ann_feats
    ├── weights/                # 本实验训练权重
    ├── segmentation/           # PAMR0/PAMR1 分割结果
    ├── logs/
    ├── config_snapshot/
    └── audit_report.json
```

## 10. 重要控制变量和解释边界

- 所有 Caption arm 使用相同 train/val image split。
- 所有 arm 固定五条 Caption / Image，验证集统一使用 Raw Captions。
- Raw、ECSD、CoCu-No-Gate、各 CLIP Threshold 组共享同一份 DINO features。
- CLIP Gate 是 image-level relevance 审查，不代表 Concept 的局部区域已被验证。高图文相似度不等于该对象一定有清晰的局部像素区域。
- CoCu 的候选词汇来自现有 exact-gallery 词表与 train Raw Captions 的交集。该词表是概念检索资源，不是旧实验生成的候选结果。
- Threshold 是本实验的独立变量。请同时报告阈值、接受率、人工 Precision/Recall、CoCu 注入率和 OVSS mIoU。
- 训练权重永久保存在本实验 outputs。仓库根目录 `weights/` 只在原始训练写权重或分割评估加载权重时短暂使用。
- 不要同时对同一 RUN_TAG 和同一权重启动多个评估进程，因为原始评估框架会写共享的 `segmentation_results/<weight>.json`。

## 11. 检查状态

本 ZIP 提供独立实验代码和完整运行脚本。静态语法检查与 ZIP 完整性检查会在交付前执行。**尚未在你的 4090D 服务器上执行真实 GPU CoCu 提取、Talk2DINO 训练或 OVSS 评估**，所以第一次请先跑 Smoke Test，再进行完整 5K 实验。

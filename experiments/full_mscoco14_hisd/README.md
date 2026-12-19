# Full MSCOCO14 HISD (Raw / Min-HISD / Max-HISD)

独立实验代码，不修改任何原始文件。三组共用原始 5 条 caption、原始训练及验证数据、projector、InfoNCE、优化器、OVSS 推理；只对训练阶段的 DINO pooled head 候选集合做干预。Min/Max 每图从 12 个 head 中精确穷举 C(12,5)=792 个组合，最小化/最大化 10 对 cosine distance 的均值。Raw 使用全部 12 个。五条 caption 可以匹配同一个 head。保持原始 head ID，按字典序解决数值完全相等的组合，头特征保持原来的数值（计算 HISD 时才归一化）。验证用原始 `avg_self_attn_out`，评估与 head 分析均不筛选 heads。

## 1. 放置 / 依赖

在 Talk2DINO 根目录解压 ZIP（不是 experiments 下）。使用既有 talk2dino conda 环境；需要 GitHub main 已有的 `experiments/full_mscoco14_ecsd/{build_raw_captions,caption_policy}.py`、`experiments/dcs_sampling/seg_entry.py`、`experiments/Caption_Head_Visualization/core.py`、原始 `src/{dataset,model,train_util,loss}.py`、`dino_extraction_v2.py`、`text_features_extraction.py`。不要单独重新安装 PyTorch/mmseg。先运行 `check`。

```bash
cd /path/to/Talk2DINO
unzip /path/to/full_mscoco14_hisd.zip -d .
conda activate talk2dino
S=experiments/full_mscoco14_hisd/run.sh
bash "$S" check
```

## 2. 准备数据

默认查找 `outputs/full_mscoco14_ecsd/work/raw_train.pth` 和 `raw_val.pth`（已含 ann_feats），只读，验证维度、image_id、caption counts 和 train/val 不相交。也可指定 `RAW_TRAIN` / `RAW_VAL`。如 COCO 原始 annotation JSON 可用，则逐图比较已有缓存 caption 与 full ECSD 修复版的 first-five-by-annotation-ID 策略，避免 5/6 caption 冲突。原始官方文件有些图像超过五条，统一只取前五并记录丢弃的额外 caption 计数；这是为了对齐已有 Full Raw，不是使用全部原始 captions。如果原始 annotation 不可用，缓存仅做结构检查，protocol.json 会记录 `official_caption_verified=false`，正式实验务必确认来源。默认 82,783 train、40,504 val，caption 数分别为 413,915 和 202,520；不接受 subset 混入。缓存的 backbone/分辨率/CLIP 版本无法仅凭 tensor shape 证明，必须由用户核对。默认 COCO root `coco`，不存在时尝试 `data/coco2014`；可显式设 `COCO_ROOT`、`TRAIN_ANN`、`VAL_ANN`。若原始缓存不存在，复用 `outputs/coco2014_b14/{train,val}.pth` DINO 特征（或 `DINO_TRAIN_SOURCE`/`DINO_VAL_SOURCE`），检查 ID 一致后使用原始 CLIP extractor；无 DINO 缓存则使用原始 DINO extractor，ViT-B/14-reg、448。若旧 Raw 缓存不兼容，使用新 OUT_DIR + `FRESH_RAW=1`；若 DINO 也需重提，加 `FRESH_DINO=1`。不调用 ECSD 生成过程。

```bash
export CUDA_VISIBLE_DEVICES=0
# export COCO_ROOT=/path/to/coco2014
bash "$S" prepare
# or: RAW_TRAIN=/path/raw_train.pth RAW_VAL=/path/raw_val.pth bash "$S" prepare
# CPU selection only if raw caches already exist: DEVICE=cpu HISD_BATCH_SIZE=64 bash "$S" prepare
```

`prepare` 只保存 image_id→min/max 原始索引、统计和协议，不生成两份重复的全量训练 PTH。若缓存被改写，训练会拒绝旧协议。改变输入、K、caption policy 或 extraction 配置，使用新 OUT_DIR；不要同时运行两个共享输出目录的进程。缓存 PTH 必须来自可信来源。全量 PTH 使用 CPU RAM，读取时需要较充足内存（建议至少 32GB 可用，视缓存字段和存储方式可能需更多）。

## 3. Smoke test

复用全量 selection，独立保存一次小规模 GPU 流程（不要将 smoke mIoU 作为正式结果）。

```bash
export PREP_DIR=outputs/full_mscoco14_hisd
OUT_DIR=outputs/full_mscoco14_hisd_smoke EPOCHS=1 TRAIN_LIMIT=128 VAL_LIMIT=64 SEEDS=123 bash "$S" train
OUT_DIR=outputs/full_mscoco14_hisd_smoke SEEDS=123 BENCHMARKS=voc20 PAMR=0 bash "$S" seg
unset PREP_DIR
```

每个图的五条 caption 同时保留，按固定 seed 123 抽 image IDs。Smoke 仍加载完整 PTH，只缩短训练 steps；不用于显存以外的内存测试。也可 `OUT_DIR=outputs/full_mscoco14_hisd_smoke PREP_DIR=outputs/full_mscoco14_hisd HEAD_IMAGES=10 bash "$S" head`。如果现有 Val cache 没有 12 heads，head 分析会从 COCO val2014 重新提取固定 50 张图的 head 特征，需正确 COCO_ROOT 在 prepare 时提供。

## 4. 正式训练、评估

```bash
export SEEDS='123 456 789'
export ARMS='raw min_hisd max_hisd'
bash "$S" train
PAMR=0 bash "$S" seg
HEAD_SEEDS=123 bash "$S" head
bash "$S" summary
# optional:
PAMR=1 bash "$S" seg
bash "$S" summary
```

默认 single seed 123；上面设置后 9 次训练。100e / batch 128 / lr 1e-4 / Adam / 原始 config 中的 save_best_model=False（保存 final 权重）；继承原始训练 loop 包括其原始 validation 实现，不修改 loss 或 sampling。训练通过原 `DinoClipDataset` 读取数据，在内存中按 image_id 替换 image tensor 为 gather 后的 5x768（Raw 原 12x768），保留原始 caption-level DataLoader；直接调用 `ProjectionLayer.from_config` 和 `src.train_util.do_train`，不调用会硬编码 root weights 的 `train_and_eval`。不使用外部 teacher，不新增可学习参数。原始 Max-Score 对每条 caption 的配对 image 选择最佳 head，再按原逻辑计算 batch InfoNCE；并非五条 caption 与五个 head 一对一。所有组的验证用同一 raw val PTH，训练 seed 相同。

`ARMS` / `SEEDS` 可独立运行，例如 `ARMS='min_hisd max_hisd' SEEDS=123 bash "$S" train`。已完成且配置匹配的训练自动跳过；`OVERWRITE=1` 显式覆盖并清除对应 OVSS 结果；重跑 head/summary 刷新旧统计。改变训练参数建议新 OUT_DIR + PREP_DIR 指向原准备目录。评估通过现有 DCS seg_entry 重定向 metrics writer，原 evaluator 使用绝对 checkpoint prefix（经核对 `os.path.join('weights', absolute_path)` 解析到 outputs），无需 root weights 复制；PAMR 0/1 分开存储，`SKIP_EXISTING=0` 可重评，`MASTER_PORT=29617`、`NPROC_PER_NODE=1` 可改。评估需要原 repo 的 benchmark 数据、配置、mmseg 依赖。保留默认 standard model architecture，其他 architecture 不支持原 OVSS wrapper。

## 5. Output policy

```
outputs/full_mscoco14_hisd/
  protocol.json
  work/                          # only newly extracted cache if needed
  selection/{indices.pth,per_image.csv,summary.csv,hisd_distribution.png}
  logs/
  runs/{raw,min_hisd,max_hisd}/seed_123/
    model.pth, run.json, losses.csv
    seg/pamr_0/{voc20,context59,coco_stuff,ade20k}/metrics.json,eval.log
    seg/pamr_1/...
  head_analysis/{manifest.json,per_image.csv,per_caption.csv,summary.csv}
  summary/{per_seed_results.csv,aggregate_results.csv,paired_seed_delta.csv}
```

每个实验的所有生成产物都写入 outputs；不写 experiments、root weights、root segmentation_results。已有共享特征仍在其原始目录；第三方预训练模型下载缓存由现有环境管理，不属于实验产物。输出目录必须位于 repo outputs 下。Head analysis 固定同一 50 个 val image_id，对每个权重用 12 heads + 5 raw captions；unique<=5, coverage=unique/12, entropy/log(12), effective heads、cosine、margin。候选 HISD 和激活多样性不同。Summary 分 PAMR，未完成留空，单 seed 不伪造 std，paired delta 只在两个 seed 对应结果均存在时计算。Raw vs Min/Max 同时改变候选数量；Min vs Max 才是等 K 对照。需要解释特征差异不等同真实语义差异。可后续加入 Random-5，但本包只包含指定三组。

## 6. 验证范围

本包核对了 GitHub main 的 full ECSD、DCS、原始 dataset/model/loss/train_util、OVSS loader 和 head matching 接口；GitHub main 未发现 `experiments/5k_hisd/`，因此按既有实验描述实现相同精确 HISD，而非导入未提交的脚本。离线 CPU synthetic tests 验证穷举 min/max、边界/tie、dataset gather 与 cache audit；Bash syntax check。没有在真实 GPU、全量 COCO 特征或 benchmark 环境中运行，服务器第一次请先 smoke。没有声称模型效果或运行成功。

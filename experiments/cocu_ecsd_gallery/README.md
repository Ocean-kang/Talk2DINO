# CoCu-ECSD · Expanded Gallery

在 Ocean-kang/Talk2DINO 仓库根目录解压本增量包。只新增 experiments/cocu_ecsd_gallery/。其中 cocu_gallery.json 是用户提供的完整静态输入。实验结果统一写入 outputs/cocu_ecsd_gallery/<SCALE>/<RUN_TAG>/。

## 快速开始

```bash
cd /home/master/software/oymk/talk2dino
conda activate talk2dino
unzip -n ~/cocu_ecsd_gallery.zip -d .
export CUDA_VISIBLE_DEVICES=0
R=experiments/cocu_ecsd_gallery/run.sh
python -B experiments/cocu_ecsd_gallery/test_gallery.py
bash "$R" check
SCALE=smoke bash "$R" prepare
bash "$R" audit
bash "$R" select
cat outputs/cocu_ecsd_gallery/5k/v1/summary/paired_changes.csv
bash "$R" prepare
SEEDS="123 456 789" bash "$R" all
```

只调用已有 Talk2DINO 环境。需要 Linux、Bash、PyTorch、OpenAI CLIP、DINOv2、原 OVSS 依赖与数据集。check 检查部分路径、核心导入、CLIP 权重和 CUDA，不能代替真实数据测试。test_gallery.py 使用合成向量，不下载模型或训练。smoke 从原始 5K 文件按图像 ID 取前 120 张，再按相同随机划分规则取 100/20，运行 prepare 可检验真实 GPU 预处理。各规模、各 RUN_TAG 独立。

## 输入

- 5k 与 smoke 默认 DATA_DIR=data/coco2014_subset_50k。优先读取 5k_diversity.json，回退到 5k_rich_diversity.json。只使用 image_id 与五条 raw_captions。5K 固定 split_seed=123，4500 训练、500 验证。SOURCE_CAPTIONS 可单独指定，DATA_DIR 可指向含 train2014 和 val2014 的 COCO 根目录。原图通过符号链接暂存。
- full 默认先找 data/coco2014，否则用 coco。COCO_ROOT 下应有 train2014、val2014 和 annotations/captions_{train,val}2014.json。官方划分 82783/40504。按标注 ID 升序取前五条。验证集只有 Raw。
- CLIP 权重在 ~/.cache/clip/ViT-B-16.pt。沿用仓库的模型缓存、数据目录与 OVSS 配置。Full 自动尝试 outputs/coco2014_b14/train.pth 和 val.pth，REUSE_DINO=0 可关闭自动复用。显式 DINO_TRAIN_SOURCE 和 DINO_VAL_SOURCE 优先，保持同一标签各阶段环境变量一致。只复用确认由 DINOv2 ViT-B/14 Reg 448 提取的特征。检查 ID、有限值与形状 12×768、768。
- 仓库必须有 experiments/{5k_ecsd,5k_ecsd_v3,5k_cocu_ecsd,5k_clip_gated_cocu_ecsd,cocu_imagelevel_compare,full_mscoco14_ecsd,full_mscoco14_clip_gated_cocu_ecsd} 及原训练和分割模块。没有对应模块时请核对仓库版本。包内不复制原仓库代码。

```bash
# 5K caption 和图片在不同文件夹时
export SOURCE_CAPTIONS=data/coco2014_subset_50k/5k_rich_diversity.json
export DATA_DIR=data/coco2014
bash "$R" check
bash "$R" select
```

## 分组和筛选

|编号|目录名|候选来源|
|---|---|---|
|E0|raw|五条原始描述|
|E1|ecsd|原始描述构建 B4 候选|
|E2 / E3|cocu_old / cocu_new|近邻文本与旧 / 新库精确匹配|
|E4 / E5|direct_old / direct_new|图像直接检索旧 / 新库|
|E6 / E7|hybrid_old / hybrid_new|近邻与直接检索合并，旧 / 新库|

旧库取自 experiments/cocu_imagelevel_compare/MSCOCO14_train_gallery_exactmatch.json 的 1515 词，新库 1921 词，差集 406。近邻检索只看训练图像及其原始描述，按仓库原函数做短语匹配。保留输入阶段生成的 train_gallery.json 供追溯。直接检索用固定的完整词表，不把词库裁到当前训练划分已观测概念。因此 5K 的 Direct Old 也使用完整 1515 词，实验报告应说明固定外部词表这一条件。

1. 使用 build_curated_concepts.py 提取冻结 CLIP 特征，按概念文本映射索引，两组共用图像与文本特征、排除自身的 Top-8 近邻。CoCu 按原排序取最多 20 个原图未提到的概念。Direct 排除已有概念后按归一化 CLIP 余弦取前 20。
2. GATE 默认 0.26，取大于等于阈值的词。Direct 分支过门后最多保留 5 个。Hybrid 从 CoCu 开始交替合并两个通过筛选的列表，重复项只保留第一次。分支内部保留原排名，避免直接比较不同量纲的分数。
3. 复用 5k_cocu_ecsd/pipeline.py 的 build_pool、select、metrics 和 5k_clip_gated_cocu_ecsd 的 incremental_inject。B4 最多接收 10 个有效概念，保护首条 anchor，最多替换 2 条，要求效用增益为正。每图固定 5 条。模型训练仍用原始未归一化 ann_feats。默认配置 configs/vitb_mlp_infonce.yaml 为 100 epochs。
4. 当新增词完全没有在训练 captions 出现时，E2/E3 可能一致。先读 paired_changes.csv，再决定训练组。E5−E4 和 E7−E6 用于隔离词表扩展的影响。Hybrid 与单分支的候选预算不同，比较时请一并查看实际通过与入选数量。

## 阶段和恢复

- audit 只构造输入并统计训练词表命中。select 计算八组 caption 和统计，不训练。prepare 在需要时执行前两步，再组装指定组和共享 Raw 验证集，自动增加 Raw 训练集。首次 prepare 不设置 ARMS 可随时从八组中选子集训练。
- train 仅训练。heads 只做训练后分析。eval 运行分割评测及汇总。summary 重建汇总。all 依次执行准备、每组训练、head 分析、分割与汇总，默认全部八组、seed 123、PAMR=0。额外 seeds 通过 SEEDS 指定。一个 GPU 依次执行。显存不足可设置 CLIP_BATCH=32 DINO_BATCH=4。
- 同一标签下再次运行会跳过完整的 caption、已审计数据、已有权重和完成的单项评测。中断的训练从该组开头重跑。已完成的检索缓存可以复用。首次准备只选择部分组后要增加组，请换 RUN_TAG。修改阈值、原图、模型或输入源时换标签。同一个标签不并发运行。汇总表按本次指定的 seeds、arms、benchmarks 重建。
- 分割使用原版 configs 下的四套配置，默认 BENCHMARKS="voc20 context59 coco_stuff ade20k"。PAMR=1 可复用已有权重。多任务并行请分开 RUN_TAG 并设置不同 MASTER_PORT。
- 训练和评测在 outputs 下建立工作目录，评测用临时符号链接访问原版 src、configs、data 与本实验权重。不会向仓库根目录 weights 或 segmentation_results 写结果。请勿使用解引用符号链接的方式打包整个输出目录。

```bash
# 已准备八组时，先比较五个组
ARMS="E0 E2 E3 E6 E7" SEEDS=123 bash "$R" all
# 只重评，须先训练对应权重
ARMS="E0 E2 E3 E6 E7" PAMR=1 SEEDS=123 bash "$R" eval
# 更换阈值
RUN_TAG=t024 GATE=0.24 bash "$R" select
# Full 先检查，再选择，最后训练需要的组
export SCALE=full COCO_ROOT=data/coco2014 RUN_TAG=v1
bash "$R" check
bash "$R" select
ARMS="E0 E2 E3 E6 E7" SEEDS="123 456 789" bash "$R" all
```

## 结果

- summary/match.json 和 exact_match.csv 给出新增词命中及每个词的训练图像数。
- summary/gallery.csv 汇总八组。retrieved、gate_hits、passed、eligible、chosen 分别表示各图去重后的候选总数、达到阈值、应用分支上限后、B4 过滤后、最终注入次数。added_ 前缀只统计差集。GU_new 为实际注入的不同新词数除以 406。NCIR 为注入过新增词的图片比例。added_selection_rate 使用 added_passed 作分母。mean_cisd 为 1 减五条文本两两平均余弦。未定义比例留空。
- summary/added_words.csv、paired_changes.csv 和 manual_audit.csv 用于逐词统计、同一检索方式下新旧库逐图对比、最多 100 张发生新增词注入的图片抽查。人工填写 human_visible 为 1 或 0。
- captions/selected_captions.json 保存所有组的最终五条文本。captions/trace.jsonl 按图和组记录候选、相似度和入选词。retrieval.pt 为训练图像和词表特征与近邻。
- datasets、features、weights、logs、segmentation 存储训练输入、特征、权重、阶段日志与评测。summary/pamr0_per_seed.csv、pamr0_mean_std.csv、pamr0_paired_delta.csv 包含单 seed、样本标准差及配对差值。avg 是本次指定的完整评测集算术平均，单 seed 的标准差留空。只有成对组都存在时才计算差值。
- heads/ 和 summary/pamr0_heads.csv 使用固定随机 500 张训练图（不足时取全部），每组权重分别匹配 Raw 和该组训练文本。unique_heads 为五条文本命中的不同 head 数。mass60_union 为这些 head 各自按注意力从高到低累积到 60% 后，取 patch 并集占比。它衡量训练后匹配覆盖，不代表逐 epoch 的梯度使用率。跨组比较请优先用 texts=raw。

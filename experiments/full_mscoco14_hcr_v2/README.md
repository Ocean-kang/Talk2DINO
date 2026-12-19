# HCR-v2 · 全部 12 个 Head 的 Caption 检索与 Bootstrap

适用于 [Ocean-kang/Talk2DINO](https://github.com/Ocean-kang/Talk2DINO) 的 `9461f38`。解压到仓库根目录。仅新增 `experiments/full_mscoco14_hcr_v2/`，沿用仓库环境、数据集配置和预训练模型。无需安装 HCR-v1 实验脚本。仅加载自己信任的 PTH 文件。

## 复用之前的 HCR 结果

先将 ZIP 放到仓库根目录，在同一终端执行。

```bash
cd /mnt/sda/master/code/oymk/Talking2dino/Talk2DINO
unzip -n full_mscoco14_hcr_v2.zip -d .
conda activate /home/master/software/oymk/talk2dino
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 SEEDS=123
export HCR_DIR=outputs/full_mscoco14_hcr
export OUT_DIR=outputs/full_mscoco14_hcr_v2
RUN=experiments/full_mscoco14_hcr_v2/run.sh
bash "$RUN" test
bash "$RUN" check
bash "$RUN" all
```

`HCR_DIR` 应为旧实验根目录，下面应有以下文件。之前只导出的结果日志 ZIP 缺少大文件，无法直接用于训练。

- `work/train.pth`、`work/train_source.json`、`work/val.pth`
- `seed123/weights/teacher.pth`、`seed123/baseline_training.json`
- 可选的 `per_seed_results.csv` 用于自动对照旧结果。

`test` 只运行 CPU 检索单测。`check` 核对模型能否加载、epoch、seed、缓存元数据及 v1 训练签名。它不读完整训练张量，也不检查分割数据。签名包含 train.pth 的大小、纳秒级修改时间和 train_source.json 的摘要。移动缓存应保留时间戳。若签名不一致，先确认是否指向原始缓存和对应权重。

`all` 执行 check、mine、student、eval 和汇总。已有完整配对、最终权重或单项评测结果时跳过对应阶段。中途退出后可重跑 all。未完成的 Student 会重新从第 1 轮开始，阶段权重仅供分析。要有意重做实验，设置新的 OUT_DIR。不得指向 HCR_DIR 或其子目录。

## 分阶段运行

以下命令与 all 二选一。mine 和 student 拒绝覆盖已完成的同名结果。

```bash
bash "$RUN" mine
cat "$OUT_DIR/seed123/mining_summary.json"
bash "$RUN" student
PAMR=0 bash "$RUN" eval
PAMR=1 bash "$RUN" eval
bash "$RUN" summary
```

- `PAMR=0 bash "$RUN" all` 只评估不带 PAMR 的结果。默认对 VOC20、PC59、COCO-Stuff、ADE20K 各评两次。复用仓库中现有的 mmcv、mmseg、数据集路径和权重下载缓存。建议单卡运行，CUDA_VISIBLE_DEVICES 选择物理卡，DEVICE 保持 cuda:0。
- `BENCHMARKS="voc20 context59" PAMR=0 REEVAL=1 bash "$RUN" eval` 强制重算指定项。端口被占用可设置 MASTER_PORT。
- `bash "$RUN" analyze` 是额外的验证集激活分析，需要 val.pth 含 disentangled_self_attn。只有 avg_self_attn_out 时，正常训练和分割评测仍可运行。缺失验证集 head 时可在新 OUT_DIR 下使用 VAL_SOURCE=extract 准备包含 head 的验证集并重新训练。
- `SEEDS="123 456 789" bash "$RUN" all` 逐个执行，每个 seed 应具有对应 Teacher。保持各阶段环境变量一致。
- 检索显存不足可设置 QUERY_BATCH=128、GALLERY_BATCH=16384。Gallery 仍完整驻留 GPU。共享内存不足可设 WORKERS=0。默认分块 256 × 32768，WORKERS=8。

## 旧文件缺失时

如果旧版 work 下的训练和验证缓存及训练元数据齐全，只有 Teacher 或 baseline_training.json 缺失，在同一环境运行以下两条命令。Teacher 和 Student 均保存到新版输出目录。

```bash
bash "$RUN" teacher
bash "$RUN" all
```

如果旧版特征也缺失，先在一个新的输出目录准备缓存。需要 MSCOCO14 官方 annotations/captions_train2014.json 和 annotations/captions_val2014.json，以及提取视觉特征时用到的 train2014、val2014 图片。

```bash
export OUT_DIR=outputs/full_mscoco14_hcr_v2_fresh
export COCO_ROOT=data/coco2014
bash "$RUN" prepare
bash "$RUN" teacher
bash "$RUN" all
```

prepare 依次寻找 outputs/full_mscoco14_ecsd/work/raw_{train,val}.pth 和 outputs/coco2014_b14/{train,val}.pth。可设置 TRAIN_SOURCE、VAL_SOURCE 指定兼容的特征文件，值为 extract 时强制提取该 split 的视觉特征。使用 DINOv2 ViT-B/14 Reg 448 和 CLIP ViT-B/16。文本按图像 ID 和原句匹配，缺失部分调用仓库提取脚本。请确认旧特征使用相同模型。新训练的 Teacher 沿用原训练循环到第 100 轮，不额外训练 150 轮基线。

## 方法与核查

- 全量 train 的 82,783 张图乘 12 得 993,396 个查询。每个 head 在同一份 414,113 条原始训练 Caption 库中独立取余弦 Top-1，同图、跨图、重复命中都允许。Top-2 只用于 margin。并列时具体 ID 可能随硬件和分块变化。
- 复用 v1 的 Bank、Pairs、投影、精确分块搜索和评测适配逻辑。每次 mine 从当前 Teacher 重投影一次已有 CLIP 特征，避免误用旧 gallery，不保存额外的 768 维特征副本。pairs.pth 的 raw 字段只用于审计，Student 仅读取 pseudo 中的图像行、head 下标和 caption 行，使用原始 768 维视觉特征和 512 维文本特征。
- 复用 configs/vitb_mlp_infonce.yaml、src.model.ProjectionLayer、src.train_util.do_train 和原始双向 InfoNCE。重新随机初始化 Student，Adam，学习率 1e-4，batch 128，50 轮共 388,050 步。Teacher 训练预算单独计算。无阈值、重加权、去重、动态换头或额外原始正样本。
- 检索后应看到 total=993396、raw_training_pairs=0、head_counts 的 12 项均为 82783。与之前相同的 seed 123 和 Teacher 下，预计 activated=238558、unused=754838。原始配对重复选择同一 head 时只标记一次。若这两个数不匹配，先核对 Teacher 和特征来源。
- groups 下分 all、activated、unused。reverse_consistency 衡量检索文本回到当前图后能否选回该 head。original_caption_recovery_rate 只统计已激活 head 是否命中原先分配给它的任意一条同图标注。caption_id_diversity 是每图不同标注 ID 数除以 12 的平均，mean_pairwise_clip_cosine 统计图内文本之间的平均余弦。分配覆盖率由构造保证，语义质量需独立评测。

## 输出

所有实验结果写入 OUT_DIR，默认 outputs/full_mscoco14_hcr_v2。实验脚本禁用 Python 字节码写入。第三方预训练模型仍使用原有下载缓存。

| 文件 | 内容 |
| --- | --- |
| logs/ | 各阶段日志 |
| seed123/mining_summary.json、retrieval_audit.csv | 分组统计和最多 500 条抽样，head 从 0 开始 |
| seed123/pairs.pth | 全量索引、原始诊断配对、检索得分、margin、反向一致性和来源信息 |
| seed123/weights/hcr_v2_e10.pth 至 hcr_v2_e40.pth | 每 10 轮保存的中间权重 |
| seed123/weights/hcr_v2.pth、hcr_v2_training.json（位于 seed123 下） | 最终 50 轮权重、训练及验证损失 |
| seed123/segmentation/hcr_v2/pamr0 或 pamr1 | 每个数据集的结果 |
| seed123/teacher_head_eval.json、hcr_v2_head_eval.json | 可选的验证集自然激活统计 |
| per_seed_results.csv、segmentation_mean_std.csv、training_budget.csv | 新版逐项分数、均值与样本标准差、本目录实际训练阶段的预算 |
| comparison.csv | 按 seed、PAMR 和数据集对照旧 Teacher、Baseline、HCR-v1，差值为 v2 减旧分数。缺项留空，四项齐全时计算 avg4 |

本包只实现主实验。CPU 合成缓存测试覆盖检索、仓库训练循环、100+50 轮存档、复用旧目录和验证集激活。真实 COCO 特征提取、GPU 全量训练与 mmseg 评测需在实验服务器执行。

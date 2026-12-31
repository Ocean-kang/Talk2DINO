# Talk2DINO · Full MSCOCO14 Raw 与 Rich-Diversity

## 研究问题

对同一批 train2014 图片，仅替换训练描述，检验 30K 的相对收益能否在全量延续。主要指标为每个 seed 的四项 mIoU 等权平均 Avg4，先计算同 seed 的 Rich − Raw，再跨 seed 报告均值和样本标准差。每个数据集也单独汇报，单位为 mIoU 百分点。三次同向有助于判断稳定性，不能单凭三次结果宣称统计显著。

| 组 | 每图描述 | 图片 | 每轮训练行数 |
| --- | --- | ---: | ---: |
| Raw | 原顺序前五条 | 82,783 | 413,915 |
| Rich | 完整五条 rich_diversity_captions | 82,783 | 413,915 |

沿用 experiments/subset30k_scale_sensitivity 的训练口径。按 image_id 排序后用 Python Random(2026) 打乱一次，两组共享图片顺序、图像特征、样本槽位、验证 PTH 和配对种子。每个模型独立初始化。仅训练 projector。DINOv2 ViT-B/14-reg 448，CLIP ViT-B/16，原版双向 InfoNCE，Adam，batch 128，lr 1e-4，100 epochs，取最后一轮。原版 linear、warmup=0 实际为恒定学习率，Adam 分支不使用传入的 weight_decay。未改变原始 CLIP 长文本截断行为。

本实现把冻结特征压成共享张量。CaptionRows 按每条 caption 取回图像的 12×768 head 和 512 维文本，等价于顺序展开五条 annotation。显式设置初始化和 do_train 两处 seed。复用仓库的 dino_extraction_v2.py、text_features_extraction.py、src.model.ProjectionLayer、src.train_util.do_train 和 experiments/full_mscoco14_hcr/eval_adapter.py。最后一个文件仅重定向原评测器的权重与结果路径。无需运行 HCR 或 30K 实验。

## 放置与运行

在已能运行原版 Talk2DINO 分割评测的 Linux 环境，将 ZIP 放到仓库根目录。包内已经含 experiments/，从根目录解压。

```bash
cd ~/code/oymk/Talking2dino/Talk2DINO
unzip -n full_mscoco14_rich_diversity.zip -d .
conda activate /home/master/software/oymk/talk2dino
E=experiments/full_mscoco14_rich_diversity
export DATA_ROOT=/home/master/code/oymk/ConsensusAlign/data/coco2014_full
export CUDA_VISIBLE_DEVICES=0
python -B "$E/smoke.py"
python -Bu "$E/run.py" check
SEEDS=123 python -Bu "$E/run.py" all
SEEDS="123 456 789" python -Bu "$E/run.py" all
```

smoke.py 只做合成数据 CPU 测试。check 校验 JSON、训练图像路径、数目及依赖文件，记录验证缓存路径与哈希。prepare 进一步检查验证特征、ID 对应关系及训练验证集是否重叠。all 依次运行 prepare、train、heads、eval 和 summary。也能以同名参数单独运行各阶段。仅运行 summary 时只需已保存的权重与评测结果。检查输出目录后，再提交正式长任务。

## 输入

- 默认读取 DATA_ROOT/full.json 和 DATA_ROOT/train2014/COCO_train2014_000000000009.jpg 这类文件。未指定 DATA_ROOT 且服务器默认路径下没有 full.json 时尝试仓库 data/coco2014_full。可用 JSON_PATH 单独指定 JSON。
- JSON 推荐为记录数组，每条包括整数 image_id、字符串数组 raw_captions、字符串数组 rich_diversity_captions。兼容 data、images、records、items、samples 或 results 下的记录数组。缺图、重复 ID、空描述、Raw 少于五条、Rich 不等于五条均停止，额外 Raw 仅计数。原始文件始终只读。重复描述会记录，保留样本。
- 使用 30K 的同一份 Raw 验证缓存，含 images[].avg_self_attn_out [768]、annotations[].ann_feats [512] 以及关联 ID。自动依次查找 outputs/full_mscoco14_ecsd/work/raw_val.pth、outputs/coco2014_b14/val.pth、outputs/subset10k_scale_sensitivity/work/val_shared.pth、outputs/full_mscoco14_hcr/work/val.pth。多份缓存同时存在时，请核对 check 打印的文件，必要时在首次 check 前 export VAL_FEATURES=/实际路径/val.pth。仅使用可信的本地 PTH。
- 如已确认全量 DINO 缓存同为 ViT-B/14-reg 448，可在首次 check 前 export TRAIN_SOURCE=outputs/full_mscoco14_ecsd/work/raw_train.pth。校验全量 ID 集合并按 ID 重排，仅复用图像特征，两组文本仍从 full.json 重新提取。维度不能证明预处理一致，默认重新提取一次。提取显存紧张可设置 DINO_BATCH=8 或 CLIP_BATCH=128，默认 16 和 256。
- 如保留旧 30K JSON，可在 check 和 all 前 export SUBSET30_JSON=data/coco2014_subset_300k/subset_30k.json。audit.json 的 subset_overlap 给出 ID 交集和两组五条文本完全一致的图片数。若 Rich 已重新生成，30K 和 Full 的差异可能同时来自文本变化与规模变化。即使完全重合，固定 epoch 也意味着 Full 优化步数更多。

## 运行管理

默认 SEEDS="123 456 789"，ARMS="raw rich"，PAMR=0，MASTER_PORT=29637。PAMR=both python -Bu "$E/run.py" eval 可补充两种模式，已完成的评测会跳过。摘要只汇总本次请求的 seeds 和 PAMR 模式。默认四个 benchmark 为 voc20、context59、coco_stuff、ade20k，可用 BENCHMARKS=voc20 调试。单项测试不会生成虚假的 Avg4。

所有结果写到 outputs/full_mscoco14_rich_diversity/。可设置 OUT_DIR=outputs/其他实验名。不要同时启动多个进程写同一目录。重复 all 时复用已完成的特征和权重，重新统计 head，按权重摘要检查已有分割结果。训练中断后从未完成的模型起跑，无 epoch 内续训。更换 JSON、验证缓存、TRAIN_SOURCE、训练配置、模型代码或图像内容后使用新 OUT_DIR。不要手工混放不同运行的缓存。原始图像内容没有逐张哈希。需保留充足内存用于加载和压缩整份 PTH，建议预留至少 15 GB 磁盘，模型下载与分割数据另计。

| 相对路径 | 用途 |
| --- | --- |
| audit.json、protocol.json、image_ids.json | 异常计数、输入来源和样本顺序 |
| cache/ | 共享 DINO、两组文本和验证集张量 |
| checkpoints/{raw,rich}/ | 每个 seed 的原版 state_dict 及逐轮 loss |
| logs/、segmentation/ | 提取日志、各 benchmark 的评测日志和结果 |
| summary/paired.csv | 配对样本数、均值、样本标准差和差值。单 seed 标准差留空 |
| summary/per_seed.csv | 每个 seed 的原始 mIoU、Avg4 和差值 |
| cisd.json | 每图五句 CLIP 特征十对余弦相似度均值的补数，再跨图平均 |
| summary/heads.csv | 每个权重对两种 caption 的平均不同 head 数、匹配余弦和各 head 次数 |

## 如何判断机制

固定权重、替换输入描述，观察描述本身是否触发更多 head。固定输入描述、替换权重，观察训练结果是否改变选择行为。每图 5 条文本各选一个最高分 head，所以不同 head 数的范围是 1 到 5。这里测量训练集上的最终权重行为，不能解释为训练期间累计使用的 head 数，也不能代替独立 OVSS 评测。

若 CISD 和不同 head 数增加但 Avg4 持平或下降，说明这些代理指标的变化不足以证明分割提升。若 Avg4 提升集中于个别数据集，逐项报告并检查 seed 方向。要进一步隔离描述长度、细节量或幻觉的影响，需增加相应对照，本次主实验只检验整套 caption 替换效果。

## 验证边界

打包前用合成输入运行过 CPU 原版训练和验证、head 索引比对、缺失结果汇总、全量计数，以及模拟分割指标的评测适配器和续跑测试。未读取用户服务器数据，未执行真实特征提取、GPU 训练或分割。

# SHA-Talk2DINO · Full MSCOCO 2014

面向 Ocean-kang/Talk2DINO 的独立实验，核对版本为 main 的 9461f3846a4739738212d04f20f2005fc00e4914。只新增 experiments/full_mscoco14_sha/。所有实验缓存、日志、权重、CSV 和可视化都在 outputs/full_mscoco14_sha/<TAG>/{full,smoke}/。预训练模型沿用 Torch Hub 和 CLIP 的标准下载缓存。请用 run.sh 启动，运行期间不要并发写入同一 TAG。

## 1. 安装与准备

将 ZIP 置于仓库根目录的上一级，在仓库根目录执行。使用已有的 Talk2DINO 环境，需有仓库的 Caption_Head_Visualization、head_spatial_coverage、dcs_sampling 和 full_mscoco14_ecsd。无需安装此前的 HISD 或 MultiViewSeg 补丁。

```bash
cd ~/code/oymk/Talking2dino/Talk2DINO
conda activate /home/master/software/oymk/talk2dino
unzip -n ../full_mscoco14_sha.zip -d .
export CUDA_VISIBLE_DEVICES=1 DEVICE=cuda:0
export COCO_ROOT=data/coco2014
export SEEDS=123 PAMR=0
export ARMS="raw transfer"
S=experiments/full_mscoco14_sha/run.sh
bash "$S" check
```

COCO_ROOT 下应有 train2014/、val2014/ 及 annotations/captions_train2014.json、annotations/captions_val2014.json。可用 TRAIN_ANN、VAL_ANN 指定标注路径。原图沿用标准 COCO 文件名。正式运行核验 82,783 和 40,504 张图。每图按官方 annotation ID 升序选前五条。所有组的图文记录顺序相同。分割数据沿用仓库原配置。

默认只读 outputs/full_mscoco14_ecsd/work/raw_train.pth 与 raw_val.pth。可显式指定 RAW_TRAIN、RAW_VAL。只使用可信的 ViT-B/14-reg 448 与 CLIP ViT-B/16 缓存，脚本核对 Caption、ID 和维度，无法依靠张量识别权重版本。即使有训练缓存，也要从原图获取 Key。旧训练集仅复用 ann_feats，旧验证集复用 ann_feats 和 avg_self_attn_out。没有缓存时分别自动计算。若旧 Caption 顺序或内容不一致，可指定 RAW_TRAIN=none RAW_VAL=none 从头编码，已有输入记录时换新 TAG。CLIP_CACHE 可选，默认使用 CLIP 自带缓存。DINOV2_REPO 可设为本地含 hubconf.py 的 DINOv2 目录，用于特征与诊断阶段。分割继续沿用原仓库的 Torch Hub 加载。

## 2. 建议先检查，再正式运行

```bash
# 独立 smoke 目录。最多 128 张训练图、64 张验证图、8 张诊断图，1 epoch。
bash "$S" smoke
# 可选，用 smoke 权重检查 MMSeg 和 VOC20 的数据路径。
SMOKE=1 BENCHMARKS=voc20 bash "$S" seg

# 正式 A0、A1
bash "$S" all
```

all 依次执行 check、diagnose、prepare、train、seg、head、summary。也可分别执行，下面的命令与 all 二选一。check 检查基本路径、训练模块、数值公式及所选评测 YAML，实际标注、权重及 MMSeg 环境分别在对应阶段加载。

```bash
bash "$S" diagnose
bash "$S" prepare
bash "$S" train
bash "$S" seg
bash "$S" head
bash "$S" summary
```

- diagnose 默认在 val2014 按已有覆盖率脚本用 seed 123 选 500 张。可设置 DIAG_IMAGES=50、VIS_IMAGES=8。改变采样数或来源用新 TAG。指向相同文件且已完成的诊断会复用。
- prepare 每 512 图一个分片。A0 和 A1 同次前向，所有组、K 和种子共享。中断后重跑原命令。仅保存聚合后的特征、文本和熵，不保存 1024 × 1024 的矩阵。请预留至少约 12 GiB 输出空间及足够主存，训练和读取全量旧 PTH 时建议至少 32 GiB 可用内存。首次运行还需预训练模型的缓存空间。
- train 默认按仓库 configs/vitb_mlp_infonce.yaml 训练 100 epochs，batch 128，Adam，学习率 1e-4。EPOCHS 可统一覆盖。完成组会跳过，未完成组重跑会从该组初始状态重新训练。改变输入、模型版本或训练配置时先 export TAG=trial2，再从 check 开始。TAG 允许字母、数字、下划线及短横线。
- seg 单卡逐组使用原 DCS 入口和原生评测配置。默认 BENCHMARKS="voc20 context59 coco_stuff ade20k"，PAMR=0。若端口被占用，可改 MASTER_PORT=29618。成功的评测自动跳过。项目既有 weights/ 不需要放置任何实验权重。
- head 使用 diagnose 中同一批图的原始 12 头，对每组训练好的 projector 计算五条 Caption 匹配的不同物理 Head 数、top1 和 margin。该统计衡量统一候选上的匹配行为，不能当作 K 头训练过程的选择次数。
- summary 只汇总当前指定的 ARMS、SEEDS、BENCHMARKS、K 和 PAMR。缺一项分割结果会报错，防止对不完整集合取均值。只跑 train 或 head 可以直接查看各组 losses.csv 或 head/summary.json。
- 显存不足时将 DINO_BATCH_SIZE=8 降为 4 或 2。CLIP_BATCH_SIZE 默认 256。共享内存不足时可显式设 LOADER_WORKERS=0，默认沿用原训练函数的 8 个进程。自定义变量请使用 export 或与 bash 命令同行。

## 3. 分组与消融

| 组 | ARMS 名称 | 训练 Head | 候选 |
|---|---|---|---|
| A0 | raw | aP/N | 全部 12 |
| A1 | transfer | (aW)P/N | 全部 12 |
| A2 | selection | aP/N | 最低熵 K |
| A3 | sha_full | (aW)P/N | 最低熵 K |
| A4 | random | aP/N | 每图固定随机 K |

对 DINOv2 末层剔除 CLS 与 4 个 register 后，在每个头内计算 W = softmax(K_patch K_patch^T / 8)。N = 1024，a 是原始 CLS 对 patch 的 softmax，P 是 x_norm_patchtokens。保留原版 mean 缩放。熵分数为 -sum(W log2 W)/N²，低分优先，平局按原始编号。选中后按原始 Head 顺序送给 max_score。随机组以 image_id + 123 为固定种子，与训练 seed 独立。A3 为适配 Talk2DINO 的 SHA，保留各头供文本逐条选取。没有跨头求和、中间层融合或推理改动。

```bash
# 完成默认实验后，补齐 A2 至 A4，并汇总五组
export SEEDS=123 K=7 ARMS="raw transfer selection sha_full random"
bash "$S" all

# 若只对默认两组做三个种子
export ARMS="raw transfer" SEEDS="123 456 789"
bash "$S" all

# 可选，改变 K 时复用先前分片和不依赖 K 的两组
export ARMS="raw transfer selection sha_full random" SEEDS=123
for k in 5 7 9; do K="$k" bash "$S" all; done

# 可选，沿用当前组和种子打开 PAMR，需保证对应 K 已训练
PAMR=1 bash "$S" seg
PAMR=1 bash "$S" summary
```

K=12 时 A2 与 A0、A3 与 A1 数值等价，主要用作一致性检查。优先比较 A1 对 A0，其次比较 A2 对 A4、A3 对 A1 和 A2。

## 4. 输出解读

默认根目录为 outputs/full_mscoco14_sha/default/full/。smoke 权重仅供连通性测试。

| 相对路径 | 内容 |
|---|---|
| diagnostics/summary.json | 平均特征变化、W 对角线均值、覆盖率与重叠 |
| diagnostics/per_image.csv、per_head.csv | 原始及传播后的空间统计、每头熵及独占面积 |
| diagnostics/visualization/ | 同色阶下 Raw 和 SHA 每头对照，H00 到 H11 |
| features/inputs.json、ready.json | 输入来源与已完成分片清单 |
| runs/<arm>/seed_<seed>/ | model.pth、losses.csv、run.json 及 head/ 和 seg/ |
| summary/pamr_0_k7/ | per_seed.csv、aggregate.csv、paired_delta.csv、head.csv 和选择记录 |
| logs/ | 按阶段追加的日志 |

空间统计在 448 中心裁剪视野的 32 × 32 网格计算。每头取 Top 20% 即 205 个 patch，union 为各头并集，mean_iou 为 66 对头的平均 IoU，exclusive 为仅被一个头覆盖的面积占比。shift 是 1 减去 Raw 与 SHA 同编号特征余弦，diagonal 是 W 的平均自注意权重。mIoU 沿用原版百分制，avg 等权平均当前选中的数据集，paired_delta 以百分点报告同 seed 差值。空间覆盖率本身不代表语义正确率。

## 5. 验证范围

已用真实预训练 DINOv2 和合成图片在 CPU 检查 Raw 特征、诊断、五组单轮训练和 head 分析，并验证真实 CLIP 无旧缓存路径。受执行环境限制，训练测试设置 LOADER_WORKERS=0。评测脚本用模拟结果检查参数、四数据集配置、PAMR 和配对差值。未在完整 COCO、GPU 和实际 MMSeg 分割数据上运行。

参考 [DIH-CLIP，ICCV 2025](https://github.com/duan-song/DiH-CLIP) 与 [Ocean-kang/Talk2DINO](https://github.com/Ocean-kang/Talk2DINO)。

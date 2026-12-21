# HCR-v3 · Full MSCOCO14

从 Ocean-kang/Talk2DINO 仓库根目录执行。依赖仓库已有 experiments/full_mscoco14_hcr_v2 和 local_cocu。只读取可信的模型和 PTH。使用原 Talk2DINO 环境。需保留 HCR-v1 的 work/train.pth、work/train_source.json、work/val.pth 及每个 seed 的 weights/teacher.pth 和 baseline_training.json。Teacher 必须对应同一缓存和种子，100 epochs。复制缓存时保留时间戳。

```bash
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 SEEDS=123 PAMR=0
export HCR_DIR=outputs/full_mscoco14_hcr
RUN=experiments/full_mscoco14_hcr_v3/run.sh
bash "$RUN" test
bash "$RUN" check
bash "$RUN" all
```

默认依次运行 dino_k50、dino_k200、random_k50。单组用 ARMS=dino_k50 bash "$RUN" all。支持 ARMS="dino_k10 dino_k100" 和 SEEDS="123 456 789"。默认从 data/coco2014 读取 annotations/captions_train2014.json 和 train2014，可设 COCO_ROOT。复用 Local-CoCu 的 DINOv2 ViT-B/14 Reg 224 CLS 提取器，需可用的 torch.hub 模型，使用第一张可见 CUDA 卡。已有完整的 image_id 到 768 维向量字典可 export CLS_FILE=outputs/local_cocu/dino_cls/dino_cls.pt。缺图时修复数据并用新 RUN_DIR 重新提取。原 HCR 的 448 Head 特征不变。

也可以依次运行 cls、mine、student、eval、summary。check 只检查 HCR 输入与 Teacher，不检查分割数据或 CLS。随机组无需 CLS。all 可重跑，复用已完成的阶段，训练中断会从头重训该 Student。重新实验选新 RUN_DIR=outputs/hcr_v3_new。显存不足可设 IMAGE_BATCH=128 LOCAL_BATCH=8。不要并发写同一目录。PAMR="0 1" bash "$RUN" eval 可补评。可选 V2_DIR 指向已有全局检索汇总目录。

图像余弦近邻或按种子无放回随机采样，均排除自身。按实际标注数量拼接候选，每个 Head 独立 Top-1，可重复，无过滤。全量每轮 993396 对，Student 从头训练 50 轮。复用 v2 的投影、配对校验、诊断、训练和评测。默认共享 Top200 索引，取前 K。输出位于 outputs/full_mscoco14_hcr_v3/<arm>/seed123。保留 v2 内部文件名 weights/hcr_v2.pth、segmentation/hcr_v2，按上层 arm 区分。mining_summary.json 中 gallery 是完整文本特征库大小，neighborhood.json 的 mean_candidates 才是实际平均候选数。cross_image_ratio 应为 1，原图恢复率为 0。retrieval_audit.csv 可抽查匹配。根目录 summary.csv 按组、种子、PAMR 汇总四项分割成绩，缺项不算平均，自动读取已有 HCR 和 HCR-v2 的 per_seed_results.csv。

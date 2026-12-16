# DGSD-Diversity (v1)

Dual-Gallery Semantic Diversification for Open-Vocabulary Semantic Segmentation.
仅新增 `experiments/dgsd_diversity`，不修改原始训练、模型、损失、分割代码，不向 GitHub 写入任何内容。所有实验数据、权重、日志、临时文件和结果在 `outputs/dgsd_diversity/<run>/`。依赖模型本身的 torch hub / CLIP / spaCy 下载缓存仍使用环境默认缓存。

## 1. Setup

在 Talk2DINO 根目录，使用原有 conda 环境。需要原有 `experiments/5k_ecsd/ecsd_core.py`、`experiments/cocu_imagelevel_compare/build_curated_concepts.py`、`experiments/Caption_Head_Visualization/{core,vision,data,run}.py`、`experiments/subset5k_caption_diversity/cross_head_eval.py`、`experiments/full_mscoco14_ecsd/train_seeded.py`。以上接口已按 GitHub main 的现有代码核对。

```bash
conda activate talk2dino
# 先检查依赖；若缺失则安装。建议在既有环境的副本中安装，避免破坏 mmcv/PyTorch。
python -c 'import torch, clip, spacy, faiss; print(torch.cuda.is_available())'
# 若缺失，适用于 Python 3.9–3.11 / NumPy 1.x 的示例：
python -m pip install 'numpy<2' 'spacy>=3.7,<3.8' 'faiss-cpu==1.8.0.post1'
python -m spacy download en_core_web_sm
python -B experiments/dgsd_diversity/test_pipeline.py
```

spaCy 小型英语依存分析器不是生成式 LLM。Faiss 为 CPU 检索；视觉/文本编码在 CUDA 上。`HUB_SOURCE=local DINO_REPO=/path/to/dinov2` 可使用本地 DINOv2 仓库，仍需要对应 ViT-B/14-reg 权重。

## 2. Configure once per terminal

```bash
export CUDA_VISIBLE_DEVICES=0
export TRAIN_JSON=data/coco2014/annotations/captions_train2014.json
export VAL_JSON=data/coco2014/annotations/captions_val2014.json
export TRAIN_ROOT=data/coco2014
export VAL_ROOT=data/coco2014
export TEACHER=weights/vitb_mlp_infonce_official_coco.pth  # 示例：必须替换成你确认只用 raw captions 训练的权重
export VAL_FEATURES=outputs/full_mscoco14_ecsd/work/raw_val.pth # existing raw validation COCO PTH with avg_self_attn_out & ann_feats
export OUT_ROOT=outputs/dgsd_diversity/5k_fullbank
export SIZE=5000 BANK_SCOPE=full DATA_SEED=123
export ARMS='raw dgsd' SEEDS='123' HEAD_SEED=123 PAMR=0
# optional: reproduce exact old subset IDs instead of random nested target
# export SUBSET=data/coco2014_subset_50k/5k_rich_diversity.json
# export ARMS='raw dgsd rich_diversity'  # only if subset JSON contains rich_diversity_captions for every selected image
```

`TRAIN_ROOT` must resolve all full train images when `BANK_SCOPE=full`. `VAL_ROOT` must resolve the official COCO val JPGs. `SIZE=0` uses all target images. `SUBSET` accepts array of image IDs or records with image_id/id, raw_captions, optional rich_diversity_captions. The raw captions must match official source strings (whitespace at the edges ignored); if there are 6 captions, select first five by annotation ID unless the supplied subset specifies another valid five. No val captions enter the galleries. Raw val annotations are used only for head comparison/val dataset, not optimization. The teacher's training provenance must be verified by the user: the script logs path and SHA256, but cannot establish what data the teacher was trained on.

## 3. Run

```bash
S=experiments/dgsd_diversity/scripts/run.sh
bash "$S" prepare
bash "$S" text
bash "$S" visual
bash "$S" index
bash "$S" discover
bash "$S" features
bash "$S" train
bash "$S" eval
bash "$S" head
bash "$S" summary
```

`preprocess` = prepare → text → visual → index → discover → features. `all` runs everything. Run each stage separately for the first time. Stages 1–5 write success markers only after completion; re-running a stage invalidates later gallery markers. Use **a new OUT_ROOT** when changing gallery settings, teacher, inputs or size, or explicitly regenerate all downstream features/checkpoints/evals. `OVERWRITE=1` permits training overwrite. Do not run two processes sharing one OUT_ROOT. No automatic resume of partially built arrays; rerun the failed stage. Train needs an existing raw validation PTH; it checks common paths if VAL_FEATURES unset, otherwise fails clearly.

Quick gallery smoke test:

```bash
OUT_ROOT=outputs/dgsd_diversity/smoke100 SIZE=100 BANK_SCOPE=target \
  VISION_BATCH=2 MIN_FREQ=1 bash "$S" preprocess
```

If SUBSET set, first 100 in that subset are used. Test with same `OUT_ROOT`, `SIZE`, `BANK_SCOPE` for later stages. Inspect summary and evidence before training. If no labels survive, inspect teacher/feature settings before adjusting thresholds. A 100-image smoke test is not a meaningful mIoU experiment.

For more seeds or ablations (same data, teacher, gallery, val):

```bash
export ARMS='raw text visual dgsd' SEEDS='123 456 789'
bash "$S" features
# for already trained arms avoid duplicate training; e.g. ARMS='text visual' SEEDS='123' bash "$S" train
bash "$S" train # if checkpoints already exist, use separate invocations for missing ones or OVERWRITE=1
PAMR=both bash "$S" eval
HEAD_SEED=123 bash "$S" head
bash "$S" summary
```

`text` = only image retrieval candidates and local teacher verification; `visual` = only regional retrieval candidates and local teacher verification; `dgsd` = union. Path-specific candidate competition and ranking are independently computed, but the two ablations still share teacher/verification design. `rich_diversity` is optional external reference and is never used in gallery creation. Its weight can be evaluated with all shared held-out raw/DGSD captions; no held-out rich captions are invented. `PAMR=0|1|both`, `BENCHMARKS='voc20 context59 coco_stuff ade20k'`, `MASTER_PORT=29617`.

## 4. Implementation decisions

| Stage | Implementation |
|---|---|
| Text gallery | COCO raw noun chunks, canonical nouns and bound adjective+noun phrases, frequency by distinct images, per-caption provenance; preserves ECSD semantic role/source phrases including action/relation. Reuses CoCu exact phrase normalization, ECSD role/coverage helpers, CLIP ViT-B/16. No external concept vocabulary needed. |
| Visual gallery | Reuses DINO head extractor transforms, QKV hook and original pooling. DINO CLS for image retrieval; 12 top-attention regions from 448 center crop, attention-weighted normalized region vectors; 12 original pooled heads saved for training. Patch tokens computed in memory, not cached in full. Top-patch masks packed to 128 bytes per head. Full attention maps saved for the 50 val images only. |
| Bootstrap | Frozen raw projector; labels against each image's own raw concepts, minimum of original-head cosine and localized-region cosine; same-role margin. Separate noun/attribute/scene label competition; label margin with only one candidate has no competing negative, so still weak pseudo-label. |
| Discovery | Faiss cosine nearest images (CLS) and labeled regions; source-image self exclusion, distinct-image votes. Exact flat index for <20k rows, IVF approximate for larger bank, explicit nprobe. |
| Verification | Minimum of original-head/region cosine, margin among candidate concepts of same type, votes and exact/canonical lexical novelty. Cannot fully identify synonyms or verify semantic truth. The teacher and region labels are correlated, not independent oracle evidence. |
| Composition | Preserve raw C1 and raw C4. C2, C3, C5 choose verified matching role where available, otherwise choose remaining raw sentences with ECSD lexical coverage. At most 2 new captions by default, one verified phrase each. No invented actions/relations. No generated attribute binding by default; optional conservative `ALLOW_ATTRIBUTES=1` compares joint phrase with noun and competing same-noun attributes in the same region and requires visual neighbors. No spatial inference beyond raw in v1. |
| Training | Same DINO head pooling, CLIP extraction script, original 100e MLP/InfoNCE and seed wrapper. Raw and variants have exactly 5 captions and identical image features, with a new projector trained from scratch. Teacher only offline. |
| Segmentation | Original evaluator, with PAMR switch. An isolated runtime cwd under outputs holds temporary weight links and original evaluator's relative segmentation_results, no experiment output in root weights/ or experiments/. |
| Head | Reuses compute_matches, load_projector, entropy, patch_union_coverage and CSV helper. Fixed 50 COCO val images, cross weight × caption arm; unique top1 head count max 5, coverage /12, entropy, cosine/margin, patch-union top 10%. |

Threshold defaults (heuristics, not calibrated results): `LABEL_SIM=.18 LABEL_MARGIN=.015 VERIFY_SIM=.20 VERIFY_MARGIN=.015 NEIGHBOR_SIM=.55 MIN_TEXT_VOTES=2 MIN_VISUAL_VOTES=2 IMAGE_K=20 REGION_K=20 PATCH_FRACTION=.15 MAX_NEW=2 MIN_FREQ=3 NPROBE=32`. Adjust on a small training-only audit or separate calibration split, not benchmark eval. DGS-D supports **discovery of missing mentions**, not concepts outside the training corpus vocabulary. Novelty is lexical/canonical, not a guarantee of unseen semantics. Region masks can contain disconnected patches, not supervised object masks. Cropping may remove edge objects. The current implementation is deliberately conservative about attributes and relations.

## 5. Scale fairness

Default `BANK_SCOPE=full` uses entire raw MSCOCO14 training pool to enrich 5k target. This is an **external training-gallery setting**, not a strict 5k data-budget comparison. For strictly same data scope use `BANK_SCOPE=target` and a raw teacher trained only on those same target images; compare raw, text, visual, DGSD, optionally rich on identical target IDs. For scaling, vary SIZE (1000/5000/10000/30000/0) with fixed DATA_SEED (nested random target sets if no SUBSET), separate OUT_ROOT for each scale. Full-bank runs recompute bank per run for isolation (no automatic sharing of cache). Full-scale approximate indexing is CPU/memory intensive; first verify 100 or 5000 targets. Full 82,783 image bank stores approx 3GB original head arrays, 1.5GB region arrays, 0.13GB packed masks plus CLS/avg, gallery index, metadata and features. Training features duplicate per arm. Disk needs vary with number of labels; allow ample space (tens of GB for full scale). 

## 6. Output structure

```
outputs/dgsd_diversity/<run>/
  bank.json, target.json, head_val.json, protocol.json
  configs/  status/  logs/
  text/concepts.json, image_facts.json, features.pt, summary.json
  visual/bank/{ids.json,cls.npy,heads.npy,regions.npy,avg.npy,masks.npy}
  visual/head_val/{... , attention.npy}
  visual/{labels.npy,labeled_regions.npy,image.index,region.index,summary.json}
  captions/{target.json,head_val.json,*_evidence.jsonl,*_summary.json}
  features/{raw,dgsd,text,visual,...}_{target,head_val}.pth
  checkpoints/<arm>/seed123.pth
  segmentation/pamr0/<arm>/seed123/<benchmark>/segmentation_results.json
  head_analysis/seed_123/{cross_evaluation_summary.csv,per_image_metrics.csv,per_caption_matches.csv,head_usage_distribution.csv,*.png,protocol.json}
  summary/{per_seed.csv,mean_std.csv}
  runtime/{weights,segmentation_results,src,data,configs}
```

Read `captions/target_summary.json` first. High gallery acceptance is not automatically good. Sample evidence records and manually check discovered phrases against images (crop view), count correct/incorrect/uncertain, then evaluate mIoU and head metrics. Same raw query column isolates weight effect; same raw weight row isolates caption effect. Head utilization is not proof of improved semantic segmentation. Head matching is measured on frozen DINO maps, not learned changes to the underlying maps.

## 7. Verification status

Python compilation, Bash syntax and four CPU synthetic tests (bootstrap, self-exclusion/distinct-source votes, raw fallback, rejection) passed. No GPU, official COCO images/weights, spaCy English model, Faiss index build, actual training or mmseg evaluation were run in the packaging environment. Actual GPU smoke is necessary, especially for local dependencies/teacher provenance and evaluation config paths. No performance result is claimed.

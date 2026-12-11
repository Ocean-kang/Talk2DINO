#!/usr/bin/env python3
"""Score freshly retrieved CoCu concepts against their own COCO image using CLIP."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cocu", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--audit-csv", required=True)
    p.add_argument("--summary-csv", required=True)
    p.add_argument("--thresholds", nargs="+", type=float, required=True)
    p.add_argument("--audit-images", type=int, default=100)
    p.add_argument("--audit-topk", type=int, default=5)
    p.add_argument("--audit-seed", type=int, default=42)
    args = p.parse_args()

    cocu_path = Path(args.cocu)
    cache_dir = Path(args.cache_dir)
    image_cache_path = cache_dir / "clip_vitb16_image_features.pt"
    concept_cache_path = cache_dir / "clip_vitb16_concept_features.pt"
    for path in (cocu_path, image_cache_path, concept_cache_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    cocu = read_json(cocu_path)
    if cocu.get("meta", {}).get("backend") != "clip":
        raise ValueError("Expected fresh CoCu output generated with backend=clip.")
    if cocu.get("meta", {}).get("include_self") is not False:
        raise ValueError("This experiment expects CoCu --exclude-self retrieval.")

    image_cache = torch_load(image_cache_path)
    concept_cache = torch_load(concept_cache_path)
    image_meta = image_cache.get("meta", {})
    concept_meta = concept_cache.get("meta", {})
    if image_meta.get("backend") != "clip" or concept_meta.get("backend") != "clip":
        raise ValueError("CLIP feature caches do not match the expected backend.")

    image_ids = [int(x) for x in image_meta.get("image_ids", [])]
    concepts = [str(x) for x in concept_meta.get("concepts", [])]
    image_features = F.normalize(image_cache["features"].float(), dim=-1)
    concept_features = F.normalize(concept_cache["features"].float(), dim=-1)
    if image_features.shape[0] != len(image_ids):
        raise ValueError("Image feature count does not match cached image_ids.")
    if concept_features.shape[0] != len(concepts):
        raise ValueError("Concept feature count does not match cached concepts.")
    if not torch.isfinite(image_features).all() or not torch.isfinite(concept_features).all():
        raise ValueError("Non-finite CLIP feature found.")

    image_index = {image_id: i for i, image_id in enumerate(image_ids)}
    concept_index = {concept: i for i, concept in enumerate(concepts)}
    rows = cocu.get("images", [])
    cocu_ids = [int(x["image_id"]) for x in rows]
    if set(cocu_ids) != set(image_ids) or len(cocu_ids) != len(set(cocu_ids)):
        raise ValueError("Fresh CoCu image IDs differ from CLIP image-feature cache IDs.")

    scored_images = []
    all_candidate_count = 0
    all_candidate_scores = []
    for row in rows:
        image_id = int(row["image_id"])
        if image_id not in image_index:
            raise ValueError("Missing image feature for image_id={}".format(image_id))
        iv = image_features[image_index[image_id]]
        scored = []
        seen = set()
        for rank, candidate in enumerate(row.get("new_curated_concepts", []), start=1):
            concept = str(candidate.get("concept", "")).strip().lower()
            if not concept or concept in seen:
                continue
            seen.add(concept)
            if concept not in concept_index:
                raise KeyError("CoCu candidate {!r} is absent from the fresh concept cache.".format(concept))
            tv = concept_features[concept_index[concept]]
            similarity = float(torch.dot(iv, tv).item())
            cocu_score = float(candidate.get("score", 0.0))
            if not torch.isfinite(torch.tensor(similarity)) or not torch.isfinite(torch.tensor(cocu_score)):
                continue
            record = {
                "concept": concept,
                "cocu_rank": rank,
                "cocu_score": cocu_score,
                "clip_similarity": similarity,
            }
            scored.append(record)
            all_candidate_scores.append(similarity)
        all_candidate_count += len(scored)
        scored_images.append({"image_id": image_id, "candidates": scored})

    threshold_summary = []
    for threshold in sorted(set(float(x) for x in args.thresholds)):
        accepted = sum(
            1 for row in scored_images for candidate in row["candidates"]
            if candidate["clip_similarity"] >= threshold
        )
        threshold_summary.append({
            "threshold": threshold,
            "total_candidates": all_candidate_count,
            "accepted_candidates": accepted,
            "acceptance_rate": accepted / all_candidate_count if all_candidate_count else 0.0,
        })

    output = {
        "meta": {
            "method": "CLIP image-text cosine reliability gate",
            "clip_model": "ViT-B/16",
            "prompt_template": "a photo of a {concept}",
            "similarity": "L2-normalized image/text feature dot product",
            "cocu_source": str(cocu_path),
            "cocu_image_count": len(scored_images),
            "candidate_count": all_candidate_count,
            "thresholds": sorted(set(float(x) for x in args.thresholds)),
            "human_verified": False,
            "scope": "image-level relevance only; not local-region verification",
        },
        "threshold_summary": threshold_summary,
        "images": scored_images,
    }
    write_json(args.output, output)

    summary_path = Path(args.summary_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "total_candidates", "accepted_candidates", "acceptance_rate"])
        writer.writeheader()
        writer.writerows(threshold_summary)

    rng = random.Random(args.audit_seed)
    sample_ids = sorted(cocu_ids)
    rng.shuffle(sample_ids)
    sample_ids = set(sample_ids[:min(args.audit_images, len(sample_ids))])
    audit_path = Path(args.audit_csv)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["image_id", "concept", "cocu_rank", "cocu_score", "clip_similarity", "human_visible", "human_note"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in scored_images:
            if int(row["image_id"]) not in sample_ids:
                continue
            for candidate in row["candidates"][:args.audit_topk]:
                writer.writerow({
                    "image_id": row["image_id"],
                    "concept": candidate["concept"],
                    "cocu_rank": candidate["cocu_rank"],
                    "cocu_score": candidate["cocu_score"],
                    "clip_similarity": candidate["clip_similarity"],
                    "human_visible": "",
                    "human_note": "",
                })

    print("[clip-gate] {} images, {} fresh CoCu candidates scored".format(len(scored_images), all_candidate_count))
    for row in threshold_summary:
        print("[clip-gate] threshold={:.3f} accepted={}/{} ({:.2%})".format(
            row["threshold"], row["accepted_candidates"], row["total_candidates"], row["acceptance_rate"]
        ))
    print("[clip-gate] score file: {}".format(args.output))
    print("[clip-gate] manual audit template: {}".format(args.audit_csv))


if __name__ == "__main__":
    main()

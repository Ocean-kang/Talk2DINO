#!/usr/bin/env python3
"""Run raw-only ECSD, then inject CLIP-approved fresh CoCu concepts conservatively."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
for folder in (
    ROOT,
    ROOT / "experiments" / "5k_ecsd",
    ROOT / "experiments" / "5k_ecsd_v3",
    ROOT / "experiments" / "cocu_imagelevel_compare",
):
    sys.path.insert(0, str(folder))

from candidate_quality.semantic_role_classifier import content_tokens  # noqa: E402
from config_utils import load_config  # noqa: E402
from selection_ablation.selection_methods_v3 import build_fact_weights, weighted_jaccard  # noqa: E402
from utils.clip_embedding_cache import encode_texts_cached  # noqa: E402
from embedding_utils import collect_embedding_texts, validate_embedding_coverage  # noqa: E402

BASE_PIPELINE_PATH = ROOT / "experiments" / "5k_cocu_ecsd" / "pipeline.py"
spec = importlib.util.spec_from_file_location("base_cocu_ecsd_pipeline", BASE_PIPELINE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def threshold_tag(value):
    return "clip_t{:03d}".format(int(round(float(value) * 100)))


def as_torch_embeddings(vectors):
    return {text: torch.from_numpy(np.asarray(vector, dtype=np.float32)) for text, vector in vectors.items()}


def set_utility(raw, chosen, pool, embeddings):
    """Common set-level acceptance check. Baseline is never changed unless this improves."""
    _, raw_weights = build_fact_weights(raw)
    denominator = sum(raw_weights.values()) or 1.0
    chosen_facts = set().union(*(set(c.get("facts", content_tokens(c["text"]))) for c in chosen))
    raw_coverage = sum(raw_weights.get(x, 0.0) for x in chosen_facts) / denominator

    cocu_pool = [c for c in pool if base.is_cocu(c)]
    cocu_weights = {c["concept"]: 1.0 / max(1, int(c["cocu_rank"])) for c in cocu_pool}
    selected_concepts = {c["concept"] for c in chosen if base.is_cocu(c)}
    cocu_coverage = (
        sum(cocu_weights.get(x, 0.0) for x in selected_concepts) / (sum(cocu_weights.values()) or 1.0)
        if cocu_weights else 0.0
    )
    coverage = 0.6 * raw_coverage + 0.4 * cocu_coverage if cocu_weights else raw_coverage

    missing = [c["text"] for c in chosen if c["text"] not in embeddings]
    if missing:
        examples = "\n".join("  - {!r}".format(x) for x in missing[:10])
        raise RuntimeError(
            "CLIP embedding missing for {} selected captions in set_utility. "
            "First missing texts:\n{}".format(len(missing), examples)
        )
    vectors = torch.stack([embeddings[c["text"]].float().reshape(-1) for c in chosen])
    similarities = torch.nn.functional.normalize(vectors, dim=-1) @ torch.nn.functional.normalize(vectors, dim=-1).T
    upper = similarities[torch.triu_indices(len(chosen), len(chosen), offset=1).unbind()]
    diversity = float(((1.0 - upper.clamp(-1.0, 1.0)) / 2.0).mean().item()) if upper.numel() else 0.0

    roles = set().union(*(base.roles(c) for c in chosen))
    role_coverage = len(roles) / 5.0
    pair_redundancy = []
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            pair_redundancy.append(weighted_jaccard(
                chosen[i].get("facts", content_tokens(chosen[i]["text"])),
                chosen[j].get("facts", content_tokens(chosen[j]["text"])),
                raw_weights,
            ))
    redundancy = float(np.mean(pair_redundancy)) if pair_redundancy else 0.0
    utility = 0.4 * coverage + 0.4 * diversity + 0.2 * role_coverage - 0.1 * redundancy
    return {
        "utility": float(utility),
        "coverage": float(coverage),
        "raw_coverage": float(raw_coverage),
        "cocu_coverage": float(cocu_coverage),
        "diversity": float(diversity),
        "role_coverage": float(role_coverage),
        "redundancy": float(redundancy),
        "selected_cocu": len(selected_concepts),
    }



def incremental_inject(raw, baseline, proposed, pool, embeddings, min_gain):
    """Replace only non-anchor baseline slots with proposed CoCu concepts."""
    current = list(baseline)
    baseline_utility = set_utility(raw, baseline, pool, embeddings)
    proposed_utility = set_utility(raw, proposed, pool, embeddings)
    current_utility = set_utility(raw, current, pool, embeddings)
    replacements = []
    proposed_cocu = [c for c in proposed if base.is_cocu(c)]

    for candidate in proposed_cocu:
        best_trial = None
        best_slot = None
        best_gain = -float("inf")
        for slot in range(1, len(current)):
            # Keep the original ECSD anchor fixed and never overwrite an already
            # accepted CoCu slot. Thus at most max_selected baseline slots change.
            if base.is_cocu(current[slot]):
                continue
            trial = list(current)
            trial[slot] = candidate
            surfaces = [base.canonical_surface_text(x["text"]) for x in trial]
            if len(surfaces) != len(set(surfaces)):
                continue
            trial_utility = set_utility(raw, trial, pool, embeddings)
            gain = trial_utility["utility"] - current_utility["utility"]
            if gain > best_gain:
                best_trial, best_slot, best_gain = trial, slot, gain
        if best_trial is not None and best_gain > 0.0:
            current = best_trial
            current_utility = set_utility(raw, current, pool, embeddings)
            replacements.append({
                "candidate_id": candidate["candidate_id"],
                "concept": candidate.get("concept"),
                "replaced_slot": int(best_slot + 1),
                "marginal_utility_gain": float(best_gain),
            })

    total_gain = current_utility["utility"] - baseline_utility["utility"]
    accepted = bool(replacements) and total_gain > min_gain
    if not accepted:
        current = list(baseline)
        current_utility = baseline_utility
    return {
        "final": current,
        "baseline_utility": baseline_utility,
        "proposed_utility": proposed_utility,
        "final_utility": current_utility,
        "delta_utility": float(total_gain),
        "replacements": replacements if accepted else [],
        "accepted": accepted,
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--cocu", required=True)
    p.add_argument("--gate-scores", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--ecsd-config", default=str(ROOT / "experiments/5k_ecsd_v3/configs/default.json"))
    p.add_argument("--clip-cache", default="~/.cache/clip")
    p.add_argument("--embedding-cache", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--thresholds", nargs="+", type=float, required=True)
    p.add_argument("--max-concepts", type=int, default=10)
    p.add_argument("--max-selected", type=int, default=2)
    p.add_argument("--min-utility-gain", type=float, default=0.0)
    args = p.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = read_json(input_dir / "raw_captions.json")
    split = read_json(input_dir / "split.json")
    gate = read_json(args.gate_scores)
    raw_by_id = {int(r["image_id"]): r["raw_captions"] for r in raw_rows}
    train_ids = [int(x) for x in split["train_ids"]]
    gate_by_id = {int(r["image_id"]): r["candidates"] for r in gate["images"]}
    if set(gate_by_id) != set(train_ids):
        raise ValueError("CLIP gate image IDs do not exactly match the raw training split.")

    config = load_config(args.ecsd_config)
    filter_config = dict(config["candidate_filter"])
    minimums = dict(filter_config.get("min_content_tokens", {}))
    minimums["cocu"] = 1
    filter_config["min_content_tokens"] = minimums

    variants = [("ecsd", None), ("cocu_no_gate", -1.0)]
    variants.extend((threshold_tag(t), float(t)) for t in sorted(set(args.thresholds)))
    all_selected = {image_id: {"image_id": image_id} for image_id in train_ids}
    metric_rows = []
    summary_rows = []

    for arm, threshold in variants:
        print("[select] building candidate pools for {} (threshold={})".format(arm, threshold))
        per_image = []
        text_set = set()
        total_candidates = 0
        total_accepted = 0
        for image_id in train_ids:
            raw = raw_by_id[image_id]
            candidates = gate_by_id[image_id]
            accepted = [] if threshold is None else [c for c in candidates if float(c["clip_similarity"]) >= threshold]
            total_candidates += len(candidates)
            total_accepted += len(accepted)
            cocu_matches = [{"concept": c["concept"], "score": float(c["cocu_score"])} for c in accepted]
            raw_pool, pool, eligible = base.build_pool(
                raw, image_id, cocu_matches, config, args.max_concepts
            )
            clip_by_concept = {c["concept"]: float(c["clip_similarity"]) for c in accepted}
            for candidate in pool:
                if base.is_cocu(candidate):
                    candidate["clip_similarity"] = clip_by_concept[candidate["concept"]]
            # The baseline selector consumes raw_pool, while the augmented
            # selector/metrics consume pool and eligible. Previously only pool
            # was encoded, so a raw baseline caption absent from pool could
            # trigger KeyError inside incremental_inject/set_utility.
            text_set.update(collect_embedding_texts(raw, raw_pool, pool, eligible))
            per_image.append((image_id, raw, raw_pool, pool, eligible, candidates, accepted))

        # Reuse the repository's incremental CLIP text embedding cache. Raw ECSD
        # candidate strings and the newly proposed CoCu strings share one cache.
        required_texts = sorted(text_set)
        vectors, cache_info = encode_texts_cached(
            required_texts,
            model_name="ViT-B/16",
            clip_cache_dir=args.clip_cache,
            embedding_cache_dir=args.embedding_cache,
            batch_size=args.batch_size,
            device=args.device,
            force_reencode=False,
        )
        # Validate the cache result before the first image is selected. This
        # also catches a cache/encoder returning a different set of keys.
        validate_embedding_coverage(required_texts, vectors, context="CLIP encoder/cache output")
        embeddings = as_torch_embeddings(vectors)
        validate_embedding_coverage(required_texts, embeddings, context="Torch embedding dictionary")
        print("[CLIP] embedding coverage: {}/{} required texts".format(
            len(required_texts), len(required_texts)
        ))

        trace_path = output_dir / ("selection_trace_{}.jsonl".format(arm))
        pool_path = output_dir / ("candidate_pool_{}.jsonl".format(arm))
        arm_rows = []
        with trace_path.open("w", encoding="utf-8") as trace_fp, pool_path.open("w", encoding="utf-8") as pool_fp:
            for image_id, raw, raw_pool, pool, eligible, all_candidates, accepted in per_image:
                baseline, baseline_trace = base.select(
                    raw, raw_pool, embeddings, filter_config,
                    method="B4", max_selected=0,
                )
                if any(base.is_cocu(c) for c in pool):
                    proposed, proposed_trace = base.select(
                        raw, pool, embeddings, filter_config,
                        method="B4", max_selected=args.max_selected,
                    )
                else:
                    proposed, proposed_trace = baseline, baseline_trace

                proposed_cocu = sum(1 for c in proposed if base.is_cocu(c))
                injection = incremental_inject(
                    raw, baseline, proposed, pool, embeddings, args.min_utility_gain
                )
                baseline_u = injection["baseline_utility"]
                proposed_u = injection["proposed_utility"]
                final_u = injection["final_utility"]
                delta = injection["delta_utility"]
                inject = injection["accepted"]
                final = injection["final"]
                final_trace = proposed_trace if inject else baseline_trace
                reason = "positive_incremental_utility" if inject else (
                    "no_eligible_concept_after_ecsd_filter" if not any(base.is_cocu(c) for c in pool)
                    else "no_cocu_selected" if proposed_cocu == 0
                    else "no_positive_slot_replacement" if not injection["replacements"]
                    else "total_utility_below_minimum_gain"
                )

                row_captions = [c["text"] for c in final]
                if len(row_captions) != 5:
                    raise AssertionError("Expected exactly five captions for image_id={}".format(image_id))
                all_selected[image_id][arm] = row_captions
                metrics = base.metrics(raw, final, eligible, embeddings)
                metrics.update({
                    "candidate_count": len(all_candidates),
                    "clip_accepted_count": len(accepted),
                    "clip_acceptance_rate": len(accepted) / len(all_candidates) if all_candidates else 0.0,
                    "eligible_after_ecsd_filter": len(eligible),
                    "selected_cocu": sum(1 for c in final if base.is_cocu(c)),
                    "injection_accepted": int(inject),
                    "baseline_utility": baseline_u["utility"],
                    "proposed_utility": proposed_u["utility"],
                    "final_utility": final_u["utility"],
                    "delta_utility": delta,
                    "baseline_preserved": int(not inject),
                    "fallback_reason": reason,
                })
                metric_rows.append({"image_id": image_id, "arm": arm, "threshold": threshold, **metrics})
                arm_rows.append(metrics)
                pool_fp.write(json.dumps({
                    "image_id": image_id,
                    "threshold": threshold,
                    "candidates": pool,
                    "eligible_concepts": eligible,
                }, ensure_ascii=False, allow_nan=False) + "\n")
                trace_fp.write(json.dumps({
                    "image_id": image_id,
                    "arm": arm,
                    "threshold": threshold,
                    "accepted_concepts": accepted,
                    "baseline_selected": baseline,
                    "proposed_selected": proposed,
                    "final_selected": final,
                    "baseline_utility": baseline_u,
                    "proposed_utility": proposed_u,
                    "final_utility": final_u,
                    "delta_utility": delta,
                    "incremental_replacements": injection["replacements"],
                    "injection_accepted": inject,
                    "baseline_preserved": not inject,
                    "decision": reason,
                    "ecsd_trace": final_trace,
                }, ensure_ascii=False, allow_nan=False) + "\n")

        def mean(key):
            values = [float(x[key]) for x in arm_rows if x.get(key) is not None]
            return float(np.mean(values)) if values else None

        summary_rows.append({
            "arm": arm,
            "threshold": threshold,
            "images": len(arm_rows),
            "mean_cisd": mean("cisd"),
            "mean_raw_coverage": mean("raw_coverage"),
            "mean_role_coverage": mean("role_coverage"),
            "mean_clip_acceptance_rate": mean("clip_acceptance_rate"),
            "mean_selected_cocu": mean("selected_cocu"),
            "injection_rate": mean("injection_accepted"),
            "mean_delta_utility": mean("delta_utility"),
            "text_embedding_cache_hit": cache_info.get("cache_hit"),
            "new_text_embeddings": cache_info.get("num_new_texts"),
        })
        print("[select] {}: accepted {:.2%}, selected CoCu {:.3f}/image, injection {:.2%}".format(
            arm, mean("clip_acceptance_rate") or 0.0, mean("selected_cocu") or 0.0,
            mean("injection_accepted") or 0.0,
        ))
        del embeddings, vectors, per_image

    selected_rows = [all_selected[i] for i in sorted(all_selected)]
    write_json(output_dir / "selected_captions.json", selected_rows)
    write_json(output_dir / "selection_metadata.json", {
        "raw_source_sha256": sha256(input_dir / "raw_captions.json"),
        "split_sha256": sha256(input_dir / "split.json"),
        "gate_scores_sha256": sha256(args.gate_scores),
        "ecsd_config_sha256": sha256(args.ecsd_config),
        "variants": [{"arm": a, "threshold": t} for a, t in variants],
        "max_concepts_per_image": args.max_concepts,
        "max_selected_cocu_per_image": args.max_selected,
        "min_utility_gain": args.min_utility_gain,
        "selection": "existing 5k_cocu_ecsd B4 selector, raw-first baseline and positive-utility rollback",
        "raw_baseline_preserved_when_no_positive_injection": True,
    })

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if metric_rows:
        with (metrics_dir / "caption_metrics_per_image.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
            writer.writeheader()
            writer.writerows(metric_rows)
    with (metrics_dir / "caption_metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print("[select] wrote {} train-image caption records".format(len(selected_rows)))


if __name__ == "__main__":
    main()

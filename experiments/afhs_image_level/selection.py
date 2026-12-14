"""Pure AFHS-Image selection logic.

All frequency statistics are computed from one image's C captions only.
No module/global frequency state is maintained. The Hungarian assignment
uses repeated slots, so assigning several captions to the same head is legal.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

METHODS = ("E0", "E1", "E2", "E3", "E4")


def _fingerprint(tensor: torch.Tensor) -> str:
    arr = torch.as_tensor(tensor).detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _stable_orders(
    similarities: torch.Tensor,
    head_features: torch.Tensor | None,
    caption_features: torch.Tensor | None,
) -> tuple[list[int], list[int]]:
    """Order by feature content, never by numeric head/caption IDs.

    Sorting by content makes tie handling equivariant to input permutations.
    Exact duplicate feature vectors are semantically indistinguishable.
    """
    captions, heads = similarities.shape
    if head_features is not None:
        hf = torch.as_tensor(head_features)
        if hf.ndim != 2 or hf.shape[0] != heads:
            raise ValueError(f"head_features must be [H,D], got {tuple(hf.shape)}")
        head_keys = [_fingerprint(hf[h]) for h in range(heads)]
    else:
        head_keys = []
        for h in range(heads):
            col = torch.sort(similarities[:, h].detach().float().cpu()).values
            head_keys.append(_fingerprint(col))

    if caption_features is not None:
        cf = torch.as_tensor(caption_features)
        if cf.ndim != 2 or cf.shape[0] != captions:
            raise ValueError(f"caption_features must be [C,D], got {tuple(cf.shape)}")
        caption_keys = [_fingerprint(cf[c]) for c in range(captions)]
    else:
        caption_keys = [_fingerprint(similarities[c]) for c in range(captions)]

    head_order = sorted(range(heads), key=lambda i: head_keys[i])
    caption_order = sorted(range(captions), key=lambda i: caption_keys[i])
    return head_order, caption_order


def _frequency_penalty(ema: torch.Tensor, captions: int, cfg: dict[str, Any]) -> torch.Tensor:
    expected_count = captions * ema
    overuse = (expected_count - float(cfg.get("frequency_threshold", 1.0))).clamp_min(0.0)
    return float(cfg.get("frequency_lambda", 0.025)) * overuse


def _run_image_ema(
    similarities: torch.Tensor,
    cfg: dict[str, Any],
    candidate_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run an image-local EMA from a uniform initialization."""
    captions, heads = similarities.shape
    beta = float(cfg.get("ema_beta", 0.5))
    tau = float(cfg.get("softmax_temperature", 0.07))
    iterations = int(cfg.get("ema_iterations", 5))
    if not 0.0 <= beta < 1.0:
        raise ValueError("ema_beta must be in [0,1)")
    if tau <= 0 or iterations < 1:
        raise ValueError("softmax_temperature and ema_iterations must be positive")

    ema = similarities.new_full((heads,), 1.0 / heads)
    for _ in range(iterations):
        penalty = _frequency_penalty(ema, captions, cfg)
        logits = (similarities - penalty.unsqueeze(0)) / tau
        if candidate_mask is not None:
            logits = logits.masked_fill(~candidate_mask, torch.finfo(logits.dtype).min)
        probabilities = torch.softmax(logits, dim=-1)
        image_distribution = probabilities.mean(dim=0)
        ema = beta * ema + (1.0 - beta) * image_distribution
    return ema


def select_heads(
    similarities: torch.Tensor,
    method: str,
    cfg: dict[str, Any] | None = None,
    *,
    head_features: torch.Tensor | None = None,
    caption_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Select one head for each caption from a [C,H] cosine matrix.

    E0: per-caption maximum cosine.
    E1: one-shot image-local expected-use penalty + independent argmax.
    E2: image-local iterative EMA penalty + independent argmax.
    E3: EMA + similarity margin guard + Hungarian repeated-slot assignment.
    E4: E3 without the similarity margin guard.

    Returned indices refer to the original, caller-provided head order.
    """
    cfg = dict(cfg or {})
    method = method.upper()
    if method not in METHODS:
        raise ValueError(f"Unknown AFHS method {method}; expected one of {METHODS}")
    sim = torch.as_tensor(similarities).float()
    if sim.ndim != 2 or sim.shape[0] < 1 or sim.shape[1] < 1:
        raise ValueError(f"similarities must be non-empty [C,H], got {tuple(sim.shape)}")
    if not torch.isfinite(sim).all():
        raise ValueError("similarities contain NaN or Inf")

    captions, heads = sim.shape
    head_order, caption_order = _stable_orders(sim, head_features, caption_features)
    h_order = torch.as_tensor(head_order, device=sim.device, dtype=torch.long)
    c_order = torch.as_tensor(caption_order, device=sim.device, dtype=torch.long)
    ordered = sim.index_select(0, c_order).index_select(1, h_order)

    tau = float(cfg.get("softmax_temperature", 0.07))
    if tau <= 0:
        raise ValueError("softmax_temperature must be positive")
    guard_enabled = method == "E3"
    candidate_mask = None
    if guard_enabled:
        delta = float(cfg.get("similarity_margin_delta", 0.05))
        candidate_mask = ordered >= (ordered.max(dim=1, keepdim=True).values - delta)

    if method == "E0":
        ema = ordered.new_full((heads,), 1.0 / heads)
        penalty = ordered.new_zeros(heads)
        selected_ordered = ordered.argmax(dim=1)
        solver = "independent_max_score"
    elif method == "E1":
        probabilities = torch.softmax(ordered / tau, dim=-1)
        ema = probabilities.mean(dim=0)
        penalty = _frequency_penalty(ema, captions, cfg)
        selected_ordered = (ordered - penalty.unsqueeze(0)).argmax(dim=1)
        solver = "independent_static_reuse_penalty"
    elif method == "E2":
        ema = _run_image_ema(ordered, cfg)
        penalty = _frequency_penalty(ema, captions, cfg)
        selected_ordered = (ordered - penalty.unsqueeze(0)).argmax(dim=1)
        solver = "independent_image_local_ema"
    else:
        # E3/E4 use the same EMA. E3 restricts candidates to the margin set;
        # E4 removes only this guard while retaining the joint assignment.
        ema = _run_image_ema(ordered, cfg, candidate_mask=candidate_mask)
        penalty = _frequency_penalty(ema, captions, cfg)
        slots_per_head = int(cfg.get("duplicate_slots_per_head", captions))
        if slots_per_head < captions:
            raise ValueError("duplicate_slots_per_head must be >= captions_per_image")
        mu = float(cfg.get("duplicate_mu", 0.02))
        # Each head gets C repeat slots. Slot r has the requested -mu*log(r)
        # reward in a maximization view, i.e. +mu*log(r) in the min-cost view.
        costs = ordered.new_empty((captions, heads * slots_per_head))
        for h in range(heads):
            for r in range(1, slots_per_head + 1):
                slot = h * slots_per_head + (r - 1)
                costs[:, slot] = -ordered[:, h] + penalty[h] + mu * math.log(r)
        if candidate_mask is not None:
            allowed_slots = candidate_mask.repeat_interleave(slots_per_head, dim=1)
            costs = costs.masked_fill(~allowed_slots, 1.0e6)
        row_idx, col_idx = linear_sum_assignment(costs.detach().cpu().numpy())
        if len(row_idx) != captions or np.any(costs.detach().cpu().numpy()[row_idx, col_idx] >= 1.0e5):
            raise RuntimeError("Hungarian assignment failed to find a valid head for every caption")
        selected_ordered = torch.empty(captions, device=sim.device, dtype=torch.long)
        selected_ordered[torch.as_tensor(row_idx, device=sim.device)] = torch.as_tensor(
            col_idx // slots_per_head, device=sim.device, dtype=torch.long
        )
        solver = "hungarian_repeated_slots"

    # Undo content-based sorting so output aligns with original caption/head rows.
    selected = torch.empty(captions, device=sim.device, dtype=torch.long)
    selected[c_order] = h_order.index_select(0, selected_ordered)
    selected_similarity = sim[torch.arange(captions, device=sim.device), selected]
    top1_similarity = sim.max(dim=1).values
    ema_original = torch.empty_like(ema)
    ema_original[h_order] = ema
    penalty_original = torch.empty_like(penalty)
    penalty_original[h_order] = penalty
    if candidate_mask is not None:
        candidate_counts_sorted = candidate_mask.sum(dim=1).detach().cpu().tolist()
        candidate_counts_original = [0] * captions
        for sorted_pos, original_pos in enumerate(caption_order):
            candidate_counts_original[original_pos] = int(candidate_counts_sorted[sorted_pos])
    else:
        candidate_counts_original = [heads] * captions
    details = {
        "method": method,
        "solver": solver,
        "ema_utilization": ema_original.detach().cpu().tolist(),
        "frequency_penalty": penalty_original.detach().cpu().tolist(),
        "candidate_counts": candidate_counts_original,
        "selected_similarity": selected_similarity.detach().cpu().tolist(),
        "top1_similarity": top1_similarity.detach().cpu().tolist(),
        "similarity_drop": (top1_similarity - selected_similarity).detach().cpu().tolist(),
        "head_order_by_content": head_order,
        "caption_order_by_content": caption_order,
    }
    return selected, details


def assignment_metrics(similarities: torch.Tensor, selected: torch.Tensor) -> dict[str, float]:
    """Per-image utilization metrics for a C-caption, H-head assignment."""
    sim = torch.as_tensor(similarities).float()
    selected = torch.as_tensor(selected, device=sim.device, dtype=torch.long).flatten()
    captions, heads = sim.shape
    if selected.numel() != captions or (selected < 0).any() or (selected >= heads).any():
        raise ValueError("selected must contain one valid head index per caption")
    counts = torch.bincount(selected, minlength=heads).float()
    probs = counts / max(1, captions)
    nonzero = probs > 0
    entropy = -(probs[nonzero] * probs[nonzero].log()).sum()
    unique = int(nonzero.sum().item())
    selected_sims = sim[torch.arange(captions, device=sim.device), selected]
    top1 = sim.max(dim=1).values
    return {
        "unique_heads": float(unique),
        "head_coverage": float(unique / heads),
        "normalized_entropy": float(entropy.item() / math.log(heads)) if heads > 1 else 0.0,
        "effective_heads": float(torch.exp(entropy).item()),
        "duplicate_rate": float((captions - unique) / captions),
        "similarity_drop": float((top1 - selected_sims).mean().item()),
        "mean_top1_similarity": float(top1.mean().item()),
        "mean_selected_similarity": float(selected_sims.mean().item()),
    }

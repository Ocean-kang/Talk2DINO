"""Core Object-DINO operations adapted to Talk2DINO feature pooling.

The discovery path follows the official Object-DINO implementation:
  1. one-step Q/Q, K/K and V/V self-similarity attention;
  2. mean over query positions to form one descriptor per head;
  3. StandardScaler + KMeans over all layer/head descriptors per image;
  4. choose the cluster containing the largest number of final-layer heads.

Talk2DINO adaptation:
  - aggregate per-image selected-head frequency over TRAIN images only;
  - choose a fixed global head bank (default 12 heads);
  - use each selected head's Q/K/V affinity map to pool final-layer DINO patch
    tokens, keeping every pooled feature in the same 768-D final-layer space.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

Head = Tuple[int, int]


def object_dino_similarity(
    x: torch.Tensor,
    iters: int = 1,
    temp: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official Object-DINO-style self-similarity attention.

    Args:
        x: [B, H, N, D] Q, K or V features.
        iters: refinement iterations (official default is 1).
        temp: multiplicative logit temperature. Defaults to D**-0.5.

    Returns:
        attention: [B, H, N, N], row-normalized attention.
        logits_before_temp: [B, H, N, N], cosine-similarity logits before temp.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected [B,H,N,D], got {tuple(x.shape)}")
    if iters < 1:
        raise ValueError("iters must be >= 1")
    d = x.shape[-1]
    temperature = d ** -0.5 if temp is None else float(temp)
    xs = x.float().clone()
    attention = None
    logits_before_temp = None
    for _ in range(iters):
        xs = F.normalize(xs, dim=-1)
        logits_before_temp = torch.einsum("bhid,bhjd->bhij", xs, xs)
        attention = (logits_before_temp * temperature).softmax(dim=-1)
        xs = torch.einsum("bhij,bhjd->bhid", attention, xs)
    return attention, logits_before_temp


def split_qkv(
    raw_qkv: torch.Tensor,
    num_heads: int,
    num_special_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a DINOv2 qkv projection output to patch-only Q/K/V tensors.

    raw_qkv: [B, tokens, 3 * embed_dim].
    Return: three tensors [B, heads, patches, head_dim].
    """
    if raw_qkv.ndim != 3:
        raise ValueError(f"Expected [B,T,3D], got {tuple(raw_qkv.shape)}")
    bsz, n_tokens, qkv_dim = raw_qkv.shape
    if qkv_dim % (3 * num_heads) != 0:
        raise ValueError(f"QKV dimension {qkv_dim} is incompatible with {num_heads} heads")
    head_dim = qkv_dim // (3 * num_heads)
    qkv = raw_qkv.reshape(bsz, n_tokens, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    if n_tokens <= num_special_tokens:
        raise ValueError("No patch tokens remain after removing special tokens")
    return (
        q[:, :, num_special_tokens:, :].contiguous(),
        k[:, :, num_special_tokens:, :].contiguous(),
        v[:, :, num_special_tokens:, :].contiguous(),
    )


def split_qkv_all_tokens(
    raw_qkv: torch.Tensor,
    num_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split qkv while retaining CLS/register tokens; each output [B,H,T,D]."""
    bsz, n_tokens, qkv_dim = raw_qkv.shape
    head_dim = qkv_dim // (3 * num_heads)
    qkv = raw_qkv.reshape(bsz, n_tokens, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    return tuple(qkv.unbind(0))  # type: ignore[return-value]


def discover_image_heads(
    qkv_by_layer: Dict[int, torch.Tensor],
    num_heads: int,
    num_special_tokens: int,
    num_clusters: int = 12,
    kmeans_seed: int = 42,
    n_init: int = 10,
    iters: int = 1,
) -> Dict[str, object]:
    """Run Object-DINO per-image head clustering and select its winning cluster."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    layer_ids = sorted(qkv_by_layer)
    if not layer_ids:
        raise ValueError("qkv_by_layer is empty")
    descriptor_rows: List[np.ndarray] = []
    labels_meta: List[Head] = []
    n_patches = None

    for layer_idx in layer_ids:
        q, k, v = split_qkv(qkv_by_layer[layer_idx], num_heads, num_special_tokens)
        aq, _ = object_dino_similarity(q, iters=iters)
        ak, _ = object_dino_similarity(k, iters=iters)
        av, _ = object_dino_similarity(v, iters=iters)
        # Official Object-DINO descriptor: average Q/K/V affinity, then average
        # over the query dimension. Input here is one image (B=1).
        descriptor = ((aq + ak + av) / 3.0).mean(dim=-2)[0]
        n_patches = int(descriptor.shape[-1])
        descriptor_rows.extend(descriptor.detach().cpu().numpy())
        labels_meta.extend((layer_idx, head_idx) for head_idx in range(num_heads))

    if len(descriptor_rows) < num_clusters:
        raise ValueError(f"Need at least {num_clusters} head descriptors")
    x = np.asarray(descriptor_rows, dtype=np.float32)
    x_scaled = StandardScaler().fit_transform(x)
    kmeans = KMeans(n_clusters=num_clusters, random_state=kmeans_seed, n_init=n_init)
    cluster_ids = kmeans.fit_predict(x_scaled)

    final_layer = max(layer_ids)
    final_mask = np.asarray([layer == final_layer for layer, _ in labels_meta], dtype=bool)
    final_counts = np.bincount(cluster_ids[final_mask], minlength=num_clusters)
    # np.argmax gives a deterministic lowest-cluster-id tie break, matching
    # the insertion-order tie break of the official implementation.
    winning_cluster = int(np.argmax(final_counts))
    selected = [
        [int(layer), int(head)]
        for (layer, head), cid in zip(labels_meta, cluster_ids.tolist())
        if int(cid) == winning_cluster
    ]
    return {
        "num_clusters": int(num_clusters),
        "final_layer": int(final_layer),
        "winning_cluster": winning_cluster,
        "winning_cluster_final_head_count": int(final_counts[winning_cluster]),
        "selected_heads": selected,
        "cluster_ids": [int(x) for x in cluster_ids.tolist()],
        "head_order": [[int(l), int(h)] for l, h in labels_meta],
        "num_patches": n_patches,
    }


def rank_global_heads(
    per_image_results: Dict[str, Dict[str, object]],
    num_layers: int,
    num_heads: int,
    top_k: int = 12,
    final_top_k: int = 6,
) -> Dict[str, object]:
    """Aggregate winning-cluster head frequency and create fixed head banks."""
    counts = {(l, h): 0 for l in range(num_layers) for h in range(num_heads)}
    for result in per_image_results.values():
        for layer, head in result["selected_heads"]:  # type: ignore[index]
            key = (int(layer), int(head))
            counts[key] = counts.get(key, 0) + 1

    n_images = max(1, len(per_image_results))
    ranked = sorted(counts, key=lambda x: (-counts[x], x[0], x[1]))
    selected = ranked[: min(top_k, len(ranked))]
    final_layer = num_layers - 1
    final_ranked = sorted(
        [(l, h) for l, h in counts if l == final_layer],
        key=lambda x: (-counts[x], x[0], x[1]),
    )
    selected_final = final_ranked[: min(final_top_k, len(final_ranked))]

    rows = []
    for layer, head in sorted(counts):
        rows.append({
            "layer": int(layer),
            "head": int(head),
            "selected_count": int(counts[(layer, head)]),
            "frequency": float(counts[(layer, head)] / n_images),
            "in_global_topk": [int(layer), int(head)] in [[int(a), int(b)] for a, b in selected],
            "in_final_topk": [int(layer), int(head)] in [[int(a), int(b)] for a, b in selected_final],
        })
    return {
        "num_discovery_images": int(len(per_image_results)),
        "num_layers": int(num_layers),
        "num_heads_per_layer": int(num_heads),
        "global_top_k": int(top_k),
        "final_layer_top_k": int(final_top_k),
        "selected_heads": [[int(l), int(h)] for l, h in selected],
        "selected_final_heads": [[int(l), int(h)] for l, h in selected_final],
        "frequency_rows": rows,
    }


def baseline_cls_attention_features(
    raw_last_qkv: torch.Tensor,
    patch_tokens: torch.Tensor,
    num_heads: int,
    num_special_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reproduce Talk2DINO's original last-layer CLS-to-patch AGRP features.

    Returns:
        per_head: [B, H, D], equivalent to disentangled_self_attn;
        mean_head: [B, D], equivalent to avg_self_attn_out;
        maps: [B, H, N], raw per-head softmax maps.
    """
    q, k, _ = split_qkv_all_tokens(raw_last_qkv, num_heads)
    head_dim = q.shape[-1]
    q = q * (head_dim ** -0.5)
    logits = torch.matmul(q[:, :, 0:1, :], k.transpose(-2, -1)).squeeze(2)
    maps = logits[:, :, num_special_tokens:].softmax(dim=-1)
    per_head = (patch_tokens.unsqueeze(1) * maps.unsqueeze(-1)).mean(dim=2)
    mean_logits = logits[:, :, num_special_tokens:].mean(dim=1)
    mean_map = mean_logits.softmax(dim=-1)
    mean_head = (patch_tokens * mean_map.unsqueeze(-1)).mean(dim=1)
    return per_head, mean_head, maps


def affinity_maps_from_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    iters: int = 1,
) -> Dict[str, torch.Tensor]:
    """Return Q/K/V and ensemble patch maps [B,H,N]."""
    aq, _ = object_dino_similarity(q, iters=iters)
    ak, _ = object_dino_similarity(k, iters=iters)
    av, _ = object_dino_similarity(v, iters=iters)
    maps = {
        "q": aq.mean(dim=-2),
        "k": ak.mean(dim=-2),
        "v": av.mean(dim=-2),
        "qkv": ((aq + ak + av) / 3.0).mean(dim=-2),
    }
    for key, value in maps.items():
        maps[key] = value / value.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return maps


def pool_patch_tokens(patch_tokens: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    """Talk2DINO-compatible mean-scaled weighted pooling: [B,H,D]."""
    if patch_tokens.ndim != 3 or maps.ndim != 3:
        raise ValueError("Expected patch_tokens [B,N,D] and maps [B,H,N]")
    if patch_tokens.shape[0] != maps.shape[0] or patch_tokens.shape[1] != maps.shape[2]:
        raise ValueError("Patch/token dimensions do not match")
    return (patch_tokens.float().unsqueeze(1) * maps.float().unsqueeze(-1)).mean(dim=2)


def selected_head_features(
    qkv_by_layer: Dict[int, torch.Tensor],
    patch_tokens: torch.Tensor,
    selected_heads: Sequence[Sequence[int]],
    num_heads: int,
    num_special_tokens: int,
    iters: int = 1,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Pool final-layer patch tokens using a fixed (layer, head) bank.

    Returns mode features {q,k,v,qkv}, each [B, selected_heads, D], and qkv
    maps [B, selected_heads, N] in the exact selected_heads order.
    """
    if not selected_heads:
        raise ValueError("selected_heads must not be empty")
    grouped: Dict[int, List[int]] = defaultdict(list)
    for layer, head in selected_heads:
        grouped[int(layer)].append(int(head))

    per_mode: Dict[str, Dict[Head, torch.Tensor]] = {m: {} for m in ("q", "k", "v", "qkv")}
    qkv_maps_by_head: Dict[Head, torch.Tensor] = {}
    for layer_idx, head_indices in grouped.items():
        if layer_idx not in qkv_by_layer:
            raise KeyError(f"QKV for selected layer {layer_idx} was not extracted")
        q, k, v = split_qkv(qkv_by_layer[layer_idx].to(patch_tokens.device), num_heads, num_special_tokens)
        index = torch.as_tensor(head_indices, dtype=torch.long, device=q.device)
        maps = affinity_maps_from_qkv(
            q.index_select(1, index),
            k.index_select(1, index),
            v.index_select(1, index),
            iters=iters,
        )
        for local_idx, head_idx in enumerate(head_indices):
            key = (layer_idx, head_idx)
            for mode in per_mode:
                per_mode[mode][key] = pool_patch_tokens(
                    patch_tokens, maps[mode][:, local_idx:local_idx + 1, :]
                )
            qkv_maps_by_head[key] = maps["qkv"][:, local_idx:local_idx + 1, :]

    ordered_features: Dict[str, torch.Tensor] = {}
    ordered_maps = []
    for mode, head_map in per_mode.items():
        ordered_features[mode] = torch.cat([head_map[(int(l), int(h))] for l, h in selected_heads], dim=1)
    for layer, head in selected_heads:
        ordered_maps.append(qkv_maps_by_head[(int(layer), int(head))])
    return ordered_features, torch.cat(ordered_maps, dim=1)

"""CPU-only retrieval checks. No COCO, pretrained weights or CUDA required."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from common import Pairs, raw_matches
from retrieval import diagnostics, retrieve, validate_pairs


class TinyBank(SimpleNamespace):
    def __len__(self):
        return len(self.t)


def test():
    torch.manual_seed(13)
    b = TinyBank(
        v=torch.randn(3, 12, 768),
        t=torch.randn(17, 512),
        src=torch.arange(17) % 3,
        caption_ids=torch.arange(17) + 100,
        image_ids=torch.arange(3) + 20,
    )
    g = F.normalize(torch.randn(17, 768), dim=-1)
    # Force one repeated head match, one recovery, one cross-image hit.
    b.v[0, 0] = g[0]
    b.v[0, 1] = g[1]
    b.v[0, 2] = g[1]
    raw, _, _ = raw_matches(b, g, "cpu")
    mask = torch.zeros(3, 12, dtype=torch.bool)
    mask[raw[:, 0], raw[:, 1]] = True
    rows, s, rev = retrieve(b, g, "cpu", 7, 4)
    full = F.normalize(b.v, dim=-1) @ g.T
    values, indices = full.flatten(0, 1).topk(2, dim=1)
    assert torch.allclose(values, s, atol=1e-6) and torch.equal(indices[:, 0], rows[:, 2])
    assert rows[:3, 2].tolist() == [0, 1, 1] and rev[:3].tolist() == [True, True, False]
    p = {
        "format": "all_heads_v2",
        "pseudo": rows,
        "raw": raw,
        "originally_active": mask.flatten(),
        "reverse_consistent": rev,
        "pseudo_scores": s[:, 0],
        "pseudo_margins": s[:, 0] - s[:, 1],
        "caption_source_rows": b.src,
        "image_ids": b.image_ids,
        "caption_ids": b.caption_ids,
    }
    ds = Pairs(b, validate_pairs(p, b))
    assert len(ds) == 36 and torch.equal(ds[2]["annotation"], b.t[1])
    assert torch.equal(ds[2]["image"], b.v[0, 2])
    stats = diagnostics(p, b)
    assert stats["head_counts"] == [3] * 12 and stats["raw_training_pairs"] == 0
    assert stats["groups"]["activated"]["count"] + stats["groups"]["unused"]["count"] == 36
    assert 0 < stats["original_caption_recovery_rate"] <= 1
    assert stats["caption_id_diversity"] < 1
    rows[1] = rows[0]
    try:
        validate_pairs(p, b)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate head was not rejected")
    print(
        "PASS: exact global top-2, all heads once, self/cross/repeat, diagnostics, fixed student inputs, rejection of duplicate heads"
    )


if __name__ == "__main__":
    test()

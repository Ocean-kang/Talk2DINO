"""Only change the training head representation. No changes to the DINO forward."""
import torch
from experiments.Caption_Head_Visualization.core import head_pool
from src.hooks import feats, process_self_attention

ARMS = ('raw', 'transfer', 'selection', 'sha_full', 'random')


def choose(arm, entropy, ids, k):
    """Return physical head indices in original order. Random subsets are fixed by image."""
    if arm not in ARMS or not 1 <= k <= 12:
        raise ValueError((arm, k))
    if arm in ('raw', 'transfer'):
        return torch.arange(12).expand(len(ids), 12)
    if arm == 'random':
        order = torch.stack([torch.randperm(12, generator=torch.Generator().manual_seed(123 + i))
                             for i in ids])
    else:
        order = entropy.argsort(dim=1, stable=True)
    return order[:, :k].sort(dim=1).values


def propagate(a, keys, patches):
    """One head at a time. The dense W never goes to disk. Return Eq.4 entropy."""
    weights, entropy, diagonal = [], [], []
    for h, key in enumerate(keys.float().unbind(1)):
        w = ((key @ key.transpose(1, 2)) * key.size(-1)**-0.5).softmax(-1)
        weights.append(a[:, h:h+1] @ w)
        entropy.append(-(w * w.clamp_min(1e-30).log2()).mean((1, 2)))
        diagonal.append(w.diagonal(dim1=1, dim2=2).mean(1))
        del w
    refined = torch.cat(weights, 1)
    return dict(transfer=(refined @ patches) / patches.size(1), refined=refined,
                entropy=torch.stack(entropy, 1), diagonal=torch.stack(diagonal, 1))


@torch.no_grad()
def encode(extractor, crops, avg_only=False):
    images = torch.stack([extractor.normalize(im) for im in crops]).to(extractor.device)
    feats.pop('self_attn', None)
    patches = extractor.model(images, is_training=True)['x_norm_patchtokens'].float()
    qkv = feats.pop('self_attn').float()
    b, n, d = patches.shape
    if (n, d) != (1024, 768) or qkv.shape != (b, 1029, 2304):
        raise ValueError(f'Expected ViT-B/14-reg @448, got {patches.shape}, {qkv.shape}')
    avg, logits = process_self_attention(qkv, b, n+5, 12, d, 0.125, 5, True)
    if avg_only:
        return {'avg_self_attn_out': (avg.unsqueeze(-1) * patches).mean(1).cpu()}
    raw, a = head_pool(patches, logits)
    keys = qkv.reshape(b, n+5, 3, 12, 64)[:, 5:, 1].transpose(1, 2)
    result = propagate(a, keys, patches)
    result.update(raw=raw, attention=a)
    return {k: v.cpu() for k, v in result.items()}

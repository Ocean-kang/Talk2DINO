"""Spatial metrics on native patch grids. No model or image dependencies."""
import math
import numpy as np

H = 12
PAIRS = np.triu_indices(H, 1)


def masks_from_attention(a, mode, value):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 3 or a.shape[0] != H or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Expected finite nonnegative [12,H,W] attention maps')
    x = a.reshape(H, -1)
    if (x.sum(1) <= 0).any() or not 0 < value <= 1:
        raise ValueError('Invalid attention mass or threshold')
    order = np.argsort(-x, axis=1, kind='stable')
    if mode == 'top':
        sizes = np.full(H, max(1, int(np.floor(value*x.shape[1]+0.5))))
    elif mode == 'mass':
        cum = np.cumsum(np.take_along_axis(x, order, axis=1), axis=1)
        sizes = np.minimum(x.shape[1], (cum < value*x.sum(1, keepdims=True)).sum(1)+1)
    else:
        raise ValueError(mode)
    mask = np.zeros_like(x, dtype=bool)
    for h, n in enumerate(sizes):
        mask[h, order[h,:n]] = True
    return mask.reshape(a.shape)


def measure(mask):
    x = np.asarray(mask, dtype=bool).reshape(H,-1)
    n = x.shape[1]
    count = x.sum(0)
    p = np.bincount(count, minlength=H+1)/n
    z = x.astype(np.int32)
    area = z.sum(1)
    inter = z @ z.T
    union = area[:,None] + area[None,:] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter,dtype=float), where=union>0)
    unique = (x & (count==1)).sum(1)/n
    covered = 1-p[0]
    scalars = dict(union=covered, blind=p[0], exclusive=p[1], overlap=p[2:].sum(),
                   overlap_given_covered=p[2:].sum()/covered if covered else 0.,
                   consensus6=p[6:].sum(), consensus12=p[12], mean_iou=iou[PAIRS].mean(),
                   mean_count=count.mean(), mean_head_area=area.mean()/n)
    return scalars, p, iou, unique, area/n


def randomized(mask, rng, kind):
    h,w = mask.shape[1:]
    if kind == 'random':
        return np.stack([rng.permutation(m.ravel()).reshape(h,w) for m in mask])
    if kind == 'shift':
        return np.stack([np.roll(m, (rng.integers(h),rng.integers(w)), axis=(0,1)) for m in mask])
    if kind == 'identical':
        return np.repeat(mask[:1], H, axis=0)
    raise ValueError(kind)


def independent_distribution(areas):
    # Poisson-binomial; also binomial when all areas are equal.
    p = np.array([1.])
    for r in areas:
        p = np.convolve(p, [1-r,r])
    return p


def exact_growth(mask):
    """All 4095 nonempty subsets; Python integer bitsets keep this cheap."""
    x = mask.reshape(H,-1)
    bits = [int.from_bytes(np.packbits(row, bitorder='little').tobytes(),'little') for row in x]
    unions = [0]*(1<<H)
    vals = [[] for _ in range(H+1)]
    for s in range(1,1<<H):
        low = s & -s
        unions[s] = unions[s ^ low] | bits[low.bit_length()-1]
        # Python 3.8 compatibility
        k = bin(s).count('1')
        b = unions[s]
        cnt = b.bit_count() if hasattr(b,'bit_count') else bin(b).count('1')
        vals[k].append(cnt/x.shape[1])
    return [(k, min(v), float(np.mean(v)), max(v)) for k,v in enumerate(vals) if k]

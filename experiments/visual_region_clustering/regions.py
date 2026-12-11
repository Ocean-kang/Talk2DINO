"""Vision-only regions. No captions, trainable weights, or external masks."""
import heapq
import numpy as np
import torch
import torch.nn.functional as F

METHODS = ('V1','V2','V3','V4','V5')
K = 12


def grid_labels(h, w, device='cpu'):
    # 3 rows x 4 columns; covers every patch, including non-divisible dimensions.
    yy = torch.arange(h, device=device) * 3 // h
    xx = torch.arange(w, device=device) * 4 // w
    return (yy[:, None] * 4 + xx[None, :]).flatten().long()


def coordinates(h, w, device):
    y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device),
                          torch.linspace(0, 1, w, device=device), indexing='ij')
    return torch.stack((x, y), -1).reshape(-1, 2)


def kmeans(z, k=12, seed=123, iterations=20, spherical=True, coords=None, spatial_weight=0.0):
    """Fixed-budget per-image Lloyd iterations; deterministic empty-cluster repair."""
    n, d = z.shape
    if n < k or iterations < 1:
        raise ValueError('Need N >= K and iterations >= 1')
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    init = torch.randperm(n, generator=gen)[:k].to(z.device)
    center = z[init].clone()
    spatial_center = coords[init].clone() if coords is not None else None
    for _ in range(iterations):
        if spherical:
            score = z @ center.T
        else:
            # Negative squared Euclidean distance (constant per row omitted).
            score = 2 * z @ center.T - center.square().sum(-1)[None, :]
        if coords is not None and spatial_weight != 0:
            # With spherical semantic centers, minimize 2-2*cos + lambda^2*spatial_distance^2.
            spatial_d2 = (coords[:,None,:]-spatial_center[None,:,:]).square().sum(-1)
            score = score - 0.5*spatial_weight**2*spatial_d2
        labels = score.argmax(-1)
        counts = torch.bincount(labels, minlength=k)
        # Move the worst represented donor patch to each empty cluster.
        for empty in (counts == 0).nonzero().flatten().tolist():
            fit = score.gather(1, labels[:, None]).flatten()
            fit = fit.masked_fill(counts[labels] <= 1, float('inf'))
            p = int(fit.argmin().item())
            old = int(labels[p].item())
            labels[p] = empty
            counts[old] -= 1
            counts[empty] += 1
        means = torch.zeros((k,d), dtype=z.dtype, device=z.device)
        means.index_add_(0, labels, z)
        means /= counts[:, None]
        center = F.normalize(means, dim=-1) if spherical else means
        if coords is not None:
            spatial_center = torch.zeros((k,2),device=z.device,dtype=z.dtype)
            spatial_center.index_add_(0, labels, coords)
            spatial_center /= counts[:,None]
    return labels


def affinity_graph(z, h, w, k=12):
    """4-neighbor constrained Ward agglomeration on L2-normalized patch vectors.

    Each merge minimizes the increase in within-region squared error among
    adjacent components. Unlike unconstrained K-means, all regions are connected.
    Heap entries are invalidated via version stamps; no N x N matrix required.
    """
    z = np.asarray(z, dtype=np.float32)
    n = h*w
    if z.shape[0] != n or not 1 <= k <= n:
        raise ValueError('Invalid patch grid / region count')
    mu = z.copy()
    size = np.ones(n, dtype=np.int64)
    parent = np.arange(n, dtype=np.int64)
    version = np.zeros(n, dtype=np.int64)
    adj = [set() for _ in range(n)]
    heap = []
    def push(a,b):
        a,b = min(a,b),max(a,b)
        delta = mu[a]-mu[b]
        cost = (float(size[a])*float(size[b])/(size[a]+size[b]))*float(np.dot(delta,delta))
        heapq.heappush(heap, (cost,a,b,int(version[a]),int(version[b])))
    for a in range(n):
        for b in ([a+1] if a%w < w-1 else []) + ([a+w] if a+w < n else []):
            adj[a].add(b); adj[b].add(a); push(a,b)
    remain = n
    while remain > k:
        while heap:
            _,a,b,va,vb = heapq.heappop(heap)
            if size[a] and size[b] and version[a]==va and version[b]==vb and b in adj[a]:
                break
        else:
            raise RuntimeError('Graph disconnected unexpectedly')
        sa,sb = int(size[a]),int(size[b])
        mu[a] = (sa*mu[a]+sb*mu[b])/(sa+sb)
        size[a] = sa+sb; size[b] = 0; parent[b] = a
        version[a] += 1; version[b] += 1
        neighbors = (adj[a] | adj[b]) - {a,b}
        for c in neighbors:
            adj[c].discard(a); adj[c].discard(b); adj[c].add(a)
        adj[a] = neighbors; adj[b] = set()
        for c in sorted(neighbors): push(a,c)
        remain -= 1
    roots = []
    for p in range(n):
        q = p
        while parent[q] != q: q = int(parent[q])
        roots.append(q)
    _, labels = np.unique(roots, return_inverse=True)
    return torch.from_numpy(labels).long()


def pool(x, labels, k=12):
    counts = torch.bincount(labels, minlength=k)
    if counts.numel()!=k or (counts==0).any():
        raise ValueError('Nonempty, fixed K regions required')
    out = torch.zeros((k,x.shape[-1]), device=x.device, dtype=x.dtype)
    out.index_add_(0, labels, x)
    return out / counts[:, None]


def generate(x, h, w, seed, spatial_weight=0.3, iterations=20, device='cpu'):
    """Return V1–V4 region features and patch labels. Pool ORIGINAL vectors."""
    if x.shape != (h*w,768) or not torch.isfinite(x).all():
        raise ValueError(f'Expected finite [{h*w},768], got {tuple(x.shape)}')
    x = x.float().to(device)
    z = F.normalize(x, dim=-1)
    labels = {
        'V1': grid_labels(h,w,x.device),
        'V2': kmeans(z, K, seed, iterations, spherical=True),
        'V3': kmeans(z,K,seed,iterations,spherical=True,coords=coordinates(h,w,x.device),
                     spatial_weight=spatial_weight),
        'V4': affinity_graph(z.cpu().numpy(), h,w,K).to(x.device),
    }
    return {m: (pool(x,lab).cpu(), lab.cpu().to(torch.uint8)) for m,lab in labels.items()}

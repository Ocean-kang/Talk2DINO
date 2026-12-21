from types import SimpleNamespace
import torch
import torch.nn.functional as F
from local import match, nearest, random_neighbors, ret

torch.manual_seed(123)
n = 19
src = torch.repeat_interleave(torch.arange(n), 5 + torch.arange(n)%2)
src = src[torch.randperm(len(src))]
b = SimpleNamespace(src=src, v=torch.randn(n,12,32))
g = F.normalize(torch.randn(len(src),32),dim=1)
x = F.normalize(torch.randn(n,32),dim=1)
ref = x @ x.T
ref.fill_diagonal_(-torch.inf)
nn = nearest(x, 5, "cpu", 4)
assert torch.equal(nn,ref.topk(5).indices)
rnd = random_neighbors(n,5,123)
assert torch.equal(rnd,random_neighbors(n,5,123))
for ids in (nn,rnd):
    rows,s,back = match(b,g,ids,"cpu",4)
    for i,group in enumerate(ids.tolist()):
        assert i not in group and len(set(group))==5
        allowed = torch.tensor([j for j,t in enumerate(src.tolist()) if t in group])
        sim = F.normalize(b.v[i],dim=1) @ g[allowed].T
        val,ind = sim.topk(2)
        sl = slice(i*12,(i+1)*12)
        assert torch.equal(rows[sl,2], allowed[ind[:,0]])
        assert torch.allclose(s[sl],val,atol=1e-6)
        assert torch.equal(back[sl],sim[:,ind[:,0]].argmax(0)==torch.arange(12))
print("PASS: blocked neighbors, random control, shuffled 5/6 captions, Top2, reverse consistency")

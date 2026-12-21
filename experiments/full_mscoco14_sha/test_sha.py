"""Small deterministic CPU tests, also exercised by run.sh check."""
import torch
from sha import choose, propagate
from src.hooks import process_self_attention
from experiments.Caption_Head_Visualization.core import head_pool


def test():
    torch.manual_seed(123)
    b,n,h,d = 2,11,12,64
    p = torch.randn(b,n,768)
    qkv = torch.randn(b,n+5,2304)
    q,k,_ = qkv.reshape(b,n+5,3,h,d).permute(2,0,3,1,4)
    k = k[:,:,5:]
    a = ((q[:,:,:1] @ k.transpose(-1,-2))/8).softmax(-1)
    _, logits = process_self_attention(qkv,b,n+5,h,768,1/8,5,True)
    raw, weights = head_pool(p,logits)
    torch.testing.assert_close(weights,a.squeeze(2))
    torch.testing.assert_close(raw,weights @ p / n)
    v = propagate(weights,k,p)
    w = ((k @ k.transpose(-1,-2))/8).softmax(-1)
    expected = (a @ (w @ p[:,None])).squeeze(2)/n
    torch.testing.assert_close(v['transfer'],expected)
    torch.testing.assert_close(v['refined'].sum(-1),torch.ones(b,h))
    torch.testing.assert_close(v['entropy'],-(w*w.log2()).mean((2,3)))
    torch.testing.assert_close(v['diagonal'],w.diagonal(dim1=2,dim2=3).mean(2))
    identity = torch.eye(n).expand(b,h,n,n)*100
    torch.testing.assert_close(propagate(weights,identity,p)['transfer'],raw)
    ids = [100,321]
    e = torch.arange(12).repeat(2,1).float()
    e[0] = e[0].flip(0)
    e[1] = 1
    assert choose('selection',e,ids,7).tolist() == [list(range(5,12)),list(range(7))]
    assert torch.equal(choose('selection',e,ids,7),choose('sha_full',e,ids,7))
    r = choose('random',e,ids,7)
    assert torch.equal(r,choose('random',e,ids[::-1],7).flip(0))
    assert all(len(set(row))==7 for row in r.tolist())
    assert torch.equal(choose('sha_full',e,ids,12),choose('transfer',e,ids,7))
    print('PASS: Raw pooling, 5 excluded tokens, a(WP)/N, entropy, diagonal, identity, subsets')

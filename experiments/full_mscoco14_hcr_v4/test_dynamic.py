"""Small CPU integration check with actual repository model, InfoNCE, mining and Adam."""
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.functional import normalize
from dynamic import (ROOT, analyze, duplicate_rate, load, make_model, paths, report,
                     save, train, v2)


def smoke(warm=2, extra=3):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    root = ROOT / "outputs"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root, prefix="v4_test_") as tmp:
        out = root / tmp
        a = SimpleNamespace(out=out, cache=out/"work", seed=123, device="cpu",
                            batch_size=13, workers=0, allow_subset=True, stage="teacher",
                            teacher_epochs=warm, student_epochs=extra, query_batch=5, gallery_batch=7)
        a.teacher = paths(a)/"weights/teacher.pth"
        for split, ids in [("train", range(4)), ("val", range(4,6))]:
            ims = [dict(id=i, disentangled_self_attn=torch.randn(12,768),
                        avg_self_attn_out=torch.randn(768)) for i in ids]
            anns = [dict(id=i*5+j, image_id=i, caption=str(j), ann_feats=torch.randn(512))
                    for i in ids for j in range(5)]
            save(dict(images=ims, annotations=anns), a.cache/f"{split}.pth")
            report(dict(images=len(ims),captions=len(anns)), a.cache/f"{split}_source.json")
        v2.check(a)
        v2.train(a)
        a.stage = "check"
        v2.check(a)
        dest = paths(a)
        def state(arm):
            return load(dest/arm/"last.pth")
        with patch.dict(os.environ, STOP_EPOCH=str(warm+1)):
            train(a, ["dynamic","static"])
        d, s = state("dynamic"), state("static")
        assert all(torch.equal(v, s["model"][k]) for k,v in d["model"].items())
        assert torch.equal(d["cap"], s["cap"])
        model = make_model(a)
        b = v2.train_bank(a)
        def brute(weights):
            model.load_state_dict(weights)
            with torch.no_grad():
                z = normalize(model.project_clip_txt(b.t))
                return (normalize(b.v.flatten(0,1)) @ z.T).argmax(1)
        assert torch.equal(d["cap"], brute(load(a.teacher)))
        expected = brute(d["model"])
        with patch.dict(os.environ, STOP_EPOCH=str(warm+2)):
            train(a, ["dynamic","static"])
        assert torch.equal(state("dynamic")["cap"], expected)
        assert torch.equal(state("static")["cap"], d["cap"])
        with patch.dict(os.environ, STOP_EPOCH=str(warm+extra)):
            train(a, ["dynamic","static"])
        analyze(a, ["dynamic","static"])
        assert (dest/"natural_heads.csv").exists()
        for arm in ("dynamic","static"):
            st = state(arm)
            assert len(st["history"]) == extra
            assert sum(x["rematched"] for x in st["history"]) == (extra if arm=="dynamic" else 1)
            assert st["history"][-1]["optimizer_steps"] == extra*4
            assert all(int(v["step"]) == extra*4 for v in st["adam"]["state"].values())
            assert (dest/arm/"weights"/f"e{warm+extra}.pth").exists()
        assert duplicate_rate(torch.tensor([1,1,2,2,2]), 3) == 2/5
        print("PASS: full-gallery top1, shared first epoch, dynamic refresh, static reuse, "
              "epoch resume, Adam steps, validation and natural head activation.")


if __name__ == "__main__":
    smoke()

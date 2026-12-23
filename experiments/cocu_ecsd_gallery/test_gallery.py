"""CPU integration test with synthetic embeddings. No COCO, model weights or CUDA."""
import json
import csv
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gallery import ARMS, GATE, ROOT, accepted, banks, calculate, cocu, inputs, read, write
from run import OPTS, run, CONFIG
from analysis import active_mass, heads, results


def main():
    torch.set_num_threads(1)
    old, new, extra = banks()
    assert "bath towel" in extra and "dog" not in extra
    assert accepted(["a","b"], ["b","c","d"], dict(a=.25,b=.26,c=.8,d=.3), .26, 2) == (
        ["b"], ["b","c"], ["b","c"])
    folder = ROOT/"outputs/cocu_ecsd_gallery/tests"
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp)
        train, val = list(range(10)), [10,11]
        raw = ["A black dog on a beach.", "A dog sits on the sand.", "A dog near the water.",
               "A small dog is standing.", "A dog looks at the sky."]
        rows = [dict(image_id=i, raw_captions=raw[:]) for i in train+val]
        rows[1]["raw_captions"][0] = "A dog with a red ball and a boat."
        rows[10]["raw_captions"][0] = "A bath towel."
        inp = out/"inputs"
        write(inp/"raw_captions.json", rows)
        write(inp/"split.json", dict(train_ids=train, val_ids=val))
        write(inp/"train_coco.json", dict(images=[dict(id=i) for i in train]))
        data = inputs(out)
        assert read(out/"summary/match.json")["added_matched"] == 0
        v = torch.eye(10, 512) * .01
        v[:,0] = 1
        t = torch.zeros(len(new),512)
        t[:,1] = 1
        for c in ("bath towel","ball","boat"):
            t[new.index(c),0] = 2 if c == "bath towel" else .5
        nn = cocu.exact_topk_neighbors(v, 8, 4, "cpu", False)
        assert not (nn == torch.arange(10)[:,None]).any()
        torch.save(dict(ids=train, words=new, v=v, t=t, nn=nn), out/"retrieval.pt")
        class Model:
            def eval(self):
                return self
            def encode_text(self, x):
                return x
        def tokenize(texts, truncate):
            return torch.stack([torch.randn(512, generator=torch.Generator().manual_seed(
                sum((i+1)*ord(c) for i,c in enumerate(s)))) for s in texts])
        fake = SimpleNamespace(load=lambda *a, **k: (Model(), None), tokenize=tokenize)
        with patch.dict(sys.modules, clip=fake):
            calculate(out, data, None, OPTS, "cpu", 256, 6)
        trace = [json.loads(s) for s in (out/"captions/trace.jsonl").read_text().splitlines()]
        assert len(trace) == 80 and all(len(r["captions"]) == 5 for r in trace)
        assert all(len(r["chosen"]) <= 2 for r in trace)
        for r in trace:
            assert ("bath towel" in r["passed"]) == (r["arm"] in ("direct_new", "hybrid_new"))
            assert "dog" not in r["retrieved"]
        assert any("bath towel" in r["chosen"] for r in trace)
        assert all(r["cocu_old"] == r["cocu_new"] for r in read(out/"captions/selected_captions.json"))
        (out/"features").mkdir()
        images = [dict(id=i, disentangled_self_attn=torch.rand(12,768),
                       avg_self_attn_out=torch.rand(768)) for i in train+val]
        torch.save(dict(images=images), out/"features/dino.pth")
        run(GATE/"assemble_datasets.py", "assemble", "--input-dir", inp, "--output-dir", out,
            "--arms", " ".join(ARMS))
        for p in (out/"datasets").glob("*.pth"):
            ds = torch.load(p, map_location="cpu", weights_only=False)
            for a in ds["annotations"]:
                a["ann_feats"] = torch.randn(512)
            torch.save(ds,p)
        run(GATE/"assemble_datasets.py", "audit", "--output-dir", out)
        assert read(out/"audit_report.json")["status"] == "ok"
        maps = torch.tensor([[[.7,.2,.1],[.1,.5,.4]]])
        count, area = active_mass(maps, torch.tensor([[0,1,1,1,0]]))
        assert count.item() == 2 and area.item() == 1
        shutil.copyfile(CONFIG, out/CONFIG.name)
        (out/"heads").mkdir()
        (out/"weights").mkdir()
        for item in images[:10]:
            item["self_attn_maps"] = torch.rand(12, 1024).softmax(-1)
        torch.save(dict(images=images[:10]), out/"heads/maps.pth")
        with patch.dict(sys.modules, clip=fake):
            from src.model import ProjectionLayer
            proj = ProjectionLayer.from_config(str(CONFIG))
            torch.save(proj.state_dict(), out/"weights/vitb_mlp_infonce_s123_hybrid_new.pth")
            heads(out, 123, "hybrid_new", None, None)
        assert len(read(out/"heads/s123_hybrid_new.json")) == 2
        for seed in (123,456):
            for j,arm in enumerate(ARMS):
                write(out/f"segmentation/pamr0/seed_{seed}/{arm}/voc20/result.json", {"miou": 40+j})
        results(out, [123,456], ARMS, 0, ["voc20"])
        with (out/"summary/pamr0_paired_delta.csv").open(encoding="utf-8-sig") as f:
            deltas = list(csv.DictReader(f))
        assert len(deltas) == 12 and float(deltas[-1]["avg"]) == 7
    print("PASS: 8 arms, exact match, gate, B4, injection, split isolation, assembly and audit")


if __name__ == "__main__":
    main()

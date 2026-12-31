"""Small CPU test. Real projection/loss/training, synthetic frozen features and scores."""
import csv
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
import yaml
import run as r
import rd_data as d
from src import train_util
from src.model import ProjectionLayer


def main():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    os.chdir(r.ROOT)
    Path("outputs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="outputs") as tmp:
        out = Path(tmp).resolve()
        img = out/"train2014"
        img.mkdir()
        rows = []
        for i in range(8):
            (img/f"COCO_train2014_{i:012d}.jpg").touch()
            rows.append(dict(image_id=i,raw_captions=[f"a{i}-{j}" for j in range(5+(i%3))],
                             rich_diversity_captions=[f"b{i}-{j}" for j in range(5)]))
        d.write(out/"full.json",rows)
        for bad in [rows+[rows[0]], [dict(rows[0],rich_diversity_captions=["X"]*4)],
                    [dict(rows[0],raw_captions=[""]*5)]]:
            d.write(out/"bad.json",bad)
            try:
                d.records(out/"bad.json")
            except ValueError:
                continue
            raise AssertionError("Accepted invalid input")
        d.save(out/"val.pth",dict(images=[dict(id=23,avg_self_attn_out=torch.randn(768))],
                annotations=[dict(id=j,image_id=23,ann_feats=torch.randn(512)) for j in range(5)]))
        def fake_extract(args,log,**kw):
            data = d.load(args[args.index("--ann_path")+1])
            for x in data["images"]:
                x["disentangled_self_attn"] = torch.randn(12,768)
            for x in data["annotations"]:
                assert int(x["caption"].split("-")[1]) < 5
                x["ann_feats"] = torch.randn(512).half()
            d.save(args[args.index("--out_path")+1],data)
        with patch.dict(os.environ,dict(DATA_ROOT=str(out),VAL_FEATURES=str(out/"val.pth"),
                TRAIN_SOURCE="",SUBSET30_JSON=str(out/"full.json"),JSON_PATH=str(out/"full.json"))):
            inputs = d.audit(out,8)
            with patch.object(d,"run",fake_extract):
                d.prepare(out,inputs)
            d.prepare(out,inputs)
            assert d.read(out/"audit.json")["dropped_extra_raw"]==7
            assert len(d.read(out/"image_ids.json"))==8
        cfg = yaml.safe_load(d.CFG.read_text())
        cfg["train"].update(num_epochs=1,batch_size=16)
        test_cfg = out/"smoke.yaml"
        test_cfg.write_text(yaml.safe_dump(cfg))
        def local(*args,**kw):
            kw["num_workers"] = 0
            return torch.utils.data.DataLoader(*args,**kw)
        with patch.object(train_util,"DataLoader",local),patch.object(r,"CFG",test_cfg):
            r.train(out,[123],d.ARMS,"cpu")
            r.analyze(out,[123],d.ARMS,"cpu")
            m = ProjectionLayer.from_config(cfg["model"])
            m.load_state_dict(d.load(r.weight(out,"raw",123)))
            v = d.load(out/"cache/heads.pt")
            t = d.load(out/"cache/raw.pt")
            _, ids = m(v.repeat_interleave(5,dim=0),t.reshape(-1,512),return_index=True)
            ref = sum(len(set(row)) for row in ids.view(-1,5).tolist())/8
            assert ref == d.read(out/"heads/seed123/raw_on_raw.json")["unique_heads"]
        for a,score in zip(d.ARMS,[22,24]):
            for b in r.BENCH:
                d.write(r.result_path(out,0,123,a,b),dict(benchmark=b,miou=score,
                        checkpoint_sha256=d.digest(r.weight(out,a,123))))
        r.summary(out,[123,456],[0,1])
        with (out/"summary/paired.csv").open(encoding="utf-8-sig") as f:
            stats = list(csv.DictReader(f))
        assert float(stats[4]["delta_mean"])==2.0 and stats[4]["delta_sd"]==""
        assert stats[4]["n_paired"]=="1" and stats[-1]["delta_mean"]==""
        print("CPU smoke passed. Synthetic inputs and metrics only.")


if __name__ == "__main__":
    main()

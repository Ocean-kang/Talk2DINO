"""CPU test with synthetic metadata/features; no model download or GPU."""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data'))
import prepare_data as p

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); img=root/'train2014'; img.mkdir(); out=root/'out'
        rows=[]
        for i in range(2000):
            (img/f'COCO_train2014_{i:012d}.jpg').touch()
            rows.append(dict(image_id=i,raw_captions=['raw '+str(k) for k in range(6 if i==0 else 5)],rich_diversity_captions=['rich '+str(k) for k in range(5)]))
        j=root/'input.json'; j.write_text(json.dumps(rows))
        a=argparse.Namespace(json_path=j,image_dir=img,out_root=out,expected_images=2000,sample_seed=2026,skip_existing=1)
        p.source(a); p.source(a); p.manifests(a)
        s=out/'source'; ids=p.read_json(s/'source_manifest.json')['image_ids']; small=p.read_json(out/'manifests/1k.json')['image_ids']; large=p.read_json(out/'manifests/2k.json')['image_ids']; assert small==large[:1000]==ids[:1000]
        assert p.read_json(s/'caption_quality.json')['raw_anomalies']==[{'image_id':0,'count':6}]
        vision=p.load(s/'source_images.pth'); head=torch.zeros(12,768); avg=torch.zeros(768)
        for im in vision['images']: im.update(disentangled_self_attn=head,avg_self_attn_out=avg)
        p.save(vision,s/'dino_30k.pth')
        for arm in ('raw','rich'):
            t=p.load(s/f'{arm}_base.pth'); feat=torch.zeros(512)
            for an in t['annotations']: an['ann_feats']=feat
            p.save(t,s/f'{arm}_text.pth'); p.materialize(argparse.Namespace(out_root=out,scale='1k',arm=arm))
            d=p.load(out/f'work/1k/train_{arm}.pth'); assert [i['id'] for i in d['images']]==small; assert len(d['annotations'])==5000; assert all(an['caption'].startswith(arm) for an in d['annotations']); assert all(an['caption']!='raw 5' for an in d['annotations'])
        for pamr in (0,1):
            for arm,v in [('raw',10),('rich',12)]:
                f=out/f'segmentation/pamr{pamr}/1k/{arm}/seed123/voc20/segmentation_results.json'; p.write_json({'voc20':v+pamr},f)
        analysis=Path(__file__).resolve().parents[1]/'analysis'
        subprocess.run([sys.executable,str(analysis/'collect_scale_results.py'),'--out-root',str(out),'--scales','1k 2k','--seeds','123','--benchmarks','voc20','--pamr','both'],check=True)
        import csv
        with (out/'summary/delta_mean_std.csv').open() as f: ds=list(csv.DictReader(f)); assert len(ds)==2 and all(float(r['mean_delta'])==2 and r['std_delta']=='' for r in ds)
        subprocess.run([sys.executable,str(analysis/'plot_scale_sensitivity.py'),'--summary-dir',str(out/'summary')],check=True)
        assert len(list((out/'summary/plots').rglob('*.png')))==4
        print('[PASS] source, caption policy, nested sampling, feature packing, paired summaries, PAMR-separated plots')
if __name__=='__main__': main()

#!/usr/bin/env python3
"""Run original evaluator; redirect its metrics writer without changing repository files."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch.distributed as dist

ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
seg=ROOT/'src/open_vocabulary_segmentation'
sys.path.insert(0,str(seg)); sys.path.insert(1,str(ROOT))
spec=importlib.util.spec_from_file_location('_dcs_original_seg_main',seg/'main.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

def write_result(miou,proj_name,bench,result_dir,logger):
    if dist.is_initialized() and dist.get_rank()!=0: return
    path=Path(os.environ['DCS_METRICS_PATH']); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps({'miou':float(miou),'benchmark':str(bench),'weight':str(proj_name)},indent=2)); tmp.replace(path)
    logger.info(f'DCS isolated metrics saved at {path}')

module.log_results=write_result
module.main()

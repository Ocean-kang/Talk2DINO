"""Redirect only the original evaluator's hardcoded weight and result locations."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
weight = Path(os.environ["HCR_WEIGHT"]).resolve()
result = Path(os.environ["HCR_RESULT"]).resolve()
assert (ROOT / "outputs").resolve() in weight.parents and (ROOT / "outputs").resolve() in result.parents
assert weight.is_file()
seg = ROOT / "src/open_vocabulary_segmentation"
sys.path[:0] = [str(seg), str(ROOT)]
# Preserve the original evaluation code and configs, only redirect its hardcoded path.
orig = torch.load


def load(path, *args, **kwargs):
    if isinstance(path, (str, os.PathLike)) and Path(path) == Path("weights/hcr_external.pth"):
        path = weight
    return orig(path, *args, **kwargs)


torch.load = load
spec = importlib.util.spec_from_file_location("hcr_original_eval", seg / "main.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def log_results(miou, proj_name, bench, result_dir, logger):
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(
        json.dumps({"benchmark": str(bench), "miou": float(miou), "weight": str(weight)}, indent=2)
    )
    logger.info(f"Saved results at {result}")


m.log_results = log_results
m.main()

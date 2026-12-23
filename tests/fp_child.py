"""Child: print the run-config fingerprint of the source tree given as argv[1] (optional argv[2] = extra sys.path dir, argv[3] = dataset dir)."""

import json
import sys

tree = sys.argv[1]
extra = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
dsdir = sys.argv[3] if len(sys.argv) > 3 else tree + "/benchmarks/datasets/v2"
sys.path[:0] = [p for p in (extra, tree + "/src", tree) if p]
from benchmarks.cost_tracker import load_pricing
from benchmarks.evaluator import build_strategies
from benchmarks.loader import load_dataset
from benchmarks.run_config import build_run_config, config_fingerprint

ds = load_dataset(dsdir)
pricing = load_pricing()
keys = {"groq": "k"}
st = build_strategies(["single", "majority", "weighted", "adaptive"], keys, pricing, ds.path, seed=1)
cfg = build_run_config(ds, st, mock=True, seed=1, include_image=True, pricing=pricing, keys=keys, domain_source="classifier", share_responses=False)
print(json.dumps({"fp": config_fingerprint(cfg), "cfg": cfg}))

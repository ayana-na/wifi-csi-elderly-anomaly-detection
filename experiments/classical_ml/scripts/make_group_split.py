"""Two jobs:
 1) --make : write a PROVISIONAL group split file (preview only; the official one is Anthony's).
 2) --check FILE : verify a split file (e.g. Anthony's): every clip assigned, no group on both sides, class/group counts.
Needs only groups.csv (no signal data)."""
import argparse
import numpy as np, pandas as pd
from _common import *  # noqa  (path setup)
from wifisense_ml.groups import load_groups_table, provisional_roles, PARTS

ap = argparse.ArgumentParser()
ap.add_argument("--groups-csv", required=True)
ap.add_argument("--make", default=None, help="output path for a provisional split csv")
ap.add_argument("--check", default=None, help="split csv to verify")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
g = load_groups_table(a.groups_csv)
g["pooled"] = g.original_part.map({"train": 0, "val": 3977, "test": 3977 + 496}) + g.clip_index_in_file
g = g.sort_values("pooled").reset_index(drop=True)
if a.make:
    role = provisional_roles(g.label.values, g.group.values, a.seed)
    out = g[["original_part", "clip_index_in_file"]].copy(); out["split"] = role
    out.to_csv(a.make, index=False); print("wrote", a.make); split = pd.Series(role)
if a.check:
    s = pd.read_csv(a.check); m = g.merge(s, on=["original_part", "clip_index_in_file"], how="left")
    assert m.split.notna().all() and len(s) == len(g), "split file must cover every clip exactly once"
    split = m.split
if a.make or a.check:
    g["split"] = split.values
    leak = g.groupby("group").split.nunique(); print("groups on both sides:", int((leak > 1).sum()), "(must be 0)")
    print(g.groupby("split").agg(clips=("group", "size"), groups=("group", "nunique")))
    print(pd.crosstab(g.label, g.split))
    if (leak > 1).any(): raise SystemExit("LEAK FOUND")
    print("OK: no recording is on both sides.")

"""Sanity-check Anthony's split files WITHOUT any signal data. Prints PASS/FAIL per check and flags stale .npz files.
  python scripts/check_official_split.py --xlsx Group_with_Splits.xlsx [--locked-npz locked_test_indices.npz] [--split-npz split_indices.npz]"""
import argparse
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--xlsx", required=True); ap.add_argument("--locked-npz"); ap.add_argument("--split-npz")
a = ap.parse_args()
m = pd.read_excel(a.xlsx, sheet_name="Group_with_Splits"); ok = True
def chk(name, cond, info="", fail_hint=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info, "" if cond else fail_hint)
pos = m.original_part.map({"train": 0, "val": 3977, "test": 4473}) + m.clip_index_in_file
chk("4973 clips, file order = pooled order (train, val, test)", len(m) == 4973 and (pos.values == np.arange(4973)).all())
g = m.groupby("group")
chk("no group in two CV folds", (g.cv_fold.nunique() == 1).all())
chk("no group shared by dev and locked test", (g.stage.nunique() == 1).all())
chk("no group in two default partitions", (g.default_partition.nunique() == 1).all())
chk("groups: 556 total", m.group.nunique() == 556, f"dev={m[m.stage=='dev'].group.nunique()} locked={m[m.stage=='locked_test'].group.nunique()}")
print(m.default_partition.value_counts().to_dict(), "| folds:", m.cv_fold.value_counts().sort_index().to_dict())
lock = set(np.where(m.default_partition == "locked_test")[0])
if a.locked_npz:
    z = np.load(a.locked_npz); chk("locked_test_indices.npz == xlsx locked set", lock == set(z["locked_test_idx"]), f"({len(z['locked_test_idx'])} clips)")
if a.split_npz:
    z = np.load(a.split_npz)
    chk("split_indices.npz locked set == xlsx", lock == set(z["locked_test_idx"]), f"(npz has {len(z['locked_test_idx'])}, overlap {len(lock & set(z['locked_test_idx']))})", "-> this npz is stale/different: do not use it, ask Anthony")
    chk("split_indices.npz cv_fold == xlsx", (z["cv_fold"] == m.cv_fold.values).all(), f"(agreement {(z['cv_fold']==m.cv_fold.values).mean():.0%})")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED - do not use the failing file; ask Anthony which is canonical")

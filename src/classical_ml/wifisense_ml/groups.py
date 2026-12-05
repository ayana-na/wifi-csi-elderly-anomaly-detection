"""Group-aware splitting (instructor comments 1-2; Perla's groups.csv).
groups.csv columns: clip_index_in_file, original_part (train/val/test), label, group.
A "group" ~ one original recording. Clips of one group share ~80% of their time steps, so a group must never be
on both sides of a train/test boundary."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PARTS = ("train", "val", "test")


def load_groups_table(path):
    g = pd.read_csv(path)
    miss = {"clip_index_in_file", "original_part", "label", "group"} - set(g.columns)
    if miss:
        raise ValueError(f"{path}: missing columns {miss}")
    return g


def attach_groups(d, groups_csv):
    g = load_groups_table(groups_csv)
    for p in PARTS:
        sub = g[g.original_part == p].sort_values("clip_index_in_file")
        y = d[f"y_{p}"]
        if len(sub) != len(y) or not (sub.clip_index_in_file.values == np.arange(len(y))).all():
            raise ValueError(f"groups.csv does not match the '{p}' files (row count/order)")
        if not (sub.label.values == y).all():
            raise ValueError(f"labels in groups.csv differ from y_{p}: wrong file or wrong order")
        d[f"g_{p}"] = sub.group.values.astype(np.int64)
    return d


def pool(d):
    X = np.concatenate([d[f"X_{p}"] for p in PARTS]); y = np.concatenate([d[f"y_{p}"] for p in PARTS])
    g = np.concatenate([d[f"g_{p}"] for p in PARTS])
    return X, y, g


def _pool_folds(d):
    return np.concatenate([d[f"f_{p}"] for p in PARTS]) if "f_train" in d else None


def rebuild(d, role):
    """role: array of 'train'/'val'/'test' per pooled row -> new data dict (original arrays are released)."""
    X, y, g = pool(d); f = _pool_folds(d)
    out = {}
    for p in PARTS:
        m = role == p
        out[f"X_{p}"], out[f"y_{p}"], out[f"g_{p}"] = X[m], y[m], g[m]
        out[f"pos_{p}"] = np.where(m)[0]            # row in groups.csv / pooled order (train, val, test)
        if f is not None:
            out[f"f_{p}"] = f[m]
    return out


def pos_to_part_index(pos, sizes=(3977, 496, 500)):
    """pooled position -> (original_part, clip_index_in_file) as in groups.csv"""
    pos = np.asarray(pos); edges = np.cumsum((0,) + tuple(sizes))
    part = np.searchsorted(edges, pos, side="right") - 1
    return np.array(PARTS)[part], pos - edges[part]


def provisional_roles(y, g, seed=0):
    """PROVISIONAL split for previewing (NOT the official one - that is Anthony's):
    ~16.7% of groups -> locked test, ~16.7% -> val, ~66.7% -> train; stratified by label, whole groups only."""
    role = np.full(len(y), "train", dtype=object)
    rest, test = next(iter(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)))
    role[test] = "test"
    r2, v2 = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=seed + 1).split(np.zeros(len(rest)), y[rest], g[rest])))
    role[rest[v2]] = "val"
    return role


def roles_from_file(d, split_file):
    """Anthony's split file: CSV with columns original_part, clip_index_in_file, split(train/val/test)."""
    df = pd.read_csv(split_file)
    col = "split" if "split" in df.columns else ("role" if "role" in df.columns else None)
    if col is None or not {"original_part", "clip_index_in_file"} <= set(df.columns):
        raise ValueError("split file needs columns: original_part, clip_index_in_file, split")
    off, o = {}, 0
    for p in PARTS:
        off[p] = o; o += len(d[f"y_{p}"])
    pos = df.original_part.map(off).values + df.clip_index_in_file.values
    role = np.full(o, None, dtype=object)
    role[pos] = df[col].values
    if (role == None).any() or not set(role) <= set(PARTS):   # noqa: E711
        raise ValueError("split file must assign every clip (4973) to train/val/test")
    return role


OFFICIAL_COUNTS = dict(train=3181, val=801, test=991)   # Group_with_Splits.xlsx (Anthony): folds 1-4 / fold 0 / locked


def roles_official(d, path):
    """Anthony's official split: Group_with_Splits.xlsx (sheet Group_with_Splits) or a CSV export with columns
    original_part, clip_index_in_file, default_partition (train/val/locked_test), cv_fold (-1 = locked test)."""
    df = pd.read_excel(path, sheet_name="Group_with_Splits") if str(path).lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    need = {"original_part", "clip_index_in_file", "default_partition", "cv_fold"}
    if need - set(df.columns):
        raise ValueError(f"official split file needs columns {need}")
    off, o = {}, 0
    for p in PARTS:
        off[p] = o; o += len(d[f"y_{p}"])
    pos = df.original_part.map(off).values + df.clip_index_in_file.values
    if len(df) != o or len(set(pos)) != o:
        raise ValueError("official split file must cover each of the 4973 clips exactly once")
    role = np.full(o, None, dtype=object); fold = np.zeros(o, int)
    role[pos] = df.default_partition.replace({"locked_test": "test"}).values; fold[pos] = df.cv_fold.values
    if not set(role) <= set(PARTS):
        raise ValueError(f"unexpected default_partition values: {set(role)}")
    for p in PARTS:                                    # keep folds aligned with each original part
        d[f"f_{p}"] = fold[off[p]: off[p] + len(d[f"y_{p}"])]
    return role


def check_official(d):
    """Extra checks for the official split: no group across CV folds or between dev and locked test."""
    f = np.concatenate([d["f_train"], d["f_val"]]); g = np.concatenate([d["g_train"], d["g_val"]])
    gf = pd.DataFrame(dict(g=g, f=f)).groupby("g").f.nunique()
    assert (gf == 1).all(), "a group appears in more than one CV fold"
    assert (f >= 0).all() and (np.concatenate([d["f_test"]]) == -1).all(), "fold labels inconsistent with locked test"
    got = {p: len(d[f"y_{p}"]) for p in PARTS}
    if got != OFFICIAL_COUNTS:
        print(f"[split] WARNING sizes {got} differ from the official {OFFICIAL_COUNTS}")
    print(f"[split] official split OK: dev groups={len(set(g))}, locked-test groups={len(set(d['g_test']))}, folds={sorted(set(f))}")


def check_no_leak(d, verbose=True):
    sets = {p: set(d[f"g_{p}"]) for p in PARTS}
    bad = {(a, b): len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if verbose:
        print("[split] groups per part:", {p: len(s) for p, s in sets.items()}, "| shared groups:", bad)
        for p in PARTS:
            print(f"[split] {p:5s} clips={len(d[f'y_{p}']):5d} per-class={np.bincount(d[f'y_{p}'], minlength=7).tolist()}")
    if any(bad.values()):
        raise SystemExit(f"LEAK: groups appear on both sides of the split: {bad}")
    return True


def apply_split(d, mode="original", groups_csv=None, split_file=None, seed=0):
    d["split_desc"] = "original released split (LEAKY: ~80% of val/test rows are in train)"
    if mode == "original":
        if groups_csv:
            attach_groups(d, groups_csv)
        return d
    if not groups_csv:
        raise SystemExit("--groups-csv is required for --split provisional/file")
    attach_groups(d, groups_csv)
    _, y, g = pool(d)
    if mode == "provisional":
        role = provisional_roles(y, g, seed); desc = f"PROVISIONAL group split (seed {seed}), not the official split"
    elif mode == "official":
        if not split_file:
            raise SystemExit("--split-file (Group_with_Splits.xlsx) is required for --split official")
        role = roles_official(d, split_file); desc = "OFFICIAL group split (Anthony): train = folds 1-4, val = fold 0, test = LOCKED (104 groups)"
    elif mode == "file":
        if not split_file:
            raise SystemExit("--split-file is required for --split file")
        role = roles_from_file(d, split_file); desc = f"group split from file {split_file}"
    else:
        raise ValueError(mode)
    d = rebuild(d, role); d["split_desc"] = desc
    check_no_leak(d)
    if mode == "official":
        check_official(d)
    return d

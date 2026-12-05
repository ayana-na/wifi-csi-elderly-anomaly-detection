import sys
from pathlib import Path
import pathlib
# Windows default encoding (cp1252) cannot write symbols such as the not-equal sign: always use UTF-8 for text files
_w, _r = pathlib.Path.write_text, pathlib.Path.read_text
def _wt(self, data, encoding=None, errors=None, **kw):
    return _w(self, data, encoding=encoding or "utf-8", errors=errors, **kw)


def _rt(self, encoding=None, errors=None, **kw):
    return _r(self, encoding=encoding or "utf-8", errors=errors, **kw)


pathlib.Path.write_text, pathlib.Path.read_text = _wt, _rt


def _find_pkg():
    """Standalone project (src/wifisense_ml) OR team repo (src/classical_ml/wifisense_ml)."""
    for parent in Path(__file__).resolve().parents:
        for cand in (parent / "src", parent / "src" / "classical_ml"):
            if (cand / "wifisense_ml").is_dir():
                return cand
    raise SystemExit("wifisense_ml package not found next to these scripts")


sys.path.insert(0, str(_find_pkg()))
import matplotlib
matplotlib.use("Agg")


def add_split_args(ap):
    ap.add_argument("--split", choices=["original", "provisional", "file", "official"], default="original",
                    help="official = Anthony's Group_with_Splits.xlsx (USE THIS); original = released leaky split; provisional = my preview; file = simple csv split")
    ap.add_argument("--groups-csv", default=None, help="Perla's groups.csv")
    ap.add_argument("--split-file", default=None, help="official: Group_with_Splits.xlsx ; file: CSV original_part, clip_index_in_file, split")
    ap.add_argument("--split-seed", type=int, default=0)


def get_data(a):
    from wifisense_ml.data_io import load_ut_har
    from wifisense_ml.groups import apply_split
    d = apply_split(load_ut_har(a.data_root), a.split, a.groups_csv, a.split_file, a.split_seed)
    print("[split]", d["split_desc"])
    return d

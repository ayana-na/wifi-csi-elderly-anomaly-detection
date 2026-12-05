"""Copy this project into the TEAM REPO layout (does NOT run git; you commit/push yourself).
  python scripts/pack_for_repo.py --repo D:/wifi-csi-elderly-anomaly-detection [--dry-run]
Layout created:
  src/classical_ml/wifisense_ml/            library
  experiments/classical_ml/{scripts,results,README.md,requirements.txt,REPO_USAGE.md}
  reports/figures/classical_ml/             T7 figures + T6 noise chart
  reports/tables/classical_ml/              RESULTS_SUMMARY.md, REPRODUCIBILITY.md + key CSVs
  models/classical_ml/                      saved final pipelines (.joblib + .json)
Refuses to run if the repo is on main/master. Never copies raw data or big files."""
import argparse, shutil
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--allow-main", action="store_true", help="(don't) copy while on main")
a = ap.parse_args()
proj = Path(__file__).resolve().parents[1]; repo = Path(a.repo)
head = repo / ".git" / "HEAD"
if not head.exists():
    raise SystemExit(f"{repo} is not a git repo (no .git). Clone it first.")
branch = head.read_text().strip().split("/", 2)[-1] if head.read_text().startswith("ref:") else "(detached)"
print("repo branch:", branch)
if branch in ("main", "master") and not a.allow_main:
    raise SystemExit("You are on main! Run:  git checkout -b jad/classical-ml-eda-stats   then retry.")
BAD = ("X_", "y_")
copied = []


def cp(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.exists():
        print("  (missing, skipped)", src); return
    files = [src] if src.is_file() else [f for f in src.rglob("*") if f.is_file()]
    for f in files:
        if "__pycache__" in f.parts or f.suffix in (".pyc", ".npy", ".zip") or f.stat().st_size > 20_000_000 \
           or (f.name.startswith(BAD) and f.suffix == ".csv" and "results" not in f.parts):
            continue
        t = dst / f.relative_to(src) if src.is_dir() else dst
        copied.append((f, t))
        if not a.dry_run:
            t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)


R = proj / "results"
cp(proj / "src" / "wifisense_ml", repo / "src" / "classical_ml" / "wifisense_ml")
cp(proj / "scripts", repo / "experiments" / "classical_ml" / "scripts")
for d in ("t6_official", "t6_original", "t11_cv", "t7", "t7_antenna", "summary"):
    cp(R / d, repo / "experiments" / "classical_ml" / "results" / d)
cp(proj / "README.md", repo / "experiments" / "classical_ml" / "README.md")
cp(proj / "docs", repo / "experiments" / "classical_ml" / "docs")
cp(R / "models", repo / "models" / "classical_ml")
cp(proj / "requirements.txt", repo / "experiments" / "classical_ml" / "requirements.txt")
cp(R / "t7" / "figures", repo / "reports" / "figures" / "classical_ml")
cp(R / "t6_official" / "t6_noise_robustness.png", repo / "reports" / "figures" / "classical_ml" / "t6_noise_robustness.png")
cp(R / "t11_cv" / "t11_cv_confusion_selected.png", repo / "reports" / "figures" / "classical_ml" / "t11_cv_confusion_selected.png")
cp(R / "t7_antenna" / "antenna_ablation.png", repo / "reports" / "figures" / "classical_ml" / "antenna_ablation.png")
cp(R / "t7" / "figures" / "pca_level_outliers.png", repo / "reports" / "figures" / "classical_ml" / "pca_level_outliers.png")
tab = repo / "reports" / "tables" / "classical_ml"
for rel in ("summary/RESULTS_SUMMARY.md", "t6_official/t6_comparison_val.csv", "t6_original/t6_comparison_val.csv", "t11_cv/t11_cv_summary.csv",
            "t11_cv/t11_cv_pairwise.csv", "t11_cv/t11_cv_pairwise_selected.csv", "t11_cv/t11_cv_per_class.csv", "t11_cv/t11_cv_fall_recall.csv",
            "t7/feature_set_comparison_val.csv", "t7/band_analysis.csv", "t7/pca_level_outliers.csv", "t7_antenna/antenna_ablation_summary.csv", "summary/REPRODUCIBILITY.md"):
    cp(R / rel, tab / (Path(rel).parent.name + "_" + Path(rel).name if Path(rel).name not in ("RESULTS_SUMMARY.md", "REPRODUCIBILITY.md") else Path(rel).name))
usage = """# Using this folder inside the team repo
Run from `experiments/classical_ml` (the scripts find `src/classical_ml/wifisense_ml` by themselves).
Split files already live in the repo - do not copy them again. ADJUST these two paths to the real file names:
  --split-file ..\\..\\splits\\group_aware_split\\Group_with_Splits.xlsx
  --groups-csv ..\\..\\splits\\group_analysis\\groups.csv
Example:
  python scripts\\t6_classical_models.py --data-root "D:\\UT_HAR" --split official --split-file <above> --groups-csv <above> --out results\\t6_official
Raw data is never stored in the repo. Needs openpyxl, scipy, scikit-learn, pandas, matplotlib (see requirements.txt).
The final locked-test run needs --final --freeze-confirmed and only after the Dec 12 freeze.
"""
if not a.dry_run:
    (repo / "experiments" / "classical_ml" / "REPO_USAGE.md").write_text(usage)
print(f"{'WOULD copy' if a.dry_run else 'Copied'} {len(copied)} files. Now:  cd {repo}  &&  git status")

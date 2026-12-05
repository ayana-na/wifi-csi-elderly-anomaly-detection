# Pushing to the team repo WITHOUT touching main
Repo: https://github.com/ayana-na/wifi-csi-elderly-anomaly-detection.git
1. Install Git (git-scm.com), then in a terminal OUTSIDE the project: `git clone https://github.com/ayana-na/wifi-csi-elderly-anomaly-detection.git` and `cd wifi-csi-elderly-anomaly-detection`. Look at the folders/README; ask Aya where code should live.
2. Create YOUR branch before changing anything: `git checkout -b jad/classical-ml-eda-stats` (check with `git branch`: a star must be on your branch, not main).
3. Copy in the contents of wifi_capstone_ml as a subfolder `classical_ml_eda/` (including results/, but NOT the raw data).
4. `git status` then `git add classical_ml_eda` then `git commit -m "T6/T7/T11: classical models, feature exploration, grouped CV"`.
5. `git push -u origin jad/classical-ml-eda-stats`
6. On GitHub open the repo, click "Compare & pull request", base = main, and ask Aya to review. Do NOT click Merge yet.
Later updates: stay on your branch, `git add`, `git commit`, `git push`. To get others' work: `git fetch origin` then `git merge origin/main` while on your branch.
If login fails use a Personal Access Token (GitHub > Settings > Developer settings). Never commit X_*.csv / y_*.csv / zip files (.gitignore blocks them).

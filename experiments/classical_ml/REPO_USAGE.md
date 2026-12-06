# Using this folder inside the team repo
Run from `experiments/classical_ml` (the scripts find `src/classical_ml/wifisense_ml` by themselves).
Split files already live in the repo - do not copy them again. ADJUST these two paths to the real file names:
  --split-file ..\..\splits\group_aware_split\Group_with_Splits.xlsx
  --groups-csv ..\..\splits\group_analysis\groups.csv
Example:
  python scripts\t6_classical_models.py --data-root "D:\UT_HAR" --split official --split-file <above> --groups-csv <above> --out results\t6_official
Raw data is never stored in the repo. Needs openpyxl, scipy, scikit-learn, pandas, matplotlib (see requirements.txt).
The final locked-test run needs --final --freeze-confirmed and only after the Dec 12 freeze.

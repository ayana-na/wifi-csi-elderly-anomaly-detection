# Final run order after Aya's review (Windows, from the project root, one line each)
Before you start:
- If your extracted UT-HAR data is NOT in D:\UT_HAR, change that path in every command below to your real folder (the one that contains the data and label folders).
- The two split files are already inside the project (inputs\Group_with_Splits.xlsx and inputs\groups.csv), so those parts of the commands stay as they are.
- Run all commands from the project root, e.g. D:\wifi_capstone_ml.

1. Grouped CV with ALL configs + per-class + selected configs (slow; saves out-of-fold predictions):
   python scripts\t11_stats.py cv --data-root "D:\UT_HAR" --split official --split-file inputs\Group_with_Splits.xlsx --groups-csv inputs\groups.csv --out results\t11_cv --selected-from results\t6_official\t6_comparison_val.csv
   (later changes to tables/wording do NOT need refitting:  add  --reuse-oof results\t11_cv\t11_cv_oof_predictions.npz )
2. T7 again (adds the PCA outlier check):
   python scripts\t7_feature_exploration.py --data-root "D:\UT_HAR" --split official --split-file inputs\Group_with_Splits.xlsx --groups-csv inputs\groups.csv --out results\t7
3. Antenna ablation (time allowing):
   python scripts\t7_antenna_ablation.py --data-root "D:\UT_HAR" --split official --split-file inputs\Group_with_Splits.xlsx --groups-csv inputs\groups.csv --out results\t7_antenna
4. Save the final pipelines (trains each selected config once):
   python scripts\t6_save_models.py --data-root "D:\UT_HAR" --split official --split-file inputs\Group_with_Splits.xlsx --groups-csv inputs\groups.csv --selected-from results\t6_official\t6_comparison_val.csv --out results\models
5. Reproducibility file, then summary:
   python scripts\make_reproducibility.py --t6-official results\t6_official --t6-original results\t6_original --t11-cv results\t11_cv --t7 results\t7 --out results\summary
   python scripts\make_summary.py --t6-original results\t6_original --t6-official results\t6_official --t11-cv results\t11_cv --t7 results\t7 --t7-antenna results\t7_antenna --out results\summary --branch jad/classical-ml-eda-stats
6. Send reply_to_aya.txt (in results\summary), then pack and push (docs\GIT_GUIDE.md). NEVER run --final before the Dec 12 freeze.

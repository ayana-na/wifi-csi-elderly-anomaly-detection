# Antenna ablation (grouped CV, development groups only)

Features both+smooth/aug. `mean_change_vs_all` = per-fold change in macro-F1 vs using all antennas. A small change means the other antennas can compensate; a large permutation-importance drop alone does not show an antenna is necessary.

| model | variant | n_features | level | noise | F1_mean | F1_sd | mean_change_vs_all | change_sd |
|---|---|---|---|---|---|---|---|---|
| RF | all | 360 | 0 | 0.000 | 0.848 | 0.028 | 0.000 | 0.000 |
| RF | all | 360 | 1 | 0.150 | 0.805 | 0.023 | 0.000 | 0.000 |
| RF | noA0 | 240 | 0 | 0.000 | 0.825 | 0.032 | -0.024 | 0.022 |
| RF | noA0 | 240 | 1 | 0.150 | 0.736 | 0.027 | -0.070 | 0.009 |
| RF | noA1 | 240 | 0 | 0.000 | 0.821 | 0.015 | -0.027 | 0.023 |
| RF | noA1 | 240 | 1 | 0.150 | 0.740 | 0.016 | -0.066 | 0.031 |
| RF | noA2 | 240 | 0 | 0.000 | 0.823 | 0.033 | -0.026 | 0.012 |
| RF | noA2 | 240 | 1 | 0.150 | 0.784 | 0.029 | -0.021 | 0.009 |
| SVM | all | 360 | 0 | 0.000 | 0.899 | 0.023 | 0.000 | 0.000 |
| SVM | all | 360 | 1 | 0.150 | 0.861 | 0.015 | 0.000 | 0.000 |
| SVM | noA0 | 240 | 0 | 0.000 | 0.853 | 0.016 | -0.046 | 0.021 |
| SVM | noA0 | 240 | 1 | 0.150 | 0.753 | 0.021 | -0.108 | 0.020 |
| SVM | noA1 | 240 | 0 | 0.000 | 0.857 | 0.026 | -0.042 | 0.022 |
| SVM | noA1 | 240 | 1 | 0.150 | 0.790 | 0.021 | -0.072 | 0.013 |
| SVM | noA2 | 240 | 0 | 0.000 | 0.861 | 0.031 | -0.039 | 0.013 |
| SVM | noA2 | 240 | 1 | 0.150 | 0.808 | 0.023 | -0.053 | 0.013 |
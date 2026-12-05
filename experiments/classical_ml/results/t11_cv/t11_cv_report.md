# T11 grouped cross-validation (whole recordings never split across folds)

Split: OFFICIAL group split (Anthony): train = folds 1-4, val = fold 0, test = LOCKED (104 groups)

CV pool = development data only: 452 groups, 3982 clips (train + validation of the official split). Locked-test groups excluded: 104 groups, 991 clips; group overlap with the CV pool = 0 (asserted). The locked-test arrays were deleted from memory before any model was fitted.

- Official 5 folds over the development groups; the locked test set is not used.
- `fold_CI` = t-interval of the mean over folds. `pooled_*` = out-of-fold predictions pooled, 95% CI by resampling whole groups.
- Configs were chosen on validation (selection-biased); this CV is the main result.
- Comparisons: 95% CI, Bonferroni-adjusted CI for the comparisons in each table, Holm-adjusted p-values. 'No evidence of a difference' does not mean equal.
- Simulated noise only; no claim about a new room, person or device.

## Per-model results

| model | features | train | level | noise | folds | F1_mean | F1_sd | fold_CI_lo | fold_CI_hi | F1_min | F1_max | pooled_F1 | pooled_group_boot_lo | pooled_group_boot_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RF | dyn+smooth | aug | 0 | 0.000 | 5 | 0.809 | 0.032 | 0.770 | 0.849 | 0.760 | 0.837 | 0.810 | 0.786 | 0.829 |
| RF | dyn+smooth | aug | 0 | 0.150 | 5 | 0.807 | 0.029 | 0.771 | 0.842 | 0.761 | 0.831 | 0.807 | 0.784 | 0.828 |
| RF | dyn+smooth | aug | 0 | 0.300 | 5 | 0.612 | 0.022 | 0.584 | 0.640 | 0.592 | 0.645 | 0.614 | 0.586 | 0.640 |
| RF | dyn+smooth | aug | 1 | 0.150 | 5 | 0.808 | 0.023 | 0.780 | 0.836 | 0.774 | 0.826 | 0.808 | 0.785 | 0.829 |
| KNN | dyn+smooth | aug | 0 | 0.000 | 5 | 0.820 | 0.038 | 0.773 | 0.867 | 0.764 | 0.861 | 0.820 | 0.797 | 0.839 |
| KNN | dyn+smooth | aug | 0 | 0.150 | 5 | 0.808 | 0.021 | 0.783 | 0.834 | 0.779 | 0.834 | 0.808 | 0.785 | 0.827 |
| KNN | dyn+smooth | aug | 0 | 0.300 | 5 | 0.675 | 0.017 | 0.654 | 0.697 | 0.651 | 0.698 | 0.676 | 0.648 | 0.701 |
| KNN | dyn+smooth | aug | 1 | 0.150 | 5 | 0.807 | 0.021 | 0.781 | 0.833 | 0.776 | 0.828 | 0.807 | 0.784 | 0.826 |
| SVM | dyn+smooth | aug | 0 | 0.000 | 5 | 0.839 | 0.018 | 0.817 | 0.861 | 0.819 | 0.858 | 0.839 | 0.816 | 0.858 |
| SVM | dyn+smooth | aug | 0 | 0.150 | 5 | 0.835 | 0.018 | 0.811 | 0.857 | 0.811 | 0.853 | 0.834 | 0.812 | 0.854 |
| SVM | dyn+smooth | aug | 0 | 0.300 | 5 | 0.798 | 0.016 | 0.778 | 0.818 | 0.779 | 0.817 | 0.798 | 0.774 | 0.818 |
| SVM | dyn+smooth | aug | 1 | 0.150 | 5 | 0.829 | 0.023 | 0.800 | 0.858 | 0.805 | 0.861 | 0.828 | 0.805 | 0.848 |
| HGB | dyn+smooth | aug | 0 | 0.000 | 5 | 0.819 | 0.032 | 0.779 | 0.859 | 0.772 | 0.854 | 0.819 | 0.795 | 0.839 |
| HGB | dyn+smooth | aug | 0 | 0.150 | 5 | 0.820 | 0.032 | 0.780 | 0.859 | 0.777 | 0.853 | 0.820 | 0.796 | 0.842 |
| HGB | dyn+smooth | aug | 0 | 0.300 | 5 | 0.649 | 0.014 | 0.631 | 0.666 | 0.625 | 0.659 | 0.650 | 0.621 | 0.677 |
| HGB | dyn+smooth | aug | 1 | 0.150 | 5 | 0.816 | 0.024 | 0.787 | 0.846 | 0.784 | 0.842 | 0.816 | 0.792 | 0.837 |
| RF | dyn+smooth | plain | 0 | 0.000 | 5 | 0.798 | 0.035 | 0.755 | 0.841 | 0.743 | 0.830 | 0.798 | 0.773 | 0.820 |
| RF | dyn+smooth | plain | 0 | 0.150 | 5 | 0.727 | 0.038 | 0.679 | 0.774 | 0.682 | 0.756 | 0.727 | 0.700 | 0.751 |
| RF | dyn+smooth | plain | 0 | 0.300 | 5 | 0.378 | 0.035 | 0.335 | 0.421 | 0.322 | 0.409 | 0.379 | 0.353 | 0.402 |
| RF | dyn+smooth | plain | 1 | 0.150 | 5 | 0.726 | 0.036 | 0.681 | 0.771 | 0.686 | 0.761 | 0.726 | 0.700 | 0.750 |
| KNN | dyn+smooth | plain | 0 | 0.000 | 5 | 0.812 | 0.020 | 0.788 | 0.836 | 0.790 | 0.833 | 0.812 | 0.788 | 0.831 |
| KNN | dyn+smooth | plain | 0 | 0.150 | 5 | 0.766 | 0.036 | 0.722 | 0.810 | 0.718 | 0.804 | 0.765 | 0.741 | 0.786 |
| KNN | dyn+smooth | plain | 0 | 0.300 | 5 | 0.481 | 0.023 | 0.452 | 0.510 | 0.442 | 0.498 | 0.482 | 0.456 | 0.508 |
| KNN | dyn+smooth | plain | 1 | 0.150 | 5 | 0.764 | 0.033 | 0.724 | 0.805 | 0.717 | 0.799 | 0.764 | 0.739 | 0.784 |
| SVM | dyn+smooth | plain | 0 | 0.000 | 5 | 0.831 | 0.029 | 0.795 | 0.867 | 0.796 | 0.871 | 0.831 | 0.808 | 0.851 |
| SVM | dyn+smooth | plain | 0 | 0.150 | 5 | 0.781 | 0.016 | 0.761 | 0.800 | 0.768 | 0.804 | 0.780 | 0.756 | 0.803 |
| SVM | dyn+smooth | plain | 0 | 0.300 | 5 | 0.446 | 0.009 | 0.435 | 0.458 | 0.434 | 0.459 | 0.447 | 0.417 | 0.472 |
| SVM | dyn+smooth | plain | 1 | 0.150 | 5 | 0.778 | 0.019 | 0.754 | 0.802 | 0.752 | 0.800 | 0.777 | 0.751 | 0.801 |
| HGB | dyn+smooth | plain | 0 | 0.000 | 5 | 0.805 | 0.028 | 0.770 | 0.840 | 0.765 | 0.844 | 0.806 | 0.782 | 0.826 |
| HGB | dyn+smooth | plain | 0 | 0.150 | 5 | 0.727 | 0.018 | 0.705 | 0.750 | 0.706 | 0.754 | 0.728 | 0.701 | 0.752 |
| HGB | dyn+smooth | plain | 0 | 0.300 | 5 | 0.341 | 0.038 | 0.294 | 0.387 | 0.295 | 0.380 | 0.343 | 0.318 | 0.368 |
| HGB | dyn+smooth | plain | 1 | 0.150 | 5 | 0.723 | 0.016 | 0.703 | 0.743 | 0.696 | 0.739 | 0.724 | 0.696 | 0.748 |
| RF | both | plain | 0 | 0.000 | 5 | 0.861 | 0.042 | 0.809 | 0.913 | 0.822 | 0.907 | 0.862 | 0.838 | 0.882 |
| RF | both | plain | 0 | 0.150 | 5 | 0.674 | 0.032 | 0.634 | 0.714 | 0.651 | 0.728 | 0.677 | 0.645 | 0.707 |
| RF | both | plain | 0 | 0.300 | 5 | 0.100 | 0.006 | 0.093 | 0.106 | 0.093 | 0.108 | 0.100 | 0.085 | 0.113 |
| RF | both | plain | 1 | 0.150 | 5 | 0.504 | 0.042 | 0.451 | 0.556 | 0.461 | 0.572 | 0.507 | 0.475 | 0.535 |
| KNN | both | plain | 0 | 0.000 | 5 | 0.874 | 0.028 | 0.839 | 0.908 | 0.847 | 0.911 | 0.874 | 0.851 | 0.893 |
| KNN | both | plain | 0 | 0.150 | 5 | 0.743 | 0.030 | 0.705 | 0.781 | 0.713 | 0.793 | 0.744 | 0.716 | 0.770 |
| KNN | both | plain | 0 | 0.300 | 5 | 0.246 | 0.022 | 0.219 | 0.273 | 0.222 | 0.275 | 0.248 | 0.219 | 0.279 |
| KNN | both | plain | 1 | 0.150 | 5 | 0.743 | 0.032 | 0.703 | 0.782 | 0.705 | 0.789 | 0.744 | 0.717 | 0.770 |
| SVM | both | plain | 0 | 0.000 | 5 | 0.902 | 0.029 | 0.867 | 0.938 | 0.870 | 0.934 | 0.903 | 0.880 | 0.922 |
| SVM | both | plain | 0 | 0.150 | 5 | 0.745 | 0.034 | 0.703 | 0.787 | 0.689 | 0.772 | 0.748 | 0.718 | 0.774 |
| SVM | both | plain | 0 | 0.300 | 5 | 0.101 | 0.017 | 0.079 | 0.122 | 0.082 | 0.121 | 0.101 | 0.084 | 0.121 |
| SVM | both | plain | 1 | 0.150 | 5 | 0.694 | 0.040 | 0.645 | 0.743 | 0.640 | 0.737 | 0.698 | 0.669 | 0.724 |
| HGB | both | plain | 0 | 0.000 | 5 | 0.856 | 0.020 | 0.831 | 0.880 | 0.832 | 0.879 | 0.856 | 0.831 | 0.877 |
| HGB | both | plain | 0 | 0.150 | 5 | 0.617 | 0.043 | 0.563 | 0.670 | 0.562 | 0.662 | 0.621 | 0.590 | 0.649 |
| HGB | both | plain | 0 | 0.300 | 5 | 0.215 | 0.020 | 0.190 | 0.240 | 0.187 | 0.239 | 0.218 | 0.198 | 0.238 |
| HGB | both | plain | 1 | 0.150 | 5 | 0.397 | 0.044 | 0.343 | 0.452 | 0.330 | 0.442 | 0.400 | 0.373 | 0.425 |
| RF | both | aug | 0 | 0.000 | 5 | 0.849 | 0.037 | 0.802 | 0.895 | 0.806 | 0.894 | 0.849 | 0.825 | 0.869 |
| RF | both | aug | 0 | 0.150 | 5 | 0.846 | 0.033 | 0.805 | 0.887 | 0.812 | 0.886 | 0.847 | 0.822 | 0.867 |
| RF | both | aug | 0 | 0.300 | 5 | 0.350 | 0.048 | 0.290 | 0.410 | 0.302 | 0.431 | 0.355 | 0.325 | 0.382 |
| RF | both | aug | 1 | 0.150 | 5 | 0.796 | 0.025 | 0.765 | 0.828 | 0.773 | 0.832 | 0.797 | 0.771 | 0.821 |
| KNN | both | aug | 0 | 0.000 | 5 | 0.865 | 0.027 | 0.831 | 0.899 | 0.841 | 0.902 | 0.865 | 0.840 | 0.886 |
| KNN | both | aug | 0 | 0.150 | 5 | 0.852 | 0.029 | 0.816 | 0.888 | 0.824 | 0.882 | 0.852 | 0.826 | 0.872 |
| KNN | both | aug | 0 | 0.300 | 5 | 0.588 | 0.029 | 0.553 | 0.624 | 0.562 | 0.627 | 0.590 | 0.556 | 0.622 |
| KNN | both | aug | 1 | 0.150 | 5 | 0.841 | 0.025 | 0.810 | 0.871 | 0.814 | 0.875 | 0.841 | 0.815 | 0.862 |
| SVM | both | aug | 0 | 0.000 | 5 | 0.888 | 0.030 | 0.851 | 0.925 | 0.855 | 0.926 | 0.888 | 0.865 | 0.908 |
| SVM | both | aug | 0 | 0.150 | 5 | 0.887 | 0.029 | 0.851 | 0.924 | 0.860 | 0.925 | 0.888 | 0.865 | 0.908 |
| SVM | both | aug | 0 | 0.300 | 5 | 0.864 | 0.033 | 0.823 | 0.905 | 0.818 | 0.900 | 0.865 | 0.842 | 0.884 |
| SVM | both | aug | 1 | 0.150 | 5 | 0.856 | 0.025 | 0.825 | 0.887 | 0.817 | 0.885 | 0.856 | 0.832 | 0.876 |
| HGB | both | aug | 0 | 0.000 | 5 | 0.870 | 0.037 | 0.825 | 0.915 | 0.838 | 0.913 | 0.870 | 0.847 | 0.890 |
| HGB | both | aug | 0 | 0.150 | 5 | 0.863 | 0.029 | 0.828 | 0.899 | 0.836 | 0.897 | 0.864 | 0.841 | 0.884 |
| HGB | both | aug | 0 | 0.300 | 5 | 0.641 | 0.044 | 0.587 | 0.695 | 0.573 | 0.686 | 0.645 | 0.613 | 0.674 |
| HGB | both | aug | 1 | 0.150 | 5 | 0.803 | 0.034 | 0.762 | 0.845 | 0.768 | 0.846 | 0.804 | 0.778 | 0.827 |
| RF | both+smooth | aug | 0 | 0.000 | 5 | 0.848 | 0.028 | 0.814 | 0.883 | 0.806 | 0.879 | 0.849 | 0.827 | 0.868 |
| RF | both+smooth | aug | 0 | 0.150 | 5 | 0.852 | 0.025 | 0.821 | 0.882 | 0.818 | 0.884 | 0.852 | 0.830 | 0.872 |
| RF | both+smooth | aug | 0 | 0.300 | 5 | 0.738 | 0.020 | 0.712 | 0.763 | 0.703 | 0.755 | 0.739 | 0.711 | 0.763 |
| RF | both+smooth | aug | 1 | 0.150 | 5 | 0.805 | 0.023 | 0.777 | 0.834 | 0.772 | 0.828 | 0.805 | 0.781 | 0.828 |
| KNN | both+smooth | aug | 0 | 0.000 | 5 | 0.878 | 0.033 | 0.837 | 0.918 | 0.840 | 0.917 | 0.878 | 0.857 | 0.895 |
| KNN | both+smooth | aug | 0 | 0.150 | 5 | 0.875 | 0.033 | 0.834 | 0.915 | 0.834 | 0.916 | 0.874 | 0.853 | 0.892 |
| KNN | both+smooth | aug | 0 | 0.300 | 5 | 0.841 | 0.025 | 0.811 | 0.872 | 0.811 | 0.865 | 0.842 | 0.819 | 0.861 |
| KNN | both+smooth | aug | 1 | 0.150 | 5 | 0.861 | 0.029 | 0.826 | 0.896 | 0.822 | 0.889 | 0.861 | 0.840 | 0.878 |
| SVM | both+smooth | aug | 0 | 0.000 | 5 | 0.899 | 0.023 | 0.871 | 0.928 | 0.877 | 0.935 | 0.900 | 0.880 | 0.917 |
| SVM | both+smooth | aug | 0 | 0.150 | 5 | 0.898 | 0.021 | 0.872 | 0.924 | 0.881 | 0.927 | 0.899 | 0.878 | 0.916 |
| SVM | both+smooth | aug | 0 | 0.300 | 5 | 0.888 | 0.021 | 0.862 | 0.914 | 0.870 | 0.912 | 0.888 | 0.868 | 0.905 |
| SVM | both+smooth | aug | 1 | 0.150 | 5 | 0.862 | 0.015 | 0.843 | 0.880 | 0.846 | 0.879 | 0.861 | 0.841 | 0.879 |
| HGB | both+smooth | aug | 0 | 0.000 | 5 | 0.868 | 0.038 | 0.820 | 0.916 | 0.830 | 0.909 | 0.868 | 0.847 | 0.888 |
| HGB | both+smooth | aug | 0 | 0.150 | 5 | 0.869 | 0.029 | 0.832 | 0.905 | 0.840 | 0.903 | 0.869 | 0.847 | 0.889 |
| HGB | both+smooth | aug | 0 | 0.300 | 5 | 0.774 | 0.016 | 0.755 | 0.794 | 0.754 | 0.796 | 0.775 | 0.748 | 0.799 |
| HGB | both+smooth | aug | 1 | 0.150 | 5 | 0.823 | 0.028 | 0.788 | 0.857 | 0.797 | 0.857 | 0.823 | 0.798 | 0.844 |
| RF | both+smooth | plain | 0 | 0.000 | 5 | 0.870 | 0.024 | 0.841 | 0.899 | 0.840 | 0.900 | 0.871 | 0.849 | 0.890 |
| RF | both+smooth | plain | 0 | 0.150 | 5 | 0.859 | 0.025 | 0.828 | 0.890 | 0.831 | 0.886 | 0.860 | 0.836 | 0.881 |
| RF | both+smooth | plain | 0 | 0.300 | 5 | 0.665 | 0.026 | 0.633 | 0.698 | 0.622 | 0.694 | 0.668 | 0.640 | 0.694 |
| RF | both+smooth | plain | 1 | 0.150 | 5 | 0.707 | 0.024 | 0.678 | 0.736 | 0.678 | 0.725 | 0.708 | 0.681 | 0.732 |
| KNN | both+smooth | plain | 0 | 0.000 | 5 | 0.874 | 0.023 | 0.845 | 0.902 | 0.851 | 0.909 | 0.874 | 0.852 | 0.892 |
| KNN | both+smooth | plain | 0 | 0.150 | 5 | 0.871 | 0.021 | 0.844 | 0.897 | 0.850 | 0.900 | 0.871 | 0.851 | 0.889 |
| KNN | both+smooth | plain | 0 | 0.300 | 5 | 0.739 | 0.041 | 0.689 | 0.790 | 0.709 | 0.799 | 0.741 | 0.711 | 0.767 |
| KNN | both+smooth | plain | 1 | 0.150 | 5 | 0.853 | 0.022 | 0.826 | 0.880 | 0.823 | 0.872 | 0.853 | 0.833 | 0.872 |
| SVM | both+smooth | plain | 0 | 0.000 | 5 | 0.914 | 0.025 | 0.882 | 0.945 | 0.882 | 0.941 | 0.914 | 0.894 | 0.930 |
| SVM | both+smooth | plain | 0 | 0.150 | 5 | 0.906 | 0.025 | 0.874 | 0.937 | 0.875 | 0.936 | 0.906 | 0.886 | 0.923 |
| SVM | both+smooth | plain | 0 | 0.300 | 5 | 0.694 | 0.024 | 0.664 | 0.724 | 0.654 | 0.719 | 0.697 | 0.666 | 0.723 |
| SVM | both+smooth | plain | 1 | 0.150 | 5 | 0.823 | 0.016 | 0.803 | 0.843 | 0.805 | 0.847 | 0.824 | 0.803 | 0.842 |
| HGB | both+smooth | plain | 0 | 0.000 | 5 | 0.879 | 0.020 | 0.854 | 0.904 | 0.853 | 0.902 | 0.879 | 0.856 | 0.899 |
| HGB | both+smooth | plain | 0 | 0.150 | 5 | 0.851 | 0.023 | 0.823 | 0.880 | 0.814 | 0.869 | 0.853 | 0.831 | 0.873 |
| HGB | both+smooth | plain | 0 | 0.300 | 5 | 0.653 | 0.037 | 0.607 | 0.699 | 0.612 | 0.701 | 0.657 | 0.627 | 0.684 |
| HGB | both+smooth | plain | 1 | 0.150 | 5 | 0.564 | 0.028 | 0.529 | 0.599 | 0.527 | 0.593 | 0.565 | 0.536 | 0.591 |
| RF | level | plain | 0 | 0.000 | 5 | 0.850 | 0.029 | 0.815 | 0.886 | 0.822 | 0.886 | 0.851 | 0.827 | 0.873 |
| RF | level | plain | 0 | 0.150 | 5 | 0.849 | 0.030 | 0.812 | 0.887 | 0.818 | 0.886 | 0.850 | 0.826 | 0.872 |
| RF | level | plain | 0 | 0.300 | 5 | 0.850 | 0.030 | 0.813 | 0.888 | 0.818 | 0.887 | 0.851 | 0.827 | 0.873 |
| RF | level | plain | 1 | 0.150 | 5 | 0.432 | 0.026 | 0.399 | 0.465 | 0.389 | 0.455 | 0.433 | 0.405 | 0.458 |
| KNN | level | plain | 0 | 0.000 | 5 | 0.879 | 0.031 | 0.840 | 0.918 | 0.847 | 0.930 | 0.879 | 0.853 | 0.901 |
| KNN | level | plain | 0 | 0.150 | 5 | 0.879 | 0.031 | 0.841 | 0.918 | 0.847 | 0.930 | 0.879 | 0.854 | 0.901 |
| KNN | level | plain | 0 | 0.300 | 5 | 0.879 | 0.031 | 0.841 | 0.918 | 0.847 | 0.930 | 0.879 | 0.853 | 0.901 |
| KNN | level | plain | 1 | 0.150 | 5 | 0.719 | 0.025 | 0.688 | 0.750 | 0.700 | 0.763 | 0.719 | 0.692 | 0.743 |
| SVM | level | plain | 0 | 0.000 | 5 | 0.900 | 0.038 | 0.853 | 0.947 | 0.848 | 0.953 | 0.900 | 0.875 | 0.921 |
| SVM | level | plain | 0 | 0.150 | 5 | 0.900 | 0.039 | 0.852 | 0.948 | 0.848 | 0.953 | 0.900 | 0.875 | 0.921 |
| SVM | level | plain | 0 | 0.300 | 5 | 0.900 | 0.038 | 0.853 | 0.947 | 0.848 | 0.953 | 0.900 | 0.876 | 0.921 |
| SVM | level | plain | 1 | 0.150 | 5 | 0.453 | 0.024 | 0.423 | 0.483 | 0.422 | 0.476 | 0.453 | 0.426 | 0.477 |
| HGB | level | plain | 0 | 0.000 | 5 | 0.844 | 0.031 | 0.806 | 0.883 | 0.803 | 0.883 | 0.845 | 0.818 | 0.869 |
| HGB | level | plain | 0 | 0.150 | 5 | 0.844 | 0.030 | 0.807 | 0.881 | 0.807 | 0.886 | 0.845 | 0.817 | 0.869 |
| HGB | level | plain | 0 | 0.300 | 5 | 0.844 | 0.033 | 0.803 | 0.885 | 0.801 | 0.887 | 0.845 | 0.817 | 0.869 |
| HGB | level | plain | 1 | 0.150 | 5 | 0.363 | 0.025 | 0.332 | 0.394 | 0.340 | 0.399 | 0.363 | 0.341 | 0.383 |

## Paired vs reference (like-for-like config)

| comparison | cond | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | n_comparisons | p_boot | mcnemar_only_A | mcnemar_only_B | p_mcnemar | p_boot_holm | p_mcnemar_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KNN - RF | dyn+smooth/aug L0 N0 | 0.011 | -0.007 | 0.028 | -0.011 | 0.031 | 3 | 0.229 | 273 | 225 | 0.035 | 0.354 | 0.065 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | dyn+smooth/aug L0 N0 | 0.029 | 0.013 | 0.047 | 0.009 | 0.051 | 3 | 0.000 | 290 | 182 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/aug L0 N0 | 0.009 | -0.004 | 0.022 | -0.006 | 0.025 | 3 | 0.177 | 169 | 131 | 0.033 | 0.354 | 0.065 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | dyn+smooth/aug L0 N0.15 | 0.002 | -0.014 | 0.018 | -0.017 | 0.022 | 3 | 0.826 | 254 | 241 | 0.590 | 0.826 | 0.590 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | dyn+smooth/aug L0 N0.15 | 0.028 | 0.010 | 0.046 | 0.007 | 0.049 | 3 | 0.002 | 295 | 188 | 0.000 | 0.006 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/aug L0 N0.15 | 0.013 | 0.000 | 0.025 | -0.002 | 0.029 | 3 | 0.043 | 183 | 118 | 0.000 | 0.086 | 0.000 | evidence of a difference (95% CI excludes 0) | no evidence after adjustment |
| KNN - RF | dyn+smooth/aug L0 N0.3 | 0.061 | 0.038 | 0.085 | 0.032 | 0.090 | 3 | 0.000 | 458 | 368 | 0.002 | 0.000 | 0.002 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | dyn+smooth/aug L0 N0.3 | 0.184 | 0.158 | 0.211 | 0.150 | 0.215 | 3 | 0.000 | 712 | 169 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/aug L0 N0.3 | 0.036 | 0.017 | 0.054 | 0.014 | 0.058 | 3 | 0.000 | 298 | 198 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | dyn+smooth/aug L1 N0.15 | -0.001 | -0.017 | 0.015 | -0.021 | 0.018 | 3 | 0.893 | 244 | 241 | 0.928 | 0.893 | 0.928 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | dyn+smooth/aug L1 N0.15 | 0.021 | 0.004 | 0.037 | 0.000 | 0.040 | 3 | 0.016 | 274 | 190 | 0.000 | 0.048 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/aug L1 N0.15 | 0.008 | -0.005 | 0.021 | -0.008 | 0.024 | 3 | 0.215 | 168 | 117 | 0.003 | 0.430 | 0.006 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | dyn+smooth/plain L0 N0 | 0.014 | -0.003 | 0.031 | -0.006 | 0.035 | 3 | 0.108 | 286 | 199 | 0.000 | 0.216 | 0.000 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | dyn+smooth/plain L0 N0 | 0.033 | 0.017 | 0.051 | 0.013 | 0.055 | 3 | 0.000 | 317 | 172 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/plain L0 N0 | 0.008 | -0.006 | 0.022 | -0.009 | 0.025 | 3 | 0.255 | 224 | 155 | 0.001 | 0.255 | 0.001 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | dyn+smooth/plain L0 N0.15 | 0.038 | 0.020 | 0.057 | 0.017 | 0.061 | 3 | 0.000 | 388 | 226 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | dyn+smooth/plain L0 N0.15 | 0.053 | 0.033 | 0.073 | 0.028 | 0.078 | 3 | 0.000 | 432 | 205 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/plain L0 N0.15 | 0.000 | -0.017 | 0.018 | -0.019 | 0.021 | 3 | 0.946 | 270 | 198 | 0.001 | 0.946 | 0.001 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | dyn+smooth/plain L0 N0.3 | 0.103 | 0.076 | 0.131 | 0.071 | 0.139 | 3 | 0.000 | 557 | 437 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | dyn+smooth/plain L0 N0.3 | 0.067 | 0.043 | 0.091 | 0.038 | 0.097 | 3 | 0.000 | 430 | 314 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/plain L0 N0.3 | -0.036 | -0.054 | -0.017 | -0.060 | -0.014 | 3 | 0.000 | 242 | 298 | 0.018 | 0.000 | 0.018 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | dyn+smooth/plain L1 N0.15 | 0.038 | 0.020 | 0.056 | 0.017 | 0.059 | 3 | 0.000 | 379 | 231 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | dyn+smooth/plain L1 N0.15 | 0.051 | 0.030 | 0.071 | 0.025 | 0.075 | 3 | 0.000 | 424 | 205 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | dyn+smooth/plain L1 N0.15 | -0.002 | -0.018 | 0.014 | -0.022 | 0.017 | 3 | 0.790 | 256 | 198 | 0.007 | 0.790 | 0.007 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | both/plain L0 N0 | 0.012 | -0.003 | 0.028 | -0.006 | 0.030 | 3 | 0.120 | 161 | 128 | 0.060 | 0.240 | 0.119 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | both/plain L0 N0 | 0.041 | 0.026 | 0.058 | 0.021 | 0.062 | 3 | 0.000 | 203 | 76 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/plain L0 N0 | -0.006 | -0.022 | 0.011 | -0.025 | 0.015 | 3 | 0.501 | 134 | 130 | 0.854 | 0.501 | 0.854 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | both/plain L0 N0.15 | 0.067 | 0.042 | 0.093 | 0.036 | 0.099 | 3 | 0.000 | 478 | 260 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both/plain L0 N0.15 | 0.071 | 0.045 | 0.097 | 0.039 | 0.102 | 3 | 0.000 | 497 | 225 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/plain L0 N0.15 | -0.056 | -0.080 | -0.033 | -0.084 | -0.029 | 3 | 0.000 | 260 | 321 | 0.013 | 0.000 | 0.013 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both/plain L0 N0.3 | 0.149 | 0.119 | 0.180 | 0.114 | 0.186 | 3 | 0.000 | 490 | 252 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both/plain L0 N0.3 | 0.002 | -0.016 | 0.021 | -0.019 | 0.026 | 3 | 0.845 | 110 | 191 | 0.000 | 0.845 | 0.000 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| HGB - RF | both/plain L0 N0.3 | 0.118 | 0.101 | 0.136 | 0.097 | 0.140 | 3 | 0.000 | 515 | 15 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both/plain L1 N0.15 | 0.237 | 0.207 | 0.267 | 0.201 | 0.272 | 3 | 0.000 | 835 | 264 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both/plain L1 N0.15 | 0.191 | 0.162 | 0.218 | 0.156 | 0.224 | 3 | 0.000 | 721 | 267 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/plain L1 N0.15 | -0.107 | -0.130 | -0.086 | -0.134 | -0.080 | 3 | 0.000 | 189 | 573 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both/aug L0 N0 | 0.016 | -0.001 | 0.032 | -0.005 | 0.035 | 3 | 0.063 | 180 | 138 | 0.021 | 0.063 | 0.021 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | both/aug L0 N0 | 0.039 | 0.025 | 0.055 | 0.021 | 0.058 | 3 | 0.000 | 207 | 93 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/aug L0 N0 | 0.021 | 0.010 | 0.033 | 0.007 | 0.035 | 3 | 0.000 | 141 | 69 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both/aug L0 N0.15 | 0.006 | -0.013 | 0.023 | -0.018 | 0.027 | 3 | 0.555 | 180 | 180 | 1.000 | 0.555 | 1.000 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | both/aug L0 N0.15 | 0.041 | 0.025 | 0.058 | 0.022 | 0.061 | 3 | 0.000 | 239 | 101 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/aug L0 N0.15 | 0.017 | 0.004 | 0.030 | 0.001 | 0.032 | 3 | 0.012 | 154 | 83 | 0.000 | 0.024 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both/aug L0 N0.3 | 0.236 | 0.202 | 0.269 | 0.194 | 0.277 | 3 | 0.000 | 912 | 270 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both/aug L0 N0.3 | 0.510 | 0.478 | 0.544 | 0.471 | 0.552 | 3 | 0.000 | 1833 | 72 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/aug L0 N0.3 | 0.290 | 0.262 | 0.318 | 0.256 | 0.325 | 3 | 0.000 | 1026 | 37 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both/aug L1 N0.15 | 0.044 | 0.023 | 0.064 | 0.018 | 0.067 | 3 | 0.000 | 331 | 200 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both/aug L1 N0.15 | 0.059 | 0.041 | 0.078 | 0.037 | 0.083 | 3 | 0.000 | 368 | 150 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both/aug L1 N0.15 | 0.006 | -0.007 | 0.019 | -0.009 | 0.023 | 3 | 0.313 | 197 | 153 | 0.021 | 0.313 | 0.021 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | both+smooth/aug L0 N0 | 0.029 | 0.012 | 0.044 | 0.010 | 0.047 | 3 | 0.000 | 244 | 135 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both+smooth/aug L0 N0 | 0.051 | 0.036 | 0.066 | 0.033 | 0.069 | 3 | 0.000 | 250 | 81 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/aug L0 N0 | 0.019 | 0.007 | 0.030 | 0.005 | 0.034 | 3 | 0.000 | 153 | 78 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both+smooth/aug L0 N0.15 | 0.022 | 0.007 | 0.037 | 0.003 | 0.040 | 3 | 0.005 | 222 | 144 | 0.000 | 0.006 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both+smooth/aug L0 N0.15 | 0.046 | 0.032 | 0.061 | 0.029 | 0.065 | 3 | 0.000 | 231 | 83 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/aug L0 N0.15 | 0.017 | 0.004 | 0.029 | 0.003 | 0.032 | 3 | 0.003 | 144 | 89 | 0.000 | 0.006 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both+smooth/aug L0 N0.3 | 0.102 | 0.081 | 0.124 | 0.075 | 0.128 | 3 | 0.000 | 473 | 175 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both+smooth/aug L0 N0.3 | 0.149 | 0.128 | 0.172 | 0.123 | 0.177 | 3 | 0.000 | 557 | 81 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/aug L0 N0.3 | 0.036 | 0.021 | 0.052 | 0.018 | 0.056 | 3 | 0.000 | 243 | 133 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | both+smooth/aug L1 N0.15 | 0.055 | 0.037 | 0.074 | 0.032 | 0.078 | 3 | 0.000 | 367 | 162 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both+smooth/aug L1 N0.15 | 0.056 | 0.039 | 0.073 | 0.036 | 0.076 | 3 | 0.000 | 348 | 153 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/aug L1 N0.15 | 0.018 | 0.003 | 0.033 | -0.000 | 0.036 | 3 | 0.017 | 223 | 134 | 0.000 | 0.017 | 0.000 | evidence of a difference (95% CI excludes 0) | no evidence after adjustment |
| KNN - RF | both+smooth/plain L0 N0 | 0.003 | -0.012 | 0.018 | -0.015 | 0.021 | 3 | 0.694 | 175 | 135 | 0.027 | 0.694 | 0.027 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | both+smooth/plain L0 N0 | 0.043 | 0.028 | 0.059 | 0.025 | 0.062 | 3 | 0.000 | 231 | 75 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/plain L0 N0 | 0.008 | -0.006 | 0.022 | -0.009 | 0.025 | 3 | 0.261 | 150 | 91 | 0.000 | 0.522 | 0.000 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | both+smooth/plain L0 N0.15 | 0.011 | -0.004 | 0.027 | -0.007 | 0.030 | 3 | 0.128 | 197 | 137 | 0.001 | 0.256 | 0.002 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| SVM - RF | both+smooth/plain L0 N0.15 | 0.047 | 0.031 | 0.063 | 0.027 | 0.067 | 3 | 0.000 | 246 | 84 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/plain L0 N0.15 | -0.007 | -0.023 | 0.008 | -0.025 | 0.013 | 3 | 0.357 | 152 | 135 | 0.345 | 0.357 | 0.345 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | both+smooth/plain L0 N0.3 | 0.073 | 0.045 | 0.101 | 0.038 | 0.105 | 3 | 0.000 | 478 | 349 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both+smooth/plain L0 N0.3 | 0.029 | 0.002 | 0.054 | -0.003 | 0.060 | 3 | 0.034 | 368 | 323 | 0.094 | 0.068 | 0.188 | evidence of a difference (95% CI excludes 0) | no evidence after adjustment |
| HGB - RF | both+smooth/plain L0 N0.3 | -0.011 | -0.032 | 0.009 | -0.036 | 0.015 | 3 | 0.296 | 206 | 191 | 0.482 | 0.296 | 0.482 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | both+smooth/plain L1 N0.15 | 0.145 | 0.122 | 0.168 | 0.118 | 0.174 | 3 | 0.000 | 743 | 144 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | both+smooth/plain L1 N0.15 | 0.116 | 0.094 | 0.137 | 0.089 | 0.142 | 3 | 0.000 | 686 | 218 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | both+smooth/plain L1 N0.15 | -0.143 | -0.164 | -0.120 | -0.168 | -0.116 | 3 | 0.000 | 197 | 712 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | level/plain L0 N0 | 0.028 | 0.011 | 0.045 | 0.007 | 0.050 | 3 | 0.001 | 215 | 102 | 0.000 | 0.002 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | level/plain L0 N0 | 0.049 | 0.032 | 0.066 | 0.027 | 0.069 | 3 | 0.000 | 256 | 62 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | level/plain L0 N0 | -0.006 | -0.022 | 0.010 | -0.025 | 0.013 | 3 | 0.497 | 136 | 133 | 0.903 | 0.497 | 0.903 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | level/plain L0 N0.15 | 0.029 | 0.013 | 0.047 | 0.008 | 0.051 | 3 | 0.001 | 215 | 99 | 0.000 | 0.002 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | level/plain L0 N0.15 | 0.050 | 0.032 | 0.067 | 0.028 | 0.070 | 3 | 0.000 | 257 | 61 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | level/plain L0 N0.15 | -0.005 | -0.022 | 0.011 | -0.025 | 0.014 | 3 | 0.546 | 140 | 133 | 0.717 | 0.546 | 0.717 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | level/plain L0 N0.3 | 0.029 | 0.011 | 0.046 | 0.007 | 0.049 | 3 | 0.001 | 215 | 100 | 0.000 | 0.002 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | level/plain L0 N0.3 | 0.049 | 0.032 | 0.066 | 0.027 | 0.069 | 3 | 0.000 | 256 | 61 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | level/plain L0 N0.3 | -0.006 | -0.022 | 0.009 | -0.025 | 0.012 | 3 | 0.421 | 136 | 130 | 0.759 | 0.421 | 0.759 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| KNN - RF | level/plain L1 N0.15 | 0.287 | 0.259 | 0.316 | 0.254 | 0.321 | 3 | 0.000 | 1239 | 291 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | level/plain L1 N0.15 | 0.020 | -0.008 | 0.048 | -0.015 | 0.054 | 3 | 0.155 | 612 | 695 | 0.023 | 0.155 | 0.023 | no evidence of a difference (95% CI contains 0) | no evidence after adjustment |
| HGB - RF | level/plain L1 N0.15 | -0.070 | -0.093 | -0.047 | -0.098 | -0.041 | 3 | 0.000 | 376 | 782 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |

## Paired vs reference (each model's own T6-selected config)

| comparison | cond | dF1 | ci_lo | ci_hi | ci_lo_adj | ci_hi_adj | n_comparisons | p_boot | mcnemar_only_A | mcnemar_only_B | p_mcnemar | p_boot_holm | p_mcnemar_holm | verdict | verdict_adjusted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KNN - RF | each model's T6-selected config, L0 N0 | 0.029 | 0.013 | 0.044 | 0.010 | 0.048 | 3 | 0.000 | 225 | 142 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | each model's T6-selected config, L0 N0 | 0.051 | 0.038 | 0.065 | 0.035 | 0.069 | 3 | 0.000 | 233 | 90 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | each model's T6-selected config, L0 N0 | 0.019 | 0.007 | 0.031 | 0.004 | 0.033 | 3 | 0.003 | 173 | 124 | 0.005 | 0.003 | 0.005 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | each model's T6-selected config, L0 N0.15 | 0.028 | 0.012 | 0.044 | 0.008 | 0.048 | 3 | 0.001 | 236 | 136 | 0.000 | 0.002 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | each model's T6-selected config, L0 N0.15 | 0.052 | 0.037 | 0.068 | 0.034 | 0.070 | 3 | 0.000 | 262 | 92 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | each model's T6-selected config, L0 N0.15 | 0.022 | 0.009 | 0.036 | 0.005 | 0.040 | 3 | 0.001 | 198 | 121 | 0.000 | 0.002 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | each model's T6-selected config, L0 N0.3 | 0.487 | 0.455 | 0.519 | 0.450 | 0.526 | 3 | 0.000 | 1739 | 64 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | each model's T6-selected config, L0 N0.3 | 0.534 | 0.502 | 0.566 | 0.495 | 0.572 | 3 | 0.000 | 1893 | 40 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | each model's T6-selected config, L0 N0.3 | 0.421 | 0.391 | 0.450 | 0.384 | 0.458 | 3 | 0.000 | 1559 | 72 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| KNN - RF | each model's T6-selected config, L1 N0.15 | 0.064 | 0.044 | 0.083 | 0.040 | 0.087 | 3 | 0.000 | 387 | 154 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| SVM - RF | each model's T6-selected config, L1 N0.15 | 0.064 | 0.047 | 0.082 | 0.044 | 0.086 | 3 | 0.000 | 383 | 160 | 0.000 | 0.000 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
| HGB - RF | each model's T6-selected config, L1 N0.15 | 0.026 | 0.009 | 0.043 | 0.006 | 0.047 | 3 | 0.002 | 297 | 180 | 0.000 | 0.002 | 0.000 | evidence of a difference (95% CI excludes 0) | evidence of a difference after adjustment |
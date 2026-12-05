# Claims for T6/T7/T11 (fill numbers from real runs)
CAN say (after running): classical models on motion features reach macro-F1 X on validation vs floor 0.294; under simulated noise 0.15 augmentation changes F1 from A to B (paired CI [..]); level features are fragile to level shift by construction.
CANNOT say: works in a new room/person/hardware; sees through walls; class 1 is "fall"; accuracy is leakage-free (overlapping 80% windows, unknown split); stability beyond the seeds/split used; model X > model Y when paired CI contains 0.
Notebook observation worth checking (T2), NOT a conclusion: mean temporal std of label 1 (0.748) is lowest of all classes (notebook cell 3) - odd if label 1 were a vigorous event; verify the label mapping first.

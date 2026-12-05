N_STEPS = 250
N_FEAT = 90
N_CLASSES = 7
N_ANT = 3
N_SUB = 30
BANDS = ((0, 30), (30, 60), (60, 90))

# Perla's mapping: consistent with original code + SenseFi README, but NOT confirmed by SenseFi.
# Team convention (label_name_confirmed = False): names are always shown as "(inferred)".
CLASS_HYPOTHESIS = {0: "lie down", 1: "fall", 2: "walk", 3: "pick up",
                    4: "run", 5: "sit down", 6: "stand up"}

# (level_shift, noise) grid from report section 4.5
GRID = [(0, 0), (0, 0.03), (0, 0.07), (0, 0.15), (0, 0.3), (0, 0.5), (1, 0), (1, 0.15)]
# augmentation variants from report section 4.5
AUG_VARIANTS = [(0, 0.05), (0, 0.1), (0, 0.2), (1, 0), (1, 0.1)]
# conditions inside the range the augmentation saw (used for model selection)
TRAIN_RANGE_CONDS = [(0, 0), (0, 0.03), (0, 0.07), (0, 0.15), (1, 0), (1, 0.15)]
# conditions of the one-time final test table (report 4.6)
FINAL_CONDS = [(0, 0), (0, 0.15), (1, 0.15), (0, 0.3)]

def class_name(c, hypothesis=False):
    return f"{c} ({CLASS_HYPOTHESIS[c]}, inferred)" if hypothesis else str(c)

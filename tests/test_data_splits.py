import os
import pytest
import pandas as pd
from src.data.data_loader import get_locked_test

SPLIT_FILE = os.path.join("splits", "group_aware_split", "Group with Splits.xlsx")


@pytest.mark.skipif(not os.path.exists(SPLIT_FILE), reason="Split spreadsheet not present locally")
def test_zero_group_leakage():
    meta = pd.read_excel(SPLIT_FILE, sheet_name="Group_with_Splits")
    assert len(meta) == 4973
    assert meta["group"].nunique() == 556
    assert (meta.groupby("group")["default_partition"].nunique() == 1).all()
    assert (meta.groupby("group")["cv_fold"].nunique() == 1).all()

    train_g = set(meta.loc[meta["default_partition"] == "train", "group"])
    val_g = set(meta.loc[meta["default_partition"] == "val", "group"])
    test_g = set(meta.loc[meta["default_partition"] == "locked_test", "group"])

    assert len(train_g & val_g) == 0
    assert len(train_g & test_g) == 0
    assert len(val_g & test_g) == 0


@pytest.mark.skipif(not os.path.exists(SPLIT_FILE), reason="Split spreadsheet not present locally")
def test_sample_balance_across_cv_folds():
    meta = pd.read_excel(SPLIT_FILE, sheet_name="Group_with_Splits")
    dev = meta[meta["cv_fold"] != -1]
    ct = pd.crosstab(dev["label"], dev["cv_fold"])
    spread = ct.max(axis=1) - ct.min(axis=1)
    assert (spread <= 6).all(), f"Excessive fold imbalance detected:\n{ct}"


def test_locked_test_guardrail():
    with pytest.raises(PermissionError):
        get_locked_test(freeze_confirmed=False)

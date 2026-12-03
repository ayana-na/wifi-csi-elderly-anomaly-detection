import os

RANDOM_SEED = 42
SAMPLE_SHAPE = (250, 90)  # 250 packets x (3 antennas * 30 subcarriers)
NUM_CLASSES = 7

# Canonical class codes kept neutral until official UT-HAR / SenseFi doc verification (README §3)
CANONICAL_CLASSES = {
    0: "class_0",
    1: "class_1",  # Candidate: Fall (pending official dataset doc verification)
    2: "class_2",
    3: "class_3",
    4: "class_4",
    5: "class_5",
    6: "class_6",
}

DRIVE_BASE_DIR = "/content/drive/MyDrive/SIC WIFI CSI CAPSTONE"
REPO_ROOT = (
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if "__file__" in globals()
    else os.getcwd()
)


def resolve_raw_dir() -> str:
    """Resolve raw tensor directory (Google Drive in Colab, or local data/processed/)."""
    drive_raw = os.path.join(DRIVE_BASE_DIR, "Raw Data")
    if os.path.exists(drive_raw):
        return drive_raw
    return os.path.join(REPO_ROOT, "data", "processed")


def resolve_split_dir() -> str:
    """Resolve group-aware split directory (local repo splits/group_aware_split/ or Google Drive)."""
    repo_split = os.path.join(REPO_ROOT, "splits", "group_aware_split")
    if os.path.exists(os.path.join(repo_split, "Group with Splits.xlsx")):
        return repo_split
    return os.path.join(DRIVE_BASE_DIR, "splits")

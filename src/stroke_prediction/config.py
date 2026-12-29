from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT / "dataset" / "raw" / "healthcare-dataset-stroke-data.csv"
PROCESSED_DATA_PATH = ROOT / "dataset" / "processed" / "processed_data.csv"

RESULT_DIR = ROOT / "result"
MODEL_DIR = RESULT_DIR / "models"

TEST_SIZE = 0.3
RANDOM_STATE = 42

EXPERIMENTS = [
    dict(max_depth=5,  learning_rate=0.1,  min_child_weight=1, n_estimators=50),
    dict(max_depth=10, learning_rate=0.2,  min_child_weight=1, n_estimators=60,  random_state=5),
    dict(max_depth=10, learning_rate=0.3,  min_child_weight=1, n_estimators=70,  random_state=50),
    dict(max_depth=12, learning_rate=0.4,  min_child_weight=2, n_estimators=100, random_state=4),
    dict(max_depth=15, learning_rate=0.09,                     n_estimators=100),
]
PAPER_ACC = [0.91, 0.92, 0.93, 0.95, 0.96]
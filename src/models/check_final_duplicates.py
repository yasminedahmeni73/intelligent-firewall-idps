import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
FILE = BASE_DIR / "dataset/processed/ml_final/train_test.npz"

data = np.load(FILE)

X_train = data["X_train"]
X_test = data["X_test"]

train_rows = set(map(tuple, X_train))
test_rows = set(map(tuple, X_test))

duplicates = train_rows.intersection(test_rows)

print("Doublons exacts entre Train et Test :", len(duplicates))

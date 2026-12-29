
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "dataset/processed/ml/train_test.npz"

data = np.load(DATA_FILE)

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# Associer chaque observation à son étiquette
train_dict = {}

for row, label in zip(X_train, y_train):
    key = tuple(row)
    train_dict.setdefault(key, set()).add(int(label))

common_same_label = 0
common_different_label = 0

for row, label in zip(X_test, y_test):
    key = tuple(row)

    if key in train_dict:
        if int(label) in train_dict[key]:
            common_same_label += 1
        else:
            common_different_label += 1

print("===== ANALYSE DES DOUBLONS =====")
print("Doublons avec même classe :", common_same_label)
print("Doublons avec classe différente :", common_different_label)

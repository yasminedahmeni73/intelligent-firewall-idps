
import numpy as np
import joblib
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "dataset/processed/ml_final/train_test.npz"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(DATA_FILE)

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("Entraînement Decision Tree...")

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
balanced_acc = balanced_accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

class_names = ["BENIGN", "DoS Hulk", "PortScan", "SSH-Patator"]

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])

print("\n===== DECISION TREE =====")
print("Accuracy :", accuracy)
print("Balanced Accuracy :", balanced_acc)
print("Macro F1-score :", macro_f1)
print(report)
print("Matrice de confusion :\n", matrix)

joblib.dump(model, MODEL_DIR / "decision_tree.joblib")

with open(REPORT_DIR / "decision_tree_report.txt", "w") as f:
    f.write("DECISION TREE\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Balanced Accuracy: {balanced_acc:.4f}\n")
    f.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
    f.write(report)
    f.write("\nMatrice de confusion:\n")
    f.write(str(matrix))

print("\nModèle et rapport sauvegardés.")

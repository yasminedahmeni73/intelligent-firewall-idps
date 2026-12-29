from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "dataset/processed/mixed_ml/mixed.npz"

OUTPUT_DIR = BASE_DIR / "reports/mixed_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# CHARGEMENT DES DONNEES
# ==================================================

print("\n========== CHARGEMENT DES DONNEES ==========")

data = np.load(DATA_FILE, allow_pickle=True)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

print("Train :", X_train.shape)
print("Test :", X_test.shape)

print("Train BENIGN :", np.sum(y_train == 0))
print("Train ATTACK :", np.sum(y_train == 1))

print("Test BENIGN :", np.sum(y_test == 0))
print("Test ATTACK :", np.sum(y_test == 1))


# ==================================================
# RANDOM FOREST
# ==================================================

print("\n========== ENTRAINEMENT RANDOM FOREST ==========")

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

joblib.dump(
    rf_model,
    OUTPUT_DIR / "random_forest_mixed.joblib"
)

print("Random Forest sauvegardé.")

print("\nAccuracy :",
      accuracy_score(y_test, rf_predictions))

print("Balanced accuracy :",
      balanced_accuracy_score(y_test, rf_predictions))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, rf_predictions))

print("\nRapport de classification :")
print(
    classification_report(
        y_test,
        rf_predictions,
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)


# ==================================================
# ISOLATION FOREST
# ==================================================

print("\n========== ENTRAINEMENT ISOLATION FOREST ==========")

# Entraîner uniquement sur les flux BENIGN
X_train_benign = X_train[y_train == 0]

print("Flux BENIGN utilisés :", len(X_train_benign))

if_model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    max_samples=10000,
    random_state=42,
    n_jobs=1
)

if_model.fit(X_train_benign)

if_raw_predictions = if_model.predict(X_test)

# Isolation Forest :
# 1 = normal
# -1 = anomalie

if_predictions = np.where(
    if_raw_predictions == -1,
    1,
    0
)

joblib.dump(
    if_model,
    OUTPUT_DIR / "isolation_forest_mixed.joblib"
)

print("Isolation Forest sauvegardé.")

print("\nAccuracy :",
      accuracy_score(y_test, if_predictions))

print("Balanced accuracy :",
      balanced_accuracy_score(y_test, if_predictions))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, if_predictions))

print("\nRapport de classification :")
print(
    classification_report(
        y_test,
        if_predictions,
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)


# ==================================================
# MOTEUR HYBRIDE
# ==================================================

print("\n========== EVALUATION HYBRIDE ==========")

decisions = []

for rf_pred, if_pred in zip(
    rf_predictions,
    if_raw_predictions
):

    if rf_pred == 1:
        decisions.append("ATTACK")

    elif if_pred == -1:
        decisions.append("SUSPECT")

    else:
        decisions.append("NORMAL")


# NORMAL = 0
# SUSPECT = 1
# ATTACK = 1

hybrid_predictions = np.array([
    0 if decision == "NORMAL" else 1
    for decision in decisions
])

print("\nDistribution des décisions :")

for decision in ["NORMAL", "SUSPECT", "ATTACK"]:
    print(decision, ":", decisions.count(decision))


print("\nAccuracy :",
      accuracy_score(y_test, hybrid_predictions))

print("Balanced accuracy :",
      balanced_accuracy_score(y_test, hybrid_predictions))

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, hybrid_predictions))

print("\nRapport de classification :")
print(
    classification_report(
        y_test,
        hybrid_predictions,
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)


# ==================================================
# SAUVEGARDE DES RESULTATS
# ==================================================

results_file = OUTPUT_DIR / "mixed_results.txt"

with open(results_file, "w") as file:

    file.write("RANDOM FOREST\n")
    file.write(
        classification_report(
            y_test,
            rf_predictions,
            target_names=["BENIGN", "ATTACK"],
            zero_division=0
        )
    )

    file.write("\nISOLATION FOREST\n")
    file.write(
        classification_report(
            y_test,
            if_predictions,
            target_names=["BENIGN", "ATTACK"],
            zero_division=0
        )
    )

    file.write("\nHYBRID MODEL\n")
    file.write(
        classification_report(
            y_test,
            hybrid_predictions,
            target_names=["BENIGN", "ATTACK"],
            zero_division=0
        )
    )

print("\n========== TERMINE ==========")
print("Modèles et résultats enregistrés dans :")
print(OUTPUT_DIR)

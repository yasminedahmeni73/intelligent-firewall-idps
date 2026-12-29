
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# Configuration
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset/processed/daily_ml"
REPORT_DIR = BASE_DIR / "reports/daily_validation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

DAYS = ["monday", "tuesday", "wednesday", "friday"]

# Entraînement et évaluation
for day in DAYS:

    print(f"\n========== RANDOM FOREST : {day.upper()} ==========")

    data = np.load(DATA_DIR / f"{day}.npz")

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    )

    print("Entraînement...")
    model.fit(X_train, y_train)

    print("Prédiction...")
    y_pred = model.predict(X_test)

    # Métriques
    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Balanced Accuracy : {balanced_accuracy:.4f}")

    print("\nMatrice de confusion :")
    print(matrix)

    print("\nRapport de classification :")
    print(report)

    # Sauvegarder le modèle
    joblib.dump(
        model,
        REPORT_DIR / f"random_forest_{day}.joblib"
    )

    # Sauvegarder les résultats
    with open(
        REPORT_DIR / f"random_forest_{day}.txt",
        "w"
    ) as file:

        file.write(f"RANDOM FOREST - {day.upper()}\n\n")
        file.write(f"Accuracy : {accuracy:.4f}\n")
        file.write(f"Balanced Accuracy : {balanced_accuracy:.4f}\n\n")
        file.write("Matrice de confusion :\n")
        file.write(str(matrix))
        file.write("\n\nRapport de classification :\n")
        file.write(report)

    del data, X_train, X_test, y_train, y_test
    del model, y_pred

    print(f"Résultats sauvegardés pour {day.upper()}")

print("\n========== RANDOM FOREST TERMINÉ ==========")

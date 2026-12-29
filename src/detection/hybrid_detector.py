
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "dataset/processed"
REPORT_DIR = BASE_DIR / "reports"

CONFIGS = {
    "mixed": {
        "data": DATA_DIR / "mixed_ml/mixed.npz",
        "models": REPORT_DIR / "mixed_validation",
        "output": REPORT_DIR / "hybrid/mixed_results.csv",
        "rf": "random_forest_mixed.joblib",
        "if": "isolation_forest_mixed.joblib"
    },
    "wednesday": {
        "data": DATA_DIR / "daily_ml/wednesday.npz",
        "models": REPORT_DIR / "daily_validation",
        "output": REPORT_DIR / "hybrid/wednesday_results.csv",
        "rf": "random_forest_wednesday.joblib",
        "if": "isolation_forest_wednesday.joblib"
    }
}


def load_models(config):
    rf_model = joblib.load(config["models"] / config["rf"])
    if_model = joblib.load(config["models"] / config["if"])

    return rf_model, if_model


def detect(rf_model, if_model, X):
    rf_predictions = rf_model.predict(X)
    if_predictions = if_model.predict(X)
    if_scores = if_model.decision_function(X)

    decisions = []

    for rf_pred, if_pred in zip(rf_predictions, if_predictions):
        if rf_pred == 1:
            decisions.append("ATTACK")
        elif if_pred == -1:
            decisions.append("SUSPECT")
        else:
            decisions.append("NORMAL")

    return rf_predictions, if_predictions, if_scores, decisions


def main():
    parser = argparse.ArgumentParser(
        description="Moteur hybride Random Forest + Isolation Forest"
    )

    parser.add_argument(
        "--dataset",
        choices=["mixed", "wednesday"],
        default="mixed"
    )

    parser.add_argument(
        "--evaluate",
        action="store_true"
    )

    args = parser.parse_args()

    config = CONFIGS[args.dataset]

    print(f"Chargement des modèles : {args.dataset}")

    rf_model, if_model = load_models(config)

    print("Chargement des données...")

    data = np.load(config["data"], allow_pickle=True)

    X = data["X_test"]
    y_true = data["y_test"]
    features = data["features"]

    if X.shape[1] != 68:
        raise ValueError(
            f"Nombre de features incorrect : {X.shape[1]} au lieu de 68"
        )

    print(f"Flux analysés : {len(X)}")
    print(f"Caractéristiques : {len(features)}")

    rf_pred, if_pred, if_scores, decisions = detect(
        rf_model, if_model, X
    )

    results = pd.DataFrame({
        "RF_prediction": rf_pred,
        "IF_prediction": if_pred,
        "IF_anomaly_score": if_scores,
        "decision": decisions
    })

    config["output"].parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(config["output"], index=False)

    print("\n========== DECISIONS HYBRIDES ==========")
    print(results["decision"].value_counts())

    print(f"\nRésultats enregistrés : {config['output']}")

    if args.evaluate:
        hybrid_pred = np.array([
            0 if decision == "NORMAL" else 1
            for decision in decisions
        ])

        print("\n========== EVALUATION RANDOM FOREST ==========")
        print("Accuracy :", accuracy_score(y_true, rf_pred))
        print(
            "Balanced accuracy :",
            balanced_accuracy_score(y_true, rf_pred)
        )

        print("\n========== EVALUATION HYBRIDE ==========")
        print("Accuracy :", accuracy_score(y_true, hybrid_pred))
        print(
            "Balanced accuracy :",
            balanced_accuracy_score(y_true, hybrid_pred)
        )

        print("\nMatrice de confusion :")
        print(confusion_matrix(y_true, hybrid_pred))

        print("\nRapport de classification :")
        print(
            classification_report(
                y_true,
                hybrid_pred,
                labels=[0, 1],
                target_names=["BENIGN", "ATTACK"],
                zero_division=0
            )
        )


if __name__ == "__main__":
    main()

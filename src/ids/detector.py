
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.ids.flow_converter import FlowConverter
from src.detection.scan_detector import ScanDetector
from src.detection.dos_detector import DoSDetector


class HybridDetector:

    def __init__(self):

        self.base_dir = Path(__file__).resolve().parents[2]

        self.rf_path = (
            self.base_dir
            / "reports/mixed_validation/random_forest_mixed.joblib"
        )

        self.if_path = (
            self.base_dir
            / "reports/mixed_validation/isolation_forest_mixed.joblib"
        )

        self.preprocessor_path = (
            self.base_dir
            / "dataset/processed/mixed_ml/mixed_preprocessors.joblib"
        )

        print("Chargement des modèles et préprocesseurs...")

        self.rf_model = joblib.load(self.rf_path)
        print("Random Forest chargé.")

        self.if_model = joblib.load(self.if_path)
        print("Isolation Forest chargé.")

        preprocessors = joblib.load(self.preprocessor_path)

        self.imputer = preprocessors["imputer"]
        self.scaler = preprocessors["scaler"]
        self.features = list(preprocessors["features"])

        if len(self.features) != 68:
            raise ValueError(
                f"68 caractéristiques attendues, "
                f"{len(self.features)} trouvées."
            )

        self.scan_detector = ScanDetector(
            port_threshold=8,
            time_window=5
        )

        self.dos_detector = DoSDetector(
            flow_threshold=15,
            time_window=5
        )

        print("Préprocesseurs chargés.")
        print(f"{len(self.features)} caractéristiques chargées.")
        print("ScanDetector chargé.")
        print("DoSDetector chargé.")
        print("Détecteur hybride prêt.")

    def preprocess(self, data):

        if isinstance(data, pd.DataFrame):
            X = data.copy()

        else:
            X = np.asarray(data)

            if X.ndim == 1:
                X = X.reshape(1, -1)

            if X.ndim != 2:
                raise ValueError(
                    "Les données doivent être un tableau 2D."
                )

            if X.shape[1] != len(self.features):
                raise ValueError(
                    f"{len(self.features)} caractéristiques attendues, "
                    f"{X.shape[1]} reçues."
                )

            X = pd.DataFrame(X, columns=self.features)

        missing = [
            feature
            for feature in self.features
            if feature not in X.columns
        ]

        if missing:
            raise ValueError(
                f"Caractéristiques manquantes : {missing}"
            )

        X = X[self.features].copy()

        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        X_imputed = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imputed)

        return X_scaled

    def predict(self, data):

        X = self.preprocess(data)

        rf_predictions = self.rf_model.predict(X)
        if_predictions = self.if_model.predict(X)

        results = []

        for rf_pred, if_pred in zip(
            rf_predictions,
            if_predictions
        ):

            rf_pred = int(rf_pred)
            if_pred = int(if_pred)

            if rf_pred == 1:
                decision = "ATTACK"

            elif if_pred == -1:
                decision = "SUSPECT"

            else:
                decision = "NORMAL"

            results.append({
                "rf_prediction": rf_pred,
                "if_prediction": if_pred,
                "decision": decision,
                "attack_type": None,
                "scan_alert": False
            })

        return results

    def predict_csv(self, csv_path):

        csv_path = Path(csv_path)

        if not csv_path.is_absolute():
            csv_path = self.base_dir / csv_path

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Fichier CSV introuvable : {csv_path}"
            )

        print(f"\nChargement du fichier : {csv_path}")

        raw_flows = pd.read_csv(csv_path)

        if raw_flows.empty:
            print("Aucun flow à analyser.")
            return []

        print("\n========== DETECTION DES SCANS ==========")

        scan_alerts = self.scan_detector.detect(raw_flows)

        print("Nombre de scans détectés :", len(scan_alerts))

        for alert in scan_alerts.values():
            print("\nALERTE COMPORTEMENTALE :", alert)

        print("\n========== DETECTION DOS ==========")

        dos_alerts = self.dos_detector.detect(raw_flows)

        print("Nombre d'alertes DoS détectées :", len(dos_alerts))

        for alert in dos_alerts:
            print("\nALERTE DoS :", alert)

        converter = FlowConverter()
        flows = converter.convert(csv_path)

        if flows.empty:
            print("Aucun flow à analyser.")
            return []

        if len(flows) != len(raw_flows):
            raise ValueError(
                "Le nombre de flows après conversion ne correspond "
                "pas au fichier original."
            )

        print(f"\nNombre de flows : {len(flows)}")

        results = self.predict(flows)

        timestamps = pd.to_datetime(
            raw_flows["timestamp"],
            errors="coerce"
        )

        for index, result in enumerate(results):

            flow = raw_flows.iloc[index]

            src_ip = flow.get("src_ip")
            dst_ip = flow.get("dst_ip")
            dst_port = flow.get("dst_port")
            timestamp = timestamps.iloc[index]

            result.update({
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "dst_port": dst_port,
                "timestamp": str(timestamp),
                "scan_alert": False
            })

            if pd.isna(timestamp):
                continue

            for alert in scan_alerts.values():

                if (
                    src_ip != alert["src_ip"]
                    or dst_ip != alert["dst_ip"]
                ):
                    continue

                start = pd.to_datetime(alert["start_time"])
                end = pd.to_datetime(alert["end_time"])

                try:
                    port = int(dst_port)
                except (TypeError, ValueError):
                    continue

                if (
                    start <= timestamp <= end
                    and port in alert["ports_detected"]
                ):
                    result["decision"] = "ATTACK"
                    result["attack_type"] = "PORT_SCAN"
                    result["scan_alert"] = True
                    result["scan_ports_count"] = alert["ports_count"]
                    result["scan_ports_detected"] = (
                        alert["ports_detected"]
                    )
                    break

            for alert in dos_alerts:

                if (
                    src_ip == alert["src_ip"]
                    and dst_ip == alert["dst_ip"]
                ):

                    start = pd.to_datetime(alert["start_time"])
                    end = pd.to_datetime(alert["end_time"])

                    if start <= timestamp <= end:

                        if result["decision"] != "ATTACK":
                            result["decision"] = "SUSPECT"
                            result["attack_type"] = "DOS_HULK"

                        result["dos_alert"] = True
                        result["dos_flows_count"] = (
                            alert["flows_detected"]
                        )
                        break

        return results

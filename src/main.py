
import argparse
from collections import Counter

from src.ids.detector import HybridDetector
from src.ips.firewall import Firewall


def main():

    parser = argparse.ArgumentParser(
        description="Intelligent Firewall - IDPS"
    )

    parser.add_argument(
        "csv_path",
        help="Chemin du fichier CSV généré par CICFlowMeter"
    )

    parser.add_argument(
        "--block",
        action="store_true",
        help="Activer le blocage réel des IP attaquantes"
    )

    args = parser.parse_args()

    print("\n========== INTELLIGENT FIREWALL IDPS ==========\n")

    detector = HybridDetector()

    results = detector.predict_csv(args.csv_path)

    if not results:
        print("Aucun résultat de détection.")
        return

    print("\n========== BILAN DE DETECTION ==========")

    decisions = Counter(
        result["decision"] for result in results
    )

    for decision, count in decisions.items():
        print(f"{decision} : {count}")

    attacks = [
        result for result in results
        if result["decision"] == "ATTACK"
    ]

    if not attacks:
        print("\nAucune attaque détectée.")
        return

    unique_alerts = {}

    for alert in attacks:
        ip = alert.get("src_ip")

        if ip:
            unique_alerts[ip] = alert

    print("\n========== ALERTES ==========")

    for ip, alert in unique_alerts.items():
        print(
            f"Attaque : {alert.get('attack_type')}"
            f" | IP source : {ip}"
        )

    if not args.block:
        print("\nMODE SIMULATION")
        print("Aucune règle firewall n'a été modifiée.")
        print("Utilisez --block pour activer le blocage.")
        return

    print("\n========== PREVENTION IPS ==========")

    firewall = Firewall()

    for alert in unique_alerts.values():
        firewall.process_alert(alert)

    print("\n========== FIN DU TRAITEMENT ==========")


if __name__ == "__main__":
    main()

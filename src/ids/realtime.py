
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.ids.detector import HybridDetector
from src.ips.firewall import Firewall
from src.detection.ssh_detector import SSHBruteForceDetector


BASE_DIR = Path(__file__).resolve().parents[2]

INTERFACE = "ens33"
CAPTURE_DIR = BASE_DIR / "dataset" / "captures"
LOG_DIR = BASE_DIR / "reports"

CICFLOWMETER = BASE_DIR / ".venv" / "bin" / "cicflowmeter"


class RealtimeIDPS:

    def __init__(self):

        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.csv_file = CAPTURE_DIR / f"realtime_{timestamp}.csv"
        self.capture_log = LOG_DIR / f"realtime_capture_{timestamp}.log"

        self.detector = HybridDetector()
        self.firewall = Firewall()
        self.ssh_detector = SSHBruteForceDetector()

        self.processed_count = 0

        self.handled_ips = set()
        self.handled_alerts = set()

        self.capture_process = None
        self.log_handle = None

    def start_capture(self):

        if not CICFLOWMETER.exists():
            raise FileNotFoundError(
                f"CICFlowMeter introuvable : {CICFLOWMETER}"
            )

        permission_check = subprocess.run(
            ["sudo", "-n", "true"],
            capture_output=True,
            text=True
        )

        if permission_check.returncode != 0:
            raise PermissionError(
                "Autorisation sudo absente. "
                "Lancez le programme avec sudo."
            )

        command = [
            "sudo", "-n",
            str(CICFLOWMETER),
            "-i", INTERFACE,
            "-c", str(self.csv_file)
        ]

        self.log_handle = open(self.capture_log, "w")

        self.capture_process = subprocess.Popen(
            command,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

        time.sleep(2)

        if self.capture_process.poll() is not None:
            raise RuntimeError(
                f"CICFlowMeter n'a pas démarré. "
                f"Consultez {self.capture_log}"
            )

        print("\n========== CAPTURE DEMARREE ==========")
        print(f"Interface : {INTERFACE}")
        print(f"CSV : {self.csv_file}")
        print(f"Log : {self.capture_log}")
        print("\nEn attente de nouveaux flows...\n")

    
    def display_alert(self, result):

        attack_type = result.get("attack_type", "UNKNOWN")
        src_ip = result.get("src_ip")
        dst_ip = result.get("dst_ip")
        dst_port = result.get("dst_port")

        # Une seule alerte globale pour un Port Scan
        if attack_type == "PORT_SCAN":
            alert_key = (
                attack_type,
                src_ip,
                dst_ip
            )
        else:
            alert_key = (
                attack_type,
                src_ip,
                dst_ip,
                dst_port
            )

        if alert_key in self.handled_alerts:
            return

        self.handled_alerts.add(alert_key)

        print("\n========== ALERTE ==========")
        print(f"Type : {attack_type}")
        print(f"Décision : {result.get('decision')}")
        print(f"IP source : {src_ip}")
        print(f"IP destination : {dst_ip}")

        if attack_type == "PORT_SCAN":

            ports = result.get("scan_ports_detected", [])

            print(f"Nombre de ports détectés : {len(ports)}")
            print(f"Ports détectés : {ports}")

        else:
            print(f"Port destination : {dst_port}")

        if attack_type == "DOS_HULK":
            print(
                f"Flows détectés : "
                f"{result.get('dos_flows_count')}"
            )
            print("Fenêtre : 5 secondes")
        elif attack_type == "SSH_BRUTE_FORCE":
            print(
                f"Échecs SSH : "
                f"{result.get('failed_attempts')}"
            )
            print(
                f"Fenêtre : "
                f"{result.get('time_window')} secondes"
            )

        print("============================\n")

        if (
            result.get("decision") == "ATTACK"
            and attack_type != "DOS_HULK"
            and src_ip
            and src_ip not in self.handled_ips
        ):
            self.handled_ips.add(src_ip)
            self.firewall.process_alert(result)

    def analyze_ssh_logs(self):
        alerts = self.ssh_detector.check()
        for alert in alerts:
            self.display_alert(alert)

    def analyze_new_flows(self):

        if not self.csv_file.exists():
            return False

        try:
            results = self.detector.predict_csv(self.csv_file)

        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            PermissionError
        ):
            return False

        if results is None:
            return False

        if len(results) < self.processed_count:
            self.processed_count = 0

        new_results = results[self.processed_count:]

        for result in new_results:

            decision = result.get("decision")
            src_ip = result.get("src_ip")
            dst_ip = result.get("dst_ip")
            dst_port = result.get("dst_port")
            attack_type = result.get("attack_type")

            if attack_type == "PORT_SCAN":
                self.display_alert(result)

            elif attack_type == "DOS_HULK":
                self.display_alert(result)

            elif decision == "NORMAL":

                print(
                    f"[NORMAL] {src_ip} -> {dst_ip}:{dst_port}"
                )

            elif decision == "SUSPECT":

                print(
                    f"[SUSPECT] {src_ip} -> {dst_ip}:{dst_port}"
                )

            elif decision == "ATTACK":

                self.display_alert(result)

        self.processed_count = len(results)

        return True

    def stop_capture(self):

        print("\nArrêt du système IDPS...")

        if self.capture_process is not None:

            if self.capture_process.poll() is None:

                try:
                    os.killpg(
                        self.capture_process.pid,
                        signal.SIGINT
                    )

                    self.capture_process.wait(timeout=15)

                except subprocess.TimeoutExpired:

                    os.killpg(
                        self.capture_process.pid,
                        signal.SIGTERM
                    )

                    self.capture_process.wait()

                except ProcessLookupError:
                    pass

        if self.log_handle is not None:
            self.log_handle.close()

        print("Capture arrêtée.")

        print("\nAnalyse finale des flows...")

        try:
            self.analyze_new_flows()

        except Exception as e:
            print(f"Erreur lors de l'analyse finale : {e}")

        print(f"Flows traités : {self.processed_count}")
        print(f"Alertes affichées : {len(self.handled_alerts)}")
        print(f"IP traitées par le firewall : {len(self.handled_ips)}")
        print("========== IDPS TERMINE ==========")

    def run(self):

        try:
            self.start_capture()

            last_size = -1

            while True:

                if self.capture_process.poll() is not None:

                    print(
                        "\nERREUR : le processus CICFlowMeter s'est arrêté."
                    )
                    break

                if self.csv_file.exists():

                    current_size = self.csv_file.stat().st_size

                    if current_size != last_size:

                        success = self.analyze_new_flows()

                        if success:
                            last_size = current_size

                self.analyze_ssh_logs()

                time.sleep(2)

        except KeyboardInterrupt:
            pass

        finally:
            self.stop_capture()


if __name__ == "__main__":

    idps = RealtimeIDPS()
    idps.run()

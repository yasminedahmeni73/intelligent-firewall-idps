
import subprocess
import logging
import ipaddress
from pathlib import Path


class Firewall:

    def __init__(self, log_file="reports/firewall.log",
                 protected_ips=None):

        Path(log_file).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )

        self.blocked_ips = set()

        self.protected_ips = {
            "127.0.0.1",
            "192.168.86.128"
        }

        if protected_ips:
            self.protected_ips.update(protected_ips)

    def is_valid_ip(self, ip):

        try:
            address = ipaddress.ip_address(ip)

            if address.version != 4:
                return False

            if (
                address.is_loopback
                or address.is_multicast
                or address.is_unspecified
                or address.is_link_local
            ):
                return False

            if ip in self.protected_ips:
                return False

            return True

        except ValueError:
            return False

    def is_blocked(self, ip):

        result = subprocess.run(
            [
                "sudo", "iptables", "-C", "INPUT",
                "-s", ip, "-j", "DROP"
            ],
            capture_output=True,
            text=True
        )

        return result.returncode == 0

    def block_ip(self, ip):

        if not self.is_valid_ip(ip):
            print(f"IP invalide ou protégée : {ip}")
            return False

        if self.is_blocked(ip):
            print(f"IP déjà bloquée : {ip}")
            self.blocked_ips.add(ip)
            return True

        result = subprocess.run(
            [
                "sudo", "iptables", "-I", "INPUT", "1",
                "-s", ip, "-j", "DROP"
            ],
            capture_output=True,
            text=True
        )

        if result.returncode != 0:

            logging.error(
                "Échec du blocage de %s : %s",
                ip,
                result.stderr
            )

            print("Erreur iptables :", result.stderr)
            return False

        if not self.is_blocked(ip):

            logging.error(
                "Vérification échouée pour %s",
                ip
            )

            print("ERREUR : règle DROP non trouvée.")
            return False

        self.blocked_ips.add(ip)

        logging.warning(
            "IP bloquée et vérifiée : %s",
            ip
        )

        print(f"IP bloquée et vérifiée : {ip}")

        return True

    def process_alert(self, result):

        if result.get("decision") != "ATTACK":
            return False

        ip = result.get("src_ip")

        if not ip:
            print("Aucune IP source dans l'alerte.")
            return False

        return self.block_ip(ip)

    def unblock_ip(self, ip):

        if not self.is_valid_ip(ip):
            print(f"IP invalide ou protégée : {ip}")
            return False

        if not self.is_blocked(ip):
            print(f"IP non bloquée : {ip}")
            return False

        result = subprocess.run(
            [
                "sudo", "iptables", "-D", "INPUT",
                "-s", ip, "-j", "DROP"
            ],
            capture_output=True,
            text=True
        )

        if result.returncode != 0:

            logging.error(
                "Échec du déblocage de %s : %s",
                ip,
                result.stderr
            )

            print("Erreur de déblocage :", result.stderr)
            return False

        self.blocked_ips.discard(ip)

        logging.info("IP débloquée : %s", ip)

        print(f"IP débloquée : {ip}")

        return True


import re
import time
import ipaddress
from pathlib import Path
from collections import defaultdict, deque


class SSHBruteForceDetector:

    def __init__(
        self,
        log_file="/var/log/auth.log",
        threshold=3,
        time_window=60
    ):
        self.log_file = Path(log_file)
        self.threshold = threshold
        self.time_window = time_window

        self.failures = defaultdict(deque)
        self.alerted_ips = set()

        self.pattern = re.compile(
            r"Failed password for (?:invalid user )?\S+ "
            r"from (?P<ip>\d{1,3}(?:\.\d{1,3}){3})"
        )

        self.repeat_pattern = re.compile(
            r"message repeated (?P<count>\d+) times:"
        )

        self.offset = 0
        self.inode = None

        if self.log_file.exists():
            stat = self.log_file.stat()
            self.offset = stat.st_size
            self.inode = stat.st_ino
        else:
            print(
                f"AVERTISSEMENT : journal SSH introuvable : "
                f"{self.log_file}"
            )

    def check(self):

        alerts = []

        if not self.log_file.exists():
            return alerts

        try:
            stat = self.log_file.stat()

            if (
                self.inode != stat.st_ino
                or stat.st_size < self.offset
            ):
                self.offset = 0
                self.inode = stat.st_ino

            with self.log_file.open(
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as log:

                log.seek(self.offset)
                lines = log.readlines()
                self.offset = log.tell()

        except OSError as error:
            print(f"Erreur lecture journal SSH : {error}")
            return alerts

        current_time = time.monotonic()

        for line in lines:

            if "Failed password" not in line:
                continue

            match = self.pattern.search(line)

            if not match:
                continue

            src_ip = match.group("ip")

            try:
                ipaddress.IPv4Address(src_ip)
            except ipaddress.AddressValueError:
                continue

            repeat_match = self.repeat_pattern.search(line)

            repetitions = (
                int(repeat_match.group("count"))
                if repeat_match
                else 0
            )

            total_failures = 1 + repetitions

            failures = self.failures[src_ip]

            for _ in range(total_failures):
                failures.append(current_time)

            while (
                failures
                and current_time - failures[0] > self.time_window
            ):
                failures.popleft()

            print(
                f"[SSH] {src_ip} : "
                f"{len(failures)} échecs détectés"
            )

            if (
                len(failures) >= self.threshold
                and src_ip not in self.alerted_ips
            ):

                self.alerted_ips.add(src_ip)

                alerts.append({
                    "decision": "ATTACK",
                    "attack_type": "SSH_BRUTE_FORCE",
                    "src_ip": src_ip,
                    "dst_port": 22,
                    "failed_attempts": len(failures),
                    "time_window": self.time_window
                })

        return alerts

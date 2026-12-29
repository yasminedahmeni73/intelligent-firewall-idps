from collections import defaultdict
import pandas as pd


class ScanDetector:

    def __init__(self, port_threshold=8, time_window=5):
        self.port_threshold = port_threshold
        self.time_window = time_window

    def detect(self, flows):
        events = defaultdict(list)

        flows = flows.copy()
        flows["timestamp"] = pd.to_datetime(
            flows["timestamp"], errors="coerce"
        )

        for _, flow in flows.iterrows():
            src_ip = flow.get("src_ip")
            dst_ip = flow.get("dst_ip")
            dst_port = flow.get("dst_port")
            timestamp = flow.get("timestamp")

            if pd.isna(timestamp):
                continue

            if pd.isna(src_ip) or pd.isna(dst_ip):
                continue

            try:
                dst_port = int(dst_port)
            except (TypeError, ValueError):
                continue

            events[(src_ip, dst_ip)].append(
                (timestamp, dst_port)
            )

        alerts = {}

        for (src_ip, dst_ip), connections in events.items():
            connections.sort(key=lambda item: item[0])

            for i, (start, _) in enumerate(connections):
                end = start + pd.Timedelta(seconds=self.time_window)

                ports = {
                    port
                    for timestamp, port in connections[i:]
                    if timestamp <= end
                }

                if len(ports) >= self.port_threshold:
                    alerts[(src_ip, dst_ip)] = {
                        "decision": "ATTACK",
                        "attack_type": "PORT_SCAN",
                        "src_ip": src_ip,
                        "dst_ip": dst_ip,
                        "ports_detected": sorted(ports),
                        "ports_count": len(ports),
                        "start_time": str(start),
                        "end_time": str(end)
                    }
                    break

        return alerts

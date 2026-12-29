
import pandas as pd


class DoSDetector:

    def __init__(self, flow_threshold=15, time_window=5):
        self.flow_threshold = flow_threshold
        self.time_window = time_window

    def detect(self, flows):

        if flows.empty:
            return []

        data = flows.copy()

        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

        data["dst_port"] = pd.to_numeric(
            data["dst_port"],
            errors="coerce"
        )

        data = data.dropna(
            subset=["timestamp", "src_ip", "dst_ip", "dst_port"]
        )

        data = data[
            (data["protocol"] == 6)
            & (data["dst_port"].isin([80, 443]))
        ].copy()

        alerts = []

        for (src_ip, dst_ip), group in data.groupby(
            ["src_ip", "dst_ip"]
        ):

            group = group.sort_values("timestamp").reset_index(
                drop=True
            )

            timestamps = group["timestamp"]

            for index, current_time in enumerate(timestamps):

                start_time = current_time - pd.Timedelta(
                    seconds=self.time_window
                )

                window = group[
                    (timestamps >= start_time)
                    & (timestamps <= current_time)
                ]

                if len(window) >= self.flow_threshold:

                    alerts.append({
                        "decision": "SUSPECT",
                        "attack_type": "DOS_HULK",
                        "src_ip": src_ip,
                        "dst_ip": dst_ip,
                        "dst_port": 80,
                        "flows_detected": len(window),
                        "time_window": self.time_window,
                        "start_time": str(window.iloc[0]["timestamp"]),
                        "end_time": str(current_time)
                    })

                    break

        return alerts

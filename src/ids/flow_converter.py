
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

PREPROCESSOR_FILE = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "mixed_ml"
    / "mixed_preprocessors.joblib"
)


class FlowConverter:

    def __init__(self):
        import joblib

        preprocessors = joblib.load(PREPROCESSOR_FILE)
        self.features = list(preprocessors["features"])

        self.column_mapping = {
            "Destination Port": "dst_port",
            "Flow Duration": "flow_duration",
            "Total Fwd Packets": "tot_fwd_pkts",
            "Total Backward Packets": "tot_bwd_pkts",
            "Total Length of Fwd Packets": "totlen_fwd_pkts",
            "Total Length of Bwd Packets": "totlen_bwd_pkts",
            "Fwd Packet Length Max": "fwd_pkt_len_max",
            "Fwd Packet Length Min": "fwd_pkt_len_min",
            "Fwd Packet Length Mean": "fwd_pkt_len_mean",
            "Fwd Packet Length Std": "fwd_pkt_len_std",
            "Bwd Packet Length Max": "bwd_pkt_len_max",
            "Bwd Packet Length Min": "bwd_pkt_len_min",
            "Bwd Packet Length Mean": "bwd_pkt_len_mean",
            "Bwd Packet Length Std": "bwd_pkt_len_std",
            "Flow Bytes/s": "flow_byts_s",
            "Flow Packets/s": "flow_pkts_s",
            "Flow IAT Mean": "flow_iat_mean",
            "Flow IAT Std": "flow_iat_std",
            "Flow IAT Max": "flow_iat_max",
            "Flow IAT Min": "flow_iat_min",
            "Fwd IAT Total": "fwd_iat_tot",
            "Fwd IAT Mean": "fwd_iat_mean",
            "Fwd IAT Std": "fwd_iat_std",
            "Fwd IAT Max": "fwd_iat_max",
            "Fwd IAT Min": "fwd_iat_min",
            "Bwd IAT Total": "bwd_iat_tot",
            "Bwd IAT Mean": "bwd_iat_mean",
            "Bwd IAT Std": "bwd_iat_std",
            "Bwd IAT Max": "bwd_iat_max",
            "Bwd IAT Min": "bwd_iat_min",
            "Fwd PSH Flags": "fwd_psh_flags",
            "Fwd Header Length": "fwd_header_len",
            "Bwd Header Length": "bwd_header_len",
            "Fwd Packets/s": "fwd_pkts_s",
            "Bwd Packets/s": "bwd_pkts_s",
            "Min Packet Length": "pkt_len_min",
            "Max Packet Length": "pkt_len_max",
            "Packet Length Mean": "pkt_len_mean",
            "Packet Length Std": "pkt_len_std",
            "Packet Length Variance": "pkt_len_var",
            "FIN Flag Count": "fin_flag_cnt",
            "SYN Flag Count": "syn_flag_cnt",
            "RST Flag Count": "rst_flag_cnt",
            "PSH Flag Count": "psh_flag_cnt",
            "ACK Flag Count": "ack_flag_cnt",
            "URG Flag Count": "urg_flag_cnt",
            "ECE Flag Count": "ece_flag_cnt",
            "Down/Up Ratio": "down_up_ratio",
            "Average Packet Size": "pkt_size_avg",
            "Avg Fwd Segment Size": "fwd_seg_size_avg",
            "Avg Bwd Segment Size": "bwd_seg_size_avg",
            "Fwd Header Length.1": "fwd_header_len",
            "Subflow Fwd Packets": "subflow_fwd_pkts",
            "Subflow Fwd Bytes": "subflow_fwd_byts",
            "Subflow Bwd Packets": "subflow_bwd_pkts",
            "Subflow Bwd Bytes": "subflow_bwd_byts",
            "Init_Win_bytes_forward": "init_fwd_win_byts",
            "Init_Win_bytes_backward": "init_bwd_win_byts",
            "act_data_pkt_fwd": "fwd_act_data_pkts",
            "min_seg_size_forward": "fwd_seg_size_min",
            "Active Mean": "active_mean",
            "Active Std": "active_std",
            "Active Max": "active_max",
            "Active Min": "active_min",
            "Idle Mean": "idle_mean",
            "Idle Std": "idle_std",
            "Idle Max": "idle_max",
            "Idle Min": "idle_min",
        }

    def convert(self, csv_file):

        df = pd.read_csv(csv_file)

        missing = [
            column
            for column in self.column_mapping.values()
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Colonnes CICFlowMeter manquantes : {missing}"
            )

        result = pd.DataFrame(index=df.index)

        for feature in self.features:
            source_column = self.column_mapping.get(feature)

            if source_column is None:
                raise ValueError(
                    f"Aucune correspondance pour : {feature}"
                )

            result[feature] = pd.to_numeric(
                df[source_column],
                errors="coerce"
            )

        result = result.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return result

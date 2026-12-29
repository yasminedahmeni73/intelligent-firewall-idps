import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "dataset/original/MachineLearningCVE"

FILES = {
    "Monday": "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday": "Wednesday-workingHours.pcap_ISCX.csv",
    "Friday": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
}

TARGET_CLASSES = [
    "BENIGN",
    "DoS Hulk",
    "PortScan",
    "SSH-Patator"
]

for day, filename in FILES.items():

    file_path = DATA_DIR / filename

    print(f"\n========== {day} ==========")

    df = pd.read_csv(
        file_path,
        usecols=lambda col: col.strip() == "Label"
    )

    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()

    df = df[df["Label"].isin(TARGET_CLASSES)]

    print("Nombre de lignes :", len(df))
    print(df["Label"].value_counts())

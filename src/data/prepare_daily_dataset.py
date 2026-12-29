import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "dataset/original/MachineLearningCVE"
OUTPUT_DIR = BASE_DIR / "dataset/processed/daily"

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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for day, filename in FILES.items():

    print(f"\nTraitement de {day}...")

    file_path = DATA_DIR / filename

    df = pd.read_csv(file_path, low_memory=False)

    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()

    df = df[df["Label"].isin(TARGET_CLASSES)].copy()

    df["Day"] = day

    output_file = OUTPUT_DIR / f"{day.lower()}.csv"

    df.to_csv(output_file, index=False)

    print("Lignes conservées :", len(df))
    print("Fichier sauvegardé :", output_file)
    print(df["Label"].value_counts())

print("\nPréparation terminée.")

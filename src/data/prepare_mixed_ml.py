import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "dataset/processed/daily"
OUTPUT_DIR = BASE_DIR / "dataset/processed/mixed_ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DAYS = ["monday", "tuesday", "wednesday", "friday"]

LABELS = ["BENIGN", "DoS Hulk", "PortScan", "SSH-Patator"]

CHUNK_SIZE = 20000

# 7500 BENIGN par jour = maximum 30000 BENIGN
MAX_BENIGN_PER_DAY = 7500

# Maximum par type d'attaque
MAX_PER_ATTACK = 10000

RANDOM_STATE = 42


# ==================================================
# ECHANTILLONNAGE D'UNE JOURNEE
# ==================================================

def sample_day(day):

    print(f"\n========== {day.upper()} ==========")

    file_path = DATA_DIR / f"{day}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    # Première lecture : compter les classes
    counts = {label: 0 for label in LABELS}

    for chunk in pd.read_csv(
        file_path,
        usecols=["Label"],
        chunksize=CHUNK_SIZE
    ):

        chunk["Label"] = chunk["Label"].astype(str).str.strip()

        values = chunk["Label"].value_counts()

        for label, count in values.items():
            if label in counts:
                counts[label] += int(count)

    print("Distribution originale :", counts)

    limits = {
        "BENIGN": MAX_BENIGN_PER_DAY,
        "DoS Hulk": MAX_PER_ATTACK,
        "PortScan": MAX_PER_ATTACK,
        "SSH-Patator": MAX_PER_ATTACK
    }

    samples = {label: [] for label in LABELS}
    seen = {label: 0 for label in LABELS}
    allocated = {label: 0 for label in LABELS}

    # Deuxième lecture : sélectionner les exemples
    for chunk_index, chunk in enumerate(
        pd.read_csv(file_path, chunksize=CHUNK_SIZE)
    ):

        chunk.columns = chunk.columns.str.strip()
        chunk["Label"] = chunk["Label"].astype(str).str.strip()

        for label in LABELS:

            subset = chunk[chunk["Label"] == label]

            total = counts[label]

            if subset.empty or total == 0:
                continue

            seen[label] += len(subset)

            limit = min(limits[label], total)

            target = int(limit * seen[label] / total)

            quota = target - allocated[label]

            if quota > 0:

                quota = min(quota, len(subset))

                selected = subset.sample(
                    n=quota,
                    random_state=RANDOM_STATE + chunk_index
                )

                samples[label].append(selected)

                allocated[label] += quota

    frames = []

    for label in LABELS:

        if samples[label]:
            frames.append(
                pd.concat(samples[label], ignore_index=True)
            )

    if not frames:
        raise ValueError(f"Aucune donnée sélectionnée pour {day}")

    result = pd.concat(frames, ignore_index=True)

    result["Day"] = day

    result = result.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("Échantillon sélectionné :", len(result))
    print("Distribution :", result["Label"].value_counts().to_dict())

    del samples, frames
    gc.collect()

    return result


# ==================================================
# CHARGEMENT ET FUSION DES QUATRE JOURNEES
# ==================================================

print("\n========== FUSION DES DATASETS ==========")

daily_samples = []

for day in DAYS:

    day_sample = sample_day(day)

    daily_samples.append(day_sample)

    gc.collect()

df = pd.concat(
    daily_samples,
    ignore_index=True,
    sort=False
)

del daily_samples
gc.collect()

df = df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("\n========== DATASET FUSIONNE ==========")
print("Nombre total de lignes :", len(df))
print("Distribution des classes :")
print(df["Label"].value_counts())

print("\nDistribution par jour :")
print(pd.crosstab(df["Day"], df["Label"]))


# ==================================================
# PREPARATION DES FEATURES ET DES LABELS
# ==================================================

print("\n========== PREPARATION DES FEATURES ==========")

y = (
    df["Label"] != "BENIGN"
).astype(np.int8).to_numpy()

X = df.drop(
    columns=["Label", "Day"],
    errors="ignore"
)

X = X.apply(pd.to_numeric, errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

feature_names = X.columns.to_numpy()

del df
gc.collect()

print("Nombre initial de features :", X.shape[1])


# ==================================================
# SEPARATION TRAIN / TEST
# ==================================================

print("\n========== SEPARATION TRAIN / TEST ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

del X
gc.collect()

print("Train :", X_train.shape)
print("Test :", X_test.shape)

print("Distribution Train :", np.unique(y_train, return_counts=True))
print("Distribution Test :", np.unique(y_test, return_counts=True))


# ==================================================
# NETTOYAGE DES FEATURES
# ==================================================

print("\n========== NETTOYAGE DES FEATURES ==========")

valid_columns = X_train.columns[
    X_train.notna().any()
]

X_train = X_train[valid_columns]
X_test = X_test.reindex(columns=valid_columns)

variable_columns = X_train.columns[
    X_train.nunique(dropna=True) > 1
]

X_train = X_train[variable_columns]
X_test = X_test[variable_columns]

feature_names = variable_columns.to_numpy()

print("Nombre de features conservées :", len(feature_names))


# ==================================================
# IMPUTATION
# ==================================================

print("\n========== IMPUTATION ==========")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

gc.collect()


# ==================================================
# NORMALISATION
# ==================================================

print("\n========== NORMALISATION ==========")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = X_train.astype(np.float32)
X_test = X_test.astype(np.float32)


# ==================================================
# SAUVEGARDE
# ==================================================

print("\n========== SAUVEGARDE ==========")

dataset_file = OUTPUT_DIR / "mixed.npz"

np.savez_compressed(
    dataset_file,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    features=feature_names
)

preprocessor_file = OUTPUT_DIR / "mixed_preprocessors.joblib"

joblib.dump(
    {
        "imputer": imputer,
        "scaler": scaler,
        "features": feature_names
    },
    preprocessor_file
)

print("Dataset sauvegardé :", dataset_file)
print("Préprocesseurs sauvegardés :", preprocessor_file)

print("\n========== PREPARATION TERMINEE ==========")
print("Train :", X_train.shape)
print("Test :", X_test.shape)
print("Features :", len(feature_names))
print("Classes :", np.unique(y_train, return_counts=True))



import pandas as pd
import numpy as np
import gc
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "dataset/processed/daily"
OUTPUT_DIR = BASE_DIR / "dataset/processed/daily_ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DAYS = ["monday", "tuesday", "wednesday", "friday"]

LABELS = ["BENIGN", "DoS Hulk", "PortScan", "SSH-Patator"]

CHUNK_SIZE = 20000

MAX_BENIGN = 30000
MAX_PER_ATTACK = 10000

RANDOM_STATE = 42


# ==================================================
# ÉCHANTILLONNAGE RÉPARTI SUR TOUTE LA JOURNÉE
# ==================================================

def sample_day(day):

    print(f"\nLecture de {day.upper()}...")

    file_path = DATA_DIR / f"{day}.csv"

    # Première lecture : compter les lignes par classe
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

    # Nombre maximal de lignes à sélectionner
    limits = {
        "BENIGN": MAX_BENIGN,
        "DoS Hulk": MAX_PER_ATTACK,
        "PortScan": MAX_PER_ATTACK,
        "SSH-Patator": MAX_PER_ATTACK
    }

    samples = {label: [] for label in LABELS}

    seen = {label: 0 for label in LABELS}
    allocated = {label: 0 for label in LABELS}

    # Deuxième lecture : échantillonnage par blocs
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

                selected = subset.sample(
                    n=quota,
                    random_state=RANDOM_STATE + chunk_index
                )

                samples[label].append(selected)

                allocated[label] += quota

    # Regrouper les échantillons
    frames = []

    for label in LABELS:

        if samples[label]:

            frames.append(
                pd.concat(samples[label], ignore_index=True)
            )

    if not frames:
        raise ValueError(f"Aucune donnée trouvée pour {day}")

    result = pd.concat(frames, ignore_index=True)

    result = result.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("Échantillon sélectionné :", len(result))

    print(
        "Distribution sélectionnée :",
        result["Label"].value_counts().to_dict()
    )

    del samples, frames
    gc.collect()

    return result


# ==================================================
# PRÉPARATION DES FEATURES ET DES LABELS
# ==================================================

def prepare_features(df):

    # BENIGN = 0
    # Toute attaque = 1
    y = (
        df["Label"] != "BENIGN"
    ).astype(np.int8).to_numpy()

    # Supprimer Label et Day
    X = df.drop(
        columns=["Label", "Day"],
        errors="ignore"
    )

    # Conversion numérique
    X = X.apply(pd.to_numeric, errors="coerce")

    # Remplacer les valeurs infinies
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


# ==================================================
# CHARGEMENT DES ÉCHANTILLONS
# ==================================================

print("\n========== ÉCHANTILLONNAGE ==========")

daily_samples = {}

for day in DAYS:

    daily_samples[day] = sample_day(day)


# ==================================================
# PRÉPARATION DES 4 EXPÉRIENCES
# ==================================================

for test_day in DAYS:

    print(
        f"\n========== TEST : {test_day.upper()} =========="
    )

    # Les autres journées constituent Train
    train_days = [
        day for day in DAYS
        if day != test_day
    ]

    train_df = pd.concat(
        [daily_samples[day] for day in train_days],
        ignore_index=True
    )

    test_df = daily_samples[test_day].copy()

    # Préparer X et y
    X_train, y_train = prepare_features(train_df)

    X_test, y_test = prepare_features(test_df)

    # Libérer les DataFrames bruts
    del train_df
    del test_df

    # Supprimer les colonnes entièrement vides dans Train
    valid_columns = X_train.columns[
        X_train.notna().any()
    ]

    X_train = X_train[valid_columns]

    X_test = X_test.reindex(
        columns=valid_columns
    )

    # Supprimer les colonnes constantes dans Train
    variable_columns = X_train.columns[
        X_train.nunique(dropna=True) > 1
    ]

    X_train = X_train[variable_columns]

    X_test = X_test[variable_columns]

    # Imputation : ajustement sur Train uniquement
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)

    X_test = imputer.transform(X_test)

    # Normalisation : ajustement sur Train uniquement
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_test = scaler.transform(X_test)

    # Sauvegarde des données
    output_file = OUTPUT_DIR / f"{test_day}.npz"

    np.savez_compressed(
        output_file,
        X_train=X_train.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=y_train,
        y_test=y_test,
        features=variable_columns.to_numpy()
    )

    # Sauvegarder les préprocesseurs
    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler
        },
        OUTPUT_DIR / f"{test_day}_preprocessors.joblib"
    )

    # Afficher les résultats
    print("\nRésultats :")

    print("Train :", X_train.shape)
    print("Test :", X_test.shape)

    print("Train BENIGN :", int(np.sum(y_train == 0)))
    print("Train ATTACK :", int(np.sum(y_train == 1)))

    print("Test BENIGN :", int(np.sum(y_test == 0)))
    print("Test ATTACK :", int(np.sum(y_test == 1)))

    print("Features :", len(variable_columns))

    print("Fichier sauvegardé :", output_file)

    # Libérer la mémoire
    del X_train, X_test
    del y_train, y_test
    del valid_columns, variable_columns
    del imputer, scaler

    gc.collect()


# ==================================================
# FIN
# ==================================================

del daily_samples
gc.collect()

print("\n========== PRÉPARATION TERMINÉE ==========")

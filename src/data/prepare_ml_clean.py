
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "dataset/processed/dataset_balanced.csv"
OUTPUT_DIR = BASE_DIR / "dataset/processed/ml_final"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("===== PREPARATION ML SANS DATA LEAKAGE =====")

# 1. Chargement du dataset
df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Dimensions initiales :", df.shape)

# 2. Nettoyage des valeurs infinies
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(subset=["Label"], inplace=True)

# 3. Conversion des caractéristiques en numérique
for col in df.columns:
    if col != "Label":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Suppression des lignes sans aucune caractéristique
feature_cols = [c for c in df.columns if c != "Label"]
df = df.loc[df[feature_cols].notna().any(axis=1)].copy()

# 5. Suppression globale des doublons exacts
before = len(df)
df.drop_duplicates(inplace=True)

print("Doublons supprimés :", before - len(df))

# 6. Séparation X et y
X = df.drop(columns=["Label"])
y = df["Label"]

# 7. Encodage des classes
encoder = LabelEncoder()
y = encoder.fit_transform(y)

print("\nClasses :")
for name, value in zip(encoder.classes_, encoder.transform(encoder.classes_)):
    print(name, "=", value)

# 8. Séparation Train / Test AVANT imputation et standardisation
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDimensions avant prétraitement :")
print("Train :", X_train.shape)
print("Test :", X_test.shape)

# 9. Supprimer les colonnes constantes en se basant UNIQUEMENT sur Train
constant_cols = X_train.columns[
    X_train.nunique(dropna=False) <= 1
]

X_train = X_train.drop(columns=constant_cols)
X_test = X_test.drop(columns=constant_cols)

print("Colonnes constantes supprimées :", len(constant_cols))

# 10. Imputation : médianes calculées uniquement sur Train
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# 11. Standardisation : paramètres calculés uniquement sur Train
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 12. Sauvegarde
np.savez_compressed(
    OUTPUT_DIR / "train_test.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

pd.Series(
    X.columns.drop(constant_cols)
).to_csv(
    OUTPUT_DIR / "features.csv",
    index=False,
    header=["Feature"]
)

pd.Series(encoder.classes_).to_csv(
    OUTPUT_DIR / "labels.csv",
    index=False,
    header=["Label"]
)

np.savez(
    OUTPUT_DIR / "preprocessors.npz",
    imputer_statistics=imputer.statistics_,
    scaler_mean=scaler.mean_,
    scaler_scale=scaler.scale_
)

print("\n===== RESULTAT FINAL =====")
print("Train :", X_train.shape)
print("Test :", X_test.shape)
print("Features :", X_train.shape[1])
print("Classes :", len(encoder.classes_))
print("Dataset sauvegardé dans :", OUTPUT_DIR)

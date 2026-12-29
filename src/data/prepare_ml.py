
from pathlib import Path
import pandas as pd
import numpy as np
import gc

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ==================================================
# 1. CONFIGURATION
# ==================================================

SOURCE = Path("dataset/processed/dataset_balanced.csv")
SORTIE = Path("dataset/processed/ml")

SORTIE.mkdir(parents=True, exist_ok=True)

GRAINE = 42
TAILLE_CHUNK = 10000
TEST_SIZE = 0.20

# ==================================================
# 2. CHARGEMENT
# ==================================================

def charger_dataset():

    print("Chargement du dataset...")

    df = pd.read_csv(SOURCE)

    print("Dimensions initiales :", df.shape)

    return df


# ==================================================
# 3. NETTOYAGE
# ==================================================

def nettoyer_dataset(df):

    print("\nNettoyage des donnees...")

    df = df.replace([np.inf, -np.inf], np.nan)

    # Supprimer les lignes sans label
    df = df.dropna(subset=["Label"]).copy()

    # Supprimer les colonnes entierement vides
    df = df.dropna(axis=1, how="all")

    # Convertir les features en numerique
    for colonne in df.columns:

        if colonne != "Label":
            df[colonne] = pd.to_numeric(
                df[colonne],
                errors="coerce"
            )

    # Supprimer les lignes dont toutes les features sont manquantes
    features = [c for c in df.columns if c != "Label"]

    df = df.dropna(
        subset=features,
        how="all"
    ).copy()

    # Remplacer les valeurs manquantes par la mediane
    medians = df[features].median()

    df[features] = df[features].fillna(medians)

    # Supprimer les colonnes constantes
    colonnes_constantes = [
        c for c in features
        if df[c].nunique() <= 1
    ]

    df = df.drop(columns=colonnes_constantes)

    print("Colonnes constantes supprimees :",
          len(colonnes_constantes))

    print("Dimensions apres nettoyage :", df.shape)

    print("Valeurs manquantes restantes :",
          df.isna().sum().sum())

    return df


# ==================================================
# 4. SEPARATION X ET Y
# ==================================================

def separer_donnees(df):

    print("\nSeparation des features et des labels...")

    X = df.drop(columns=["Label"])
    y = df["Label"]

    encodeur = LabelEncoder()
    y = encodeur.fit_transform(y)

    print("\nEncodage des classes :")

    for classe, valeur in zip(
        encodeur.classes_,
        encodeur.transform(encodeur.classes_)
    ):
        print(classe, "=", valeur)

    return X, y, encodeur


# ==================================================
# 5. DIVISION TRAIN / TEST
# ==================================================

def diviser_donnees(X, y):

    print("\nDivision Train / Test...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=GRAINE,
        stratify=y
    )

    print("Train :", X_train.shape)
    print("Test :", X_test.shape)

    return X_train, X_test, y_train, y_test


# ==================================================
# 6. NORMALISATION
# ==================================================

def normaliser(X_train, X_test):

    print("\nStandardisation...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


# ==================================================
# 7. SAUVEGARDE
# ==================================================

def sauvegarder(
    X_train,
    X_test,
    y_train,
    y_test,
    encodeur,
    scaler,
    colonnes
):

    print("\nSauvegarde des donnees...")

    np.savez_compressed(
        SORTIE / "train_test.npz",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    pd.Series(
        colonnes
    ).to_csv(
        SORTIE / "features.csv",
        index=False,
        header=["feature"]
    )

    pd.Series(
        encodeur.classes_
    ).to_csv(
        SORTIE / "labels.csv",
        index=False,
        header=["label"]
    )

    np.savez(
        SORTIE / "scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_
    )


# ==================================================
# 8. PROGRAMME PRINCIPAL
# ==================================================

def main():

    print("=" * 60)
    print("PREPARATION MACHINE LEARNING")
    print("=" * 60)

    df = charger_dataset()

    df = nettoyer_dataset(df)

    X, y, encodeur = separer_donnees(df)

    X_train, X_test, y_train, y_test = diviser_donnees(X, y)

    colonnes = X.columns.tolist()

    X_train_scaled, X_test_scaled, scaler = normaliser(
        X_train,
        X_test
    )

    sauvegarder(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        encodeur,
        scaler,
        colonnes
    )

    print("\n" + "=" * 60)
    print("PREPARATION TERMINEE")
    print("=" * 60)

    print("Features :", len(colonnes))
    print("Train :", len(y_train))
    print("Test :", len(y_test))

    print("\nFichiers enregistres dans :", SORTIE)

    del df, X, X_train, X_test
    gc.collect()


if __name__ == "__main__":
    main()

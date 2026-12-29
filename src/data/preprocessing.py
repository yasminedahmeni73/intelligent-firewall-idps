
from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. CONFIGURATION
# ==================================================

DOSSIER_SOURCE = Path("dataset/original")
DOSSIER_SORTIE = Path("dataset/processed")

DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)

FICHIER_SORTIE = DOSSIER_SORTIE / "dataset_filtered.csv"

TAILLE_CHUNK = 10000

CLASSES_CIBLES = [
    "BENIGN",
    "PortScan",
    "SSH-Patator",
    "DoS Hulk"
]


# ==================================================
# 2. PREPARATION D'UN BLOC
# ==================================================

def traiter_chunk(df):

    # Uniformiser les noms des colonnes
    df.columns = (
        df.columns
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
    )

    if "Label" not in df.columns:
        return None

    # Normaliser les etiquettes
    df["Label"] = df["Label"].astype("string").str.strip()

    # Conserver uniquement les classes ciblees
    df = df[df["Label"].isin(CLASSES_CIBLES)].copy()

    if df.empty:
        return None

    # Convertir les caracteristiques en numerique
    colonnes_features = [
        col for col in df.columns if col != "Label"
    ]

    for colonne in colonnes_features:
        df[colonne] = pd.to_numeric(
            df[colonne],
            errors="coerce"
        )

    # Remplacer les valeurs infinies
    df = df.replace([np.inf, -np.inf], np.nan)

    # Supprimer les lignes sans Label
    df = df.dropna(subset=["Label"])

    # Supprimer les lignes dont toutes les features sont manquantes
    df = df.dropna(
        subset=colonnes_features,
        how="all"
    )

    # Supprimer les doublons dans le bloc
    df = df.drop_duplicates()

    return df


# ==================================================
# 3. CHARGEMENT ET TRAITEMENT PROGRESSIF
# ==================================================

def charger_et_traiter():

    fichiers = sorted(DOSSIER_SOURCE.rglob("*.csv"))

    if not fichiers:
        raise FileNotFoundError(
            f"Aucun fichier CSV trouve dans {DOSSIER_SOURCE}"
        )

    # Recommencer le fichier de sortie
    if FICHIER_SORTIE.exists():
        FICHIER_SORTIE.unlink()

    total_lignes = 0
    distribution = {}
    premier_bloc = True

    for fichier in fichiers:

        print("\nChargement :", fichier.name)

        try:
            lecteur = pd.read_csv(
                fichier,
                chunksize=TAILLE_CHUNK,
                low_memory=False,
                encoding="utf-8-sig"
            )

            for numero, chunk in enumerate(lecteur, start=1):

                df = traiter_chunk(chunk)

                if df is None or df.empty:
                    continue

                # Enregistrer progressivement
                df.to_csv(
                    FICHIER_SORTIE,
                    mode="w" if premier_bloc else "a",
                    header=premier_bloc,
                    index=False
                )

                premier_bloc = False

                total_lignes += len(df)

                # Calculer la distribution des classes
                comptes = df["Label"].value_counts()

                for classe, nombre in comptes.items():
                    distribution[classe] = (
                        distribution.get(classe, 0) + nombre
                    )

                print(
                    f"Bloc {numero} : {len(df)} lignes conservees"
                )

                del df
                del chunk

        except Exception as erreur:
            print(f"Erreur avec {fichier.name} : {erreur}")
            raise

    if premier_bloc:
        raise ValueError("Aucune ligne exploitable trouvee.")

    # ==================================================
    # 4. RESULTATS
    # ==================================================

    print("\n" + "=" * 60)
    print("PREPARATION TERMINEE")
    print("=" * 60)

    print("Nombre total de lignes :", total_lignes)

    print("\nDistribution des classes :")

    for classe, nombre in sorted(distribution.items()):
        print(f"{classe:<20} : {nombre}")

    print("\nFichier enregistre :", FICHIER_SORTIE)


# ==================================================
# 5. PROGRAMME PRINCIPAL
# ==================================================

def main():

    print("=" * 60)
    print("PREPARATION DU DATASET CIC-IDS2017")
    print("=" * 60)

    print("Mode : traitement par blocs")
    print("Taille des blocs :", TAILLE_CHUNK)

    charger_et_traiter()


if __name__ == "__main__":
    main()

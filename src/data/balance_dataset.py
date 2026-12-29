
from pathlib import Path
import pandas as pd

# Configuration
FICHIER_SOURCE = Path("dataset/processed/dataset_filtered.csv")
FICHIER_SORTIE = Path("dataset/processed/dataset_balanced.csv")

TAILLE_CHUNK = 10000
NOMBRE_CIBLE = 50000
GRAINE = 42

def main():

    print("=" * 60)
    print("EQUILIBRAGE DU DATASET CIC-IDS2017")
    print("=" * 60)

    # Premier passage : compter les lignes
    compteurs = {}

    for chunk in pd.read_csv(
        FICHIER_SOURCE,
        chunksize=TAILLE_CHUNK
    ):
        valeurs = chunk["Label"].value_counts()

        for classe, nombre in valeurs.items():
            compteurs[classe] = (
                compteurs.get(classe, 0) + nombre
            )

    print("\nDistribution initiale :")
    for classe, nombre in compteurs.items():
        print(classe, ":", nombre)

    # Deuxième passage : échantillonnage
    reservoirs = {}

    for classe in compteurs:
        reservoirs[classe] = pd.DataFrame()

    for chunk in pd.read_csv(
        FICHIER_SOURCE,
        chunksize=TAILLE_CHUNK
    ):

        for classe in compteurs:

            donnees = chunk[chunk["Label"] == classe]

            if donnees.empty:
                continue

            reservoirs[classe] = pd.concat(
                [reservoirs[classe], donnees],
                ignore_index=True
            )

            limite = min(NOMBRE_CIBLE, compteurs[classe])

            if len(reservoirs[classe]) > limite:
                reservoirs[classe] = (
                    reservoirs[classe]
                    .sample(n=limite, random_state=GRAINE)
                    .reset_index(drop=True)
                )

    # Fusionner les classes
    resultat = pd.concat(
        reservoirs.values(),
        ignore_index=True
    )

    # Mélanger les données
    resultat = resultat.sample(
        frac=1,
        random_state=GRAINE
    ).reset_index(drop=True)

    # Enregistrer
    resultat.to_csv(FICHIER_SORTIE, index=False)

    print("\nDistribution finale :")
    print(resultat["Label"].value_counts())

    print("\nNombre total :", len(resultat))
    print("Fichier :", FICHIER_SORTIE)

if __name__ == "__main__":
    main()

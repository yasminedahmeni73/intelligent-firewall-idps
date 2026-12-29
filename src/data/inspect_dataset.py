
import pandas as pd
from pathlib import Path
from collections import Counter
import os

# Chemins du projet
DOSSIER_DATASET = Path("dataset/original")
DOSSIER_RESULTATS = Path("dataset/processed")

DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)

# Vérifier l'existence du dossier
if not DOSSIER_DATASET.exists():
    raise FileNotFoundError(
        f"Dossier introuvable : {DOSSIER_DATASET}"
    )

# Récupérer tous les fichiers CSV
fichiers = sorted(DOSSIER_DATASET.rglob("*.csv"))

if not fichiers:
    raise FileNotFoundError(
        "Aucun fichier CSV trouvé dans dataset/original/"
    )

print("=" * 70)
print("       ANALYSE DU DATASET CIC-IDS2017")
print("=" * 70)

rapport = []
resultats_classes = []
resultats_manquants = []

# Analyser chaque fichier
for fichier in fichiers:

    print("\n" + "=" * 70)
    print("FICHIER :", fichier.name)
    print("=" * 70)

    # Lire uniquement l'en-tête
    entete = pd.read_csv(
        fichier,
        nrows=0,
        encoding="utf-8-sig"
    )

    colonnes = entete.columns.str.strip().tolist()

    # Identifier la colonne Label
    colonne_label = next(
        (c for c in colonnes if c.lower() == "label"),
        None
    )

    if colonne_label is None:
        print("ATTENTION : colonne Label introuvable.")
        continue

    # Caractéristiques du dataset
    print("\n1. NOMBRE DE COLONNES :", len(colonnes))

    caracteristiques = [
        c for c in colonnes
        if c != colonne_label
    ]

    print("\n2. CARACTERISTIQUES :")

    for i, nom in enumerate(caracteristiques, 1):
        print(f"{i}. {nom}")

    # Statistiques calculées par morceaux
    nombre_lignes = 0
    classes = Counter()
    valeurs_manquantes = Counter()

    for chunk in pd.read_csv(
        fichier,
        chunksize=100000,
        low_memory=False,
        encoding="utf-8-sig"
    ):

        chunk.columns = chunk.columns.str.strip()

        # Nettoyer les espaces inutiles
        chunk[colonne_label] = (
            chunk[colonne_label]
            .astype("string")
            .str.strip()
        )

        # Compter les lignes
        nombre_lignes += len(chunk)

        # Compter les classes
        classes.update(
            chunk[colonne_label].value_counts(
                dropna=False
            ).to_dict()
        )

        # Compter les valeurs manquantes
        valeurs_manquantes.update(
            chunk.isna().sum().to_dict()
        )

    # Affichage des statistiques
    print("\n3. NOMBRE DE LIGNES :", nombre_lignes)

    print("\n4. CLASSES PRESENTES :")

    for classe, nombre in classes.most_common():
        print(f"{classe}: {nombre:,}")

        resultats_classes.append({
            "Fichier": fichier.name,
            "Classe": classe,
            "Nombre": nombre
        })

    print("\n5. VALEURS MANQUANTES :")

    total_manquantes = 0

    for colonne in colonnes:

        nombre = valeurs_manquantes[colonne]

        if nombre > 0:
            print(f"{colonne}: {nombre:,}")

            resultats_manquants.append({
                "Fichier": fichier.name,
                "Colonne": colonne,
                "Valeurs manquantes": nombre
            })

            total_manquantes += nombre

    if total_manquantes == 0:
        print("Aucune valeur manquante.")

    # Ajouter les résultats au rapport
    rapport.append({
        "Fichier": fichier.name,
        "Nombre de lignes": nombre_lignes,
        "Nombre de colonnes": len(colonnes),
        "Nombre de caractéristiques": len(caracteristiques),
        "Nombre de classes": len(classes),
        "Valeurs manquantes": total_manquantes
    })


# Générer les rapports
df_rapport = pd.DataFrame(rapport)
df_classes = pd.DataFrame(resultats_classes)
df_manquants = pd.DataFrame(resultats_manquants)

df_rapport.to_csv(
    DOSSIER_RESULTATS / "inspection_summary.csv",
    index=False
)

df_classes.to_csv(
    DOSSIER_RESULTATS / "class_distribution.csv",
    index=False
)

df_manquants.to_csv(
    DOSSIER_RESULTATS / "missing_values.csv",
    index=False
)

print("\n" + "=" * 70)
print("             RESUME GENERAL")
print("=" * 70)

print(df_rapport.to_string(index=False))

print("\nNombre total de fichiers analysés :", len(rapport))

print("\nRapports enregistrés dans :")
print(DOSSIER_RESULTATS.resolve())

print("\nANALYSE TERMINEE !")

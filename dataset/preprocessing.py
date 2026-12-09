"""Prétraitement des données brutes (.raw) et génération des splits stratifiés.

Responsabilités :
    - Ouverture paresseuse des fichiers binaires via np.memmap (zéro duplication en RAM).
    - Chargement et validation de label_train.txt.
    - Création et sauvegarde de splits train / val stratifiés (et vérification de doublons).
    - Calcul des statistiques (moyenne / écart-type par canal) sur le split d'entraînement uniquement.
"""

from pathlib import Path

RAW_DIR = Path("dataset/raw")
PROCESSED_DIR = Path("dataset/data")

IMG_SHAPE = (56, 56, 3)
TRAIN_RAW_PATH = RAW_DIR / "db_train.raw"
TEST_RAW_PATH = RAW_DIR / "db_test.raw"
TRAIN_LABEL_PATH = RAW_DIR / "label_train.txt"

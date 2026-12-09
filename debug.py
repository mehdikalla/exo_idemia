"""Script d'inspection visuelle et de sanity check des données brutes (.raw).

Objectifs :
    1. Vérifier les dimensions binaires de db_train.raw (111 430 × 56 × 56 × 3) et db_test.raw.
    2. Vérifier l'ordre des canaux (RGB vs BGR) en comparant les rendus.
    3. Sauvegarder des planches contact des classes 0 et 1 dans results/visualization/
       pour identifier le critère implicite de classification.
"""

from pathlib import Path

RAW_DIR = Path("dataset/raw")
VIS_DIR = Path("results/visualization")
IMG_HEIGHT = 56
IMG_WIDTH = 56
IMG_CHANNELS = 3


def main() -> None:
    raise NotImplementedError("Script debug.py prêt à être implémenté.")


if __name__ == "__main__":
    main()

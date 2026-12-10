"""
dataset/preprocessing.py — Vérification et préparation du jeu de données brut.

Lit les fichiers binaires .raw sans saturer la RAM (memmap), regroupe les doublons
exacts par empreinte MD5 pour éviter toute fuite entre train et validation, construit
un découpage stratifié 90/10 et calcule les statistiques RGB sur le train uniquement.
"""

import os
import json
import hashlib
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

# --- Configuration des chemins et dimensions ---
RAW_DIR = "dataset/raw"
DATA_DIR = "dataset/data"

TRAIN_RAW_PATH = os.path.join(RAW_DIR, "db_train.raw")
TEST_RAW_PATH = os.path.join(RAW_DIR, "db_test.raw")
TRAIN_LABELS_PATH = os.path.join(RAW_DIR, "label_train.txt")

TRAIN_IDX_PATH = os.path.join(DATA_DIR, "train_idx.npy")
VAL_IDX_PATH = os.path.join(DATA_DIR, "val_idx.npy")
STATS_PATH = os.path.join(DATA_DIR, "stats.json")

IMG_HEIGHT = 56
IMG_WIDTH = 56
IMG_CHANNELS = 3
BYTES_PER_IMAGE = IMG_HEIGHT * IMG_WIDTH * IMG_CHANNELS

NB_TRAIN = 111430
NB_TEST = 10130


def open_raw_memmap(path, expected_count=None):
    """
    Ouvre un fichier binaire .raw en lecture seule sans tout charger en RAM.

    path           : chemin vers db_train.raw ou db_test.raw
    expected_count : nombre d'images attendu (optionnel, pour contrôler le fichier)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    file_size = os.path.getsize(path)
    if file_size % BYTES_PER_IMAGE != 0:
        raise ValueError(
            f"Taille du fichier {path} incohérente ({file_size} octets)."
        )

    num_images = file_size // BYTES_PER_IMAGE
    if expected_count is not None and num_images != expected_count:
        raise ValueError(
            f"Nombre d'images inattendu dans {path} : {num_images} (attendu : {expected_count})."
        )

    # Chaque image occupe 56 * 56 * 3 octets (format couleur RGB entrelacé)
    return np.memmap(
        path,
        dtype=np.uint8,
        mode="r",
        shape=(num_images, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
    )


def load_labels(path=TRAIN_LABELS_PATH):
    """
    Charge le fichier texte des labels (une ligne par image, valeur 0 ou 1).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier de labels introuvable : {path}")

    labels = np.loadtxt(path, dtype=np.int64)
    valeurs = set(np.unique(labels).tolist())
    if not valeurs.issubset({0, 1}):
        raise ValueError(f"Valeurs inattendues dans les labels : {valeurs}")

    return labels


def find_duplicate_groups(images, labels):
    """
    Regroupe les images strictement identiques sous un même identifiant de groupe.

    On utilise l'empreinte MD5 de chaque image. Ainsi, si une image apparaît deux fois
    dans db_train.raw, les deux copies resteront du même côté du découpage train/val.
    """
    hash_to_group = {}
    hash_to_label = {}
    group_ids = np.empty(len(images), dtype=np.int64)

    next_group = 0
    doublons_meme_label = 0
    doublons_label_diff = 0

    for i in range(len(images)):
        empreinte = hashlib.md5(images[i].tobytes()).digest()
        if empreinte in hash_to_group:
            group_ids[i] = hash_to_group[empreinte]
            if hash_to_label[empreinte] == int(labels[i]):
                doublons_meme_label += 1
            else:
                doublons_label_diff += 1
        else:
            hash_to_group[empreinte] = next_group
            hash_to_label[empreinte] = int(labels[i])
            group_ids[i] = next_group
            next_group += 1

    resume = {
        "total_images": int(len(images)),
        "unique_images": int(next_group),
        "doublons_meme_label": int(doublons_meme_label),
        "doublons_label_diff": int(doublons_label_diff),
    }
    return group_ids, resume


def compute_mean_std(images, indices, chunk_size=4096):
    """
    Calcule la moyenne et l'écart-type des 3 canaux RGB (ramenés dans [0, 1])
    uniquement sur le jeu d'entraînement.

    Le calcul se fait par paquets de 4096 images pour éviter d'exploser la RAM.
    """
    selection = np.zeros(len(images), dtype=bool)
    selection[indices] = True

    somme = np.zeros(IMG_CHANNELS, dtype=np.int64)
    somme_carres = np.zeros(IMG_CHANNELS, dtype=np.int64)
    nb_pixels = 0

    for debut in range(0, len(images), chunk_size):
        fin = min(debut + chunk_size, len(images))
        masque = selection[debut:fin]
        if not np.any(masque):
            continue

        bloc = images[debut:fin][masque]
        somme += bloc.sum(axis=(0, 1, 2), dtype=np.int64)
        # Conversion en uint16 avant la mise au carré pour éviter tout dépassement sur 8 bits (255^2 = 65025)
        bloc_u16 = bloc.astype(np.uint16)
        somme_carres += (bloc_u16 * bloc_u16).sum(axis=(0, 1, 2), dtype=np.int64)
        nb_pixels += bloc.shape[0] * IMG_HEIGHT * IMG_WIDTH

    moyenne = (somme / nb_pixels) / 255.0
    moyenne_carres = (somme_carres / nb_pixels) / (255.0 * 255.0)
    ecart_type = np.sqrt(np.maximum(moyenne_carres - moyenne * moyenne, 1e-12))

    return [round(float(m), 6) for m in moyenne], [round(float(s), 6) for s in ecart_type]


def preprocess_dataset(val_ratio=0.1, seed=42):
    """
    Fonction principale de prétraitement du dataset.

    Étapes :
        1. Vérification des fichiers bruts (.raw et label_train.txt).
        2. Détection des doublons exacts pour éviter toute fuite entre train et val.
        3. Création d'un split train / val stratifié (mêmes proportions de 0 et de 1).
        4. Calcul de la moyenne et de l'écart-type RGB sur le train uniquement.
        5. Sauvegarde dans dataset/data/.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    print("--- 1. Vérification des fichiers bruts ---")
    train_images = open_raw_memmap(TRAIN_RAW_PATH, expected_count=NB_TRAIN)
    test_images = open_raw_memmap(TEST_RAW_PATH, expected_count=NB_TEST)
    labels = load_labels(TRAIN_LABELS_PATH)

    if len(train_images) != len(labels):
        raise ValueError(
            f"Incohérence : {len(train_images)} images pour {len(labels)} labels."
        )

    nb_c0 = int((labels == 0).sum())
    nb_c1 = int((labels == 1).sum())
    print(f"Train : {len(train_images)} images | Classe 0 : {nb_c0} ({100*nb_c0/len(labels):.2f} %) | Classe 1 : {nb_c1} ({100*nb_c1/len(labels):.2f} %)")
    print(f"Test  : {len(test_images)} images")

    print("--- 2. Recherche des doublons exacts ---")
    group_ids, resume_doublons = find_duplicate_groups(train_images, labels)
    print(f"Images uniques : {resume_doublons['unique_images']} / {resume_doublons['total_images']} (doublons : {resume_doublons['doublons_meme_label']})")

    print(f"--- 3. Découpage train / validation ({100*(1-val_ratio):.0f}% / {100*val_ratio:.0f}%) ---")
    # On découpe au niveau des groupes uniques pour garder les doublons ensemble
    nb_groupes = resume_doublons["unique_images"]
    group_labels = np.empty(nb_groupes, dtype=np.int64)
    group_labels[group_ids] = labels

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    _, val_groups = next(splitter.split(np.zeros(nb_groupes), group_labels))

    est_val_groupe = np.zeros(nb_groupes, dtype=bool)
    est_val_groupe[val_groups] = True

    est_val = est_val_groupe[group_ids]
    val_idx = np.where(est_val)[0].astype(np.int64)
    train_idx = np.where(~est_val)[0].astype(np.int64)

    # Contrôle : aucun groupe ne doit être présent dans les deux ensembles
    assert len(set(group_ids[train_idx]).intersection(set(group_ids[val_idx]))) == 0

    tr_c0 = int((labels[train_idx] == 0).sum())
    tr_c1 = int((labels[train_idx] == 1).sum())
    va_c0 = int((labels[val_idx] == 0).sum())
    va_c1 = int((labels[val_idx] == 1).sum())
    print(f"Train split : {len(train_idx)} images (classe 0 : {tr_c0}, classe 1 : {tr_c1})")
    print(f"Val split   : {len(val_idx)} images (classe 0 : {va_c0}, classe 1 : {va_c1})")

    print("--- 4. Calcul de la moyenne et de l'écart-type RGB (sur le train) ---")
    mean_rgb, std_rgb = compute_mean_std(train_images, train_idx)
    print(f"Moyenne RGB    : {mean_rgb}")
    print(f"Écart-type RGB : {std_rgb}")

    # pos_weight pondère la classe 1 (majoritaire, 86,3 %) par N_0 / N_1 ≈ 0.1586 < 1
    # afin que la classe 0 et la classe 1 pèsent exactement 50 / 50 dans WeightedBCELoss.
    pos_weight = float(tr_c0 / max(tr_c1, 1))

    stats = {
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "train_class_counts": {"0": tr_c0, "1": tr_c1},
        "val_class_counts": {"0": va_c0, "1": va_c1},
        "pos_weight": round(pos_weight, 6),
        "mean_rgb": mean_rgb,
        "std_rgb": std_rgb,
        "doublons": resume_doublons,
    }

    print(f"--- 5. Sauvegarde dans {DATA_DIR}/ ---")
    np.save(TRAIN_IDX_PATH, train_idx)
    np.save(VAL_IDX_PATH, val_idx)
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\nPrétraitement terminé.")
    return stats


def load_splits():
    """
    Charge les indices train/val et les statistiques générées par preprocess_dataset().
    """
    if not (os.path.exists(TRAIN_IDX_PATH) and os.path.exists(VAL_IDX_PATH) and os.path.exists(STATS_PATH)):
        raise FileNotFoundError(
            "Splits introuvables dans dataset/data/. Lancez d'abord : python main.py --mode preprocess"
        )

    train_idx = np.load(TRAIN_IDX_PATH)
    val_idx = np.load(VAL_IDX_PATH)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)

    return train_idx, val_idx, stats

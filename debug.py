"""
debug.py — Inspection visuelle et contrôle rapide des fichiers binaires bruts (.raw).

Génère 4 planches d'images dans results/visualization/ pour vérifier l'ordre des canaux
couleur (RGB vs BGR), comparer visuellement les classes 0 et 1, localiser les zones
discriminantes du visage et contrôler le cadrage de db_test.raw.
"""

import os
import matplotlib
matplotlib.use("Agg")  # Compatible avec un serveur sans écran (ex. Vast.ai)
import matplotlib.pyplot as plt
import numpy as np

from dataset.preprocessing import (
    IMG_HEIGHT,
    IMG_WIDTH,
    IMG_CHANNELS,
    NB_TRAIN,
    NB_TEST,
    TRAIN_RAW_PATH,
    TEST_RAW_PATH,
    TRAIN_LABELS_PATH,
    open_raw_memmap,
    load_labels,
)

# --- Configuration des chemins ---
VIS_OUTPUT_DIR = "results/visualization"


def make_grid(images, rows, cols, swap_rb=False):
    """
    Assemble plusieurs images 56x56x3 en une seule planche rectangulaire.
    """
    grid = np.zeros((rows * IMG_HEIGHT, cols * IMG_WIDTH, IMG_CHANNELS), dtype=np.uint8)
    nb_images = min(len(images), rows * cols)
    for k in range(nb_images):
        r, c = divmod(k, cols)
        img = images[k]
        if swap_rb:
            img = img[:, :, ::-1]
        grid[r * IMG_HEIGHT : (r + 1) * IMG_HEIGHT, c * IMG_WIDTH : (c + 1) * IMG_WIDTH] = img
    return grid


def visualize_rgb_vs_bgr(train_images, save_dir):
    """
    Compare le rendu en RGB (ordre brut) et en BGR (canaux rouge et bleu inversés)
    afin de vérifier le format couleur du fichier binaire.
    """
    echantillon = np.array(train_images[:16], copy=True)
    grille_rgb = make_grid(echantillon, rows=2, cols=8, swap_rb=False)
    grille_bgr = make_grid(echantillon, rows=2, cols=8, swap_rb=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5))
    axes[0].imshow(grille_rgb)
    axes[0].set_title("Lecture en RGB — couleurs naturelles (format retenu)")
    axes[0].axis("off")

    axes[1].imshow(grille_bgr)
    axes[1].set_title("Lecture en BGR — canaux rouge et bleu inversés (teinte bleutée incorrecte)")
    axes[1].axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, "sanity_rgb_vs_bgr.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Image sauvegardée : {save_path}")


def visualize_classes(train_images, labels, save_dir, seed=42):
    """
    Affiche 40 exemples de la classe 0 et 40 exemples de la classe 1
    pour identifier visuellement le critère de classification.
    """
    rng = np.random.default_rng(seed)
    idx0 = rng.choice(np.where(labels == 0)[0], size=40, replace=False)
    idx1 = rng.choice(np.where(labels == 1)[0], size=40, replace=False)

    grille0 = make_grid(np.array(train_images[idx0], copy=True), rows=5, cols=8)
    grille1 = make_grid(np.array(train_images[idx1], copy=True), rows=5, cols=8)

    fig, axes = plt.subplots(2, 1, figsize=(10, 12.5))
    axes[0].imshow(grille0)
    axes[0].set_title(f"Classe 0 ({(labels == 0).sum()} images, {100*(labels == 0).mean():.2f} %) — lunettes / chapeaux / barbe")
    axes[0].axis("off")

    axes[1].imshow(grille1)
    axes[1].set_title(f"Classe 1 ({(labels == 1).sum()} images, {100*(labels == 1).mean():.2f} %) — visages dégagés")
    axes[1].axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, "sanity_class0_vs_class1.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Image sauvegardée : {save_path}")


def visualize_spatial_diff(train_images, labels, save_dir, chunk_size=4096):
    """
    Calcule le visage moyen de chaque classe et la carte de différence |Classe 1 - Classe 0|.
    Cette carte met en évidence les zones du visage les plus informatives.
    """
    somme0 = np.zeros((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), dtype=np.float64)
    somme1 = np.zeros((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), dtype=np.float64)
    n0, n1 = 0, 0

    for debut in range(0, len(train_images), chunk_size):
        bloc = train_images[debut : debut + chunk_size].astype(np.float64)
        yb = labels[debut : debut + chunk_size]
        m0 = yb == 0
        m1 = yb == 1
        somme0 += bloc[m0].sum(axis=0)
        somme1 += bloc[m1].sum(axis=0)
        n0 += int(m0.sum())
        n1 += int(m1.sum())

    moyenne0 = somme0 / max(n0, 1)
    moyenne1 = somme1 / max(n1, 1)
    diff = np.abs(moyenne1 - moyenne0).mean(axis=2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(np.clip(moyenne0, 0, 255).astype(np.uint8))
    axes[0].set_title("Visage moyen — Classe 0 (accessoire / barbe)")
    axes[0].axis("off")

    axes[1].imshow(np.clip(moyenne1, 0, 255).astype(np.uint8))
    axes[1].set_title("Visage moyen — Classe 1 (visage dégagé)")
    axes[1].axis("off")

    im = axes[2].imshow(diff, cmap="inferno")
    axes[2].set_title("Zones discriminantes |Classe 1 - Classe 0|")
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="Écart moyen d'intensité (0–255)")

    plt.tight_layout()
    save_path = os.path.join(save_dir, "sanity_spatial_diff.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Image sauvegardée : {save_path}")


def visualize_test_samples(test_images, save_dir):
    """
    Affiche 40 exemples du jeu de test pour vérifier que les images suivent le même cadrage.
    """
    grille = make_grid(np.array(test_images[:40], copy=True), rows=5, cols=8)
    plt.figure(figsize=(10, 6.5))
    plt.imshow(grille)
    plt.title(f"Aperçu du jeu de test db_test.raw ({len(test_images)} images, sans labels)")
    plt.axis("off")
    plt.tight_layout()
    save_path = os.path.join(save_dir, "sanity_test_samples.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Image sauvegardée : {save_path}")


def main():
    os.makedirs(VIS_OUTPUT_DIR, exist_ok=True)

    print("--- Chargement des données brutes ---")
    train_images = open_raw_memmap(TRAIN_RAW_PATH, expected_count=NB_TRAIN)
    test_images = open_raw_memmap(TEST_RAW_PATH, expected_count=NB_TEST)
    labels = load_labels(TRAIN_LABELS_PATH)

    nb_c0 = int((labels == 0).sum())
    nb_c1 = int((labels == 1).sum())
    print(f"Train shape : {train_images.shape}")
    print(f"Test shape  : {test_images.shape}")
    print(f"Classe 0 : {nb_c0} ({100*nb_c0/len(labels):.2f} %) | Classe 1 : {nb_c1} ({100*nb_c1/len(labels):.2f} %)")

    visualize_rgb_vs_bgr(train_images, VIS_OUTPUT_DIR)
    visualize_classes(train_images, labels, VIS_OUTPUT_DIR)
    visualize_spatial_diff(train_images, labels, VIS_OUTPUT_DIR)
    visualize_test_samples(test_images, VIS_OUTPUT_DIR)


if __name__ == "__main__":
    main()

"""
src/utils/visualization.py — Génération des graphiques de suivi et de diagnostic.

Produit les courbes de perte (échelle fixe [0, 0.15]) et de note perf.sh, la courbe
de sensibilité au seuil, la matrice de confusion, les courbes ROC / Précision-Rappel,
la planche des pires erreurs et la projection 2D (PCA) des embeddings 128D.
"""

import os
import matplotlib
matplotlib.use("Agg")  # Rendu sans fenêtre graphique (compatible serveur GPU / Vast.ai)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve


# --- Fonctions de visualisation des courbes d'entraînement, erreurs et embeddings ---

def plot_loss_curve(train_losses, val_losses, save_path="loss_curve.png", ylim=(0.0, 0.15)):
    """
    Trace l'évolution de la fonction de perte (entraînement vs validation) au fil des époques.
    L'axe vertical est fixé par défaut à [0, 0.15] pour comparer directement les modèles.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, marker="o", linewidth=2, label="Perte d'entraînement (Train)")
    plt.plot(epochs, val_losses, marker="s", linewidth=2, label="Perte de validation (Validation)")
    plt.xlabel("Époques")
    plt.ylabel("Perte pondérée (Loss)")
    plt.title("Évolution de la fonction de perte (Train vs Validation)")
    if ylim is not None:
        plt.ylim(ylim)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_metrics_curve(
    metrics,
    metric_name="Note officielle perf.sh (/ 100)",
    save_path="note_curve.png",
    title="Évolution de la note perf.sh sur la validation",
):
    """
    Trace l'évolution d'une ou plusieurs métriques de validation au fil des époques
    (par défaut la note officielle perf.sh avec seuil calibré et seuil fixe 0.50).
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.figure(figsize=(10, 5))
    for label, values in metrics.items():
        epochs = range(1, len(values) + 1)
        plt.plot(epochs, values, marker="o", linewidth=2, label=label)
    plt.xlabel("Époques")
    plt.ylabel(metric_name)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_threshold_curve(thresholds, notes, best_threshold, best_note, save_path="threshold_curve.png"):
    """
    Affiche la note officielle perf.sh en fonction du seuil de décision choisi.
    Permet de vérifier que le seuil retenu se trouve sur un plateau stable.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.figure(figsize=(8.5, 4.5))
    plt.plot(thresholds, notes, linewidth=2, label="Note perf.sh sur la validation")
    plt.axvline(
        best_threshold,
        color="crimson",
        linestyle="--",
        label=f"Seuil optimal retenu = {best_threshold:.3f} (note = {best_note:.2f} / 100)",
    )
    plt.axvline(0.5, color="gray", linestyle=":", label="Seuil standard = 0.500")
    plt.xlabel("Seuil de décision sur la probabilité prédite (classe 1)")
    plt.ylabel("Note officielle perf.sh (/ 100)")
    plt.title("Choix du seuil de décision optimal (Validation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm, save_path="confusion_matrix.png"):
    """
    Affiche la matrice de confusion avec le nombre d'images et le pourcentage par classe réelle.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cm = np.asarray(cm, dtype=np.int64)
    # Normalisation ligne par ligne pour lire directement le taux de réussite de chaque classe
    cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proportion par classe réelle (%)")

    noms = ["Classe 0\n(accessoire / barbe)", "Classe 1\n(visage dégagé)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(noms)
    ax.set_yticklabels(noms)
    ax.set_xlabel("Classe prédite par le modèle")
    ax.set_ylabel("Classe réelle (label)")
    ax.set_title("Matrice de confusion sur la validation")

    for i in range(2):
        for j in range(2):
            couleur = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f} %)",
                ha="center", va="center", color=couleur, fontsize=11, fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_pr_curves(y_true, probs, roc_auc, pr_auc_c0, eer, save_path="roc_pr_curves.png"):
    """
    Trace côte à côte :
    - La courbe ROC (séparation globale des deux classes + point d'équilibre EER).
    - La courbe Précision-Rappel centrée sur la classe 0 minoritaire (13,7 % des images).
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)

    fpr, tpr, _ = roc_curve(y_true, probs)
    prec0, rec0, _ = precision_recall_curve(1 - y_true, 1.0 - probs)
    taux_c0 = float((y_true == 0).mean())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Sous-graphique 1 : Courbe ROC
    axes[0].plot(fpr, tpr, linewidth=2, label=f"Modèle (ROC-AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6, label="Hasard (AUC = 0.50)")
    axes[0].scatter([eer], [1.0 - eer], color="crimson", zorder=5, label=f"Équilibre EER = {eer*100:.2f} %")
    axes[0].set_title("Courbe ROC (séparation globale)")
    axes[0].set_xlabel("Taux d'erreur sur la classe 0 (fausses acceptations)")
    axes[0].set_ylabel("Taux de succès sur la classe 1 (vraies acceptations)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    # Sous-graphique 2 : Courbe Précision-Rappel sur la classe 0 minoritaire
    axes[1].plot(rec0, prec0, linewidth=2, color="darkorange", label=f"Modèle (PR-AUC = {pr_auc_c0:.4f})")
    axes[1].axhline(taux_c0, linestyle="--", color="gray", alpha=0.6, label=f"Hasard ({taux_c0*100:.1f} % de classe 0)")
    axes[1].set_title("Précision-Rappel (focus Classe 0 minoritaire)")
    axes[1].set_xlabel("Rappel classe 0 (part des classes 0 détectées)")
    axes[1].set_ylabel("Précision classe 0 (fiabilité des prédictions 0)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_error_grid(raw_images, val_indices, y_true, probs, threshold, save_path="error_grid.png", max_per_type=16):
    """
    Sauvegarde une planche visuelle des erreurs les plus confiantes sur la validation :
    - Lignes du haut (rouge) : vraies classes 0 prédites à tort en classe 1.
    - Lignes du bas (bleu)   : vraies classes 1 prédites à tort en classe 0.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = (probs >= threshold).astype(np.int64)

    # Tri des erreurs de la plus confiante à la moins confiante
    err0 = np.where((y_true == 0) & (y_pred == 1))[0]
    err0 = err0[np.argsort(-probs[err0])][:max_per_type]

    err1 = np.where((y_true == 1) & (y_pred == 0))[0]
    err1 = err1[np.argsort(probs[err1])][:max_per_type]

    cols = 8
    rows_half = max(1, int(np.ceil(max_per_type / cols)))
    fig, axes = plt.subplots(rows_half * 2, cols, figsize=(cols * 1.45, rows_half * 3.3))
    axes = np.atleast_2d(axes)

    for ax in axes.ravel():
        ax.axis("off")

    for k, pos in enumerate(err0):
        r, c = divmod(k, cols)
        img = np.array(raw_images[int(val_indices[pos])], copy=True)
        axes[r, c].imshow(img)
        axes[r, c].set_title(f"Réel 0 | p(1)={probs[pos]:.2f}", fontsize=8, color="crimson")

    for k, pos in enumerate(err1):
        r, c = divmod(k, cols)
        img = np.array(raw_images[int(val_indices[pos])], copy=True)
        axes[rows_half + r, c].imshow(img)
        axes[rows_half + r, c].set_title(f"Réel 1 | p(1)={probs[pos]:.2f}", fontsize=8, color="navy")

    fig.suptitle(
        f"Erreurs les plus marquées sur la validation (seuil = {threshold:.3f})\n"
        f"Haut (rouge) : vraies classes 0 prédites 1  |  Bas (bleu) : vraies classes 1 prédites 0",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_embedding_pca(embeddings, labels, save_path="embedding_pca.png", max_points=4000, seed=42):
    """
    Projette en 2D (par ACP / PCA) les vecteurs d'embedding de dimension 128
    extraits par le modèle improved afin de visualiser la séparation des deux classes.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    rng = np.random.default_rng(seed)

    # Sous-échantillonnage aléatoire pour garder un nuage de points lisible
    if len(embeddings) > max_points:
        sel = rng.choice(len(embeddings), size=max_points, replace=False)
        emb, y = embeddings[sel], labels[sel]
    else:
        emb, y = embeddings, labels

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(emb)
    var = pca.explained_variance_ratio_ * 100.0

    plt.figure(figsize=(8, 6))
    plt.scatter(
        coords[y == 1, 0], coords[y == 1, 1],
        s=8, alpha=0.25, color="steelblue",
        label="Classe 1 — visages dégagés (majoritaire)",
    )
    plt.scatter(
        coords[y == 0, 0], coords[y == 0, 1],
        s=12, alpha=0.55, color="crimson",
        label="Classe 0 — lunettes / chapeaux / barbe (minoritaire)",
    )
    plt.xlabel(f"Composante principale 1 ({var[0]:.1f} % de variance expliquée)")
    plt.ylabel(f"Composante principale 2 ({var[1]:.1f} % de variance expliquée)")
    plt.title("Projection 2D (PCA) des embeddings 128D sur la validation")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

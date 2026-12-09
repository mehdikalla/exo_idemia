import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve


# Fonctions de visualisation des courbes, des erreurs et des embeddings

def plot_loss_curve(train_losses, val_losses, save_path="loss_curve.png"):
    """
    Trace la courbe de perte (train et validation) au fil des époques.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, val_losses, marker="s", label="Validation Loss")
    plt.xlabel("Époques")
    plt.ylabel("Loss")
    plt.title("Évolution de la fonction de perte")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_metrics_curve(metrics, metric_name="Note perf.sh", save_path="note_curve.png"):
    """
    Trace l'évolution d'une métrique de suivi (par défaut la note officielle perf.sh).
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.figure(figsize=(10, 5))
    for label, values in metrics.items():
        epochs = range(1, len(values) + 1)
        plt.plot(epochs, values, marker="o", label=label)
    plt.xlabel("Époques")
    plt.ylabel(metric_name)
    plt.title(f"Évolution de : {metric_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_threshold_curve(thresholds, notes, best_threshold, best_note, save_path="threshold_curve.png"):
    """
    Affiche la note perf.sh en fonction du seuil de décision choisi.
    Permet de vérifier que le seuil optimal est situé sur un plateau stable.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    plt.plot(thresholds, notes, linewidth=2, label="Note perf.sh (validation)")
    plt.axvline(
        best_threshold,
        color="crimson",
        linestyle="--",
        label=f"Seuil optimal = {best_threshold:.3f} (note = {best_note:.2f})",
    )
    plt.axvline(0.5, color="gray", linestyle=":", label="Seuil par défaut = 0.500")
    plt.xlabel("Seuil de probabilité (classe 1)")
    plt.ylabel("Note / 100")
    plt.title("Sensibilité de la note au seuil de décision")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, save_path="confusion_matrix.png"):
    """
    Affiche la matrice de confusion avec effectifs bruts et pourcentages par classe réelle.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cm = np.asarray(cm, dtype=np.int64)
    cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% par classe réelle")

    noms = ["Classe 0\n(minoritaire)", "Classe 1\n(majoritaire)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(noms)
    ax.set_yticklabels(noms)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion (Validation)")

    for i in range(2):
        for j in range(2):
            couleur = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f} %)",
                ha="center", va="center", color=couleur, fontsize=11, fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_pr_curves(y_true, probs, roc_auc, pr_auc_c0, eer, save_path="roc_pr_curves.png"):
    """
    Trace la courbe ROC (avec le point EER) et la courbe Precision-Recall de la classe 0.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, probs)
    prec0, rec0, _ = precision_recall_curve(1 - y_true, 1.0 - probs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
    axes[0].scatter([eer], [1.0 - eer], color="crimson", zorder=5, label=f"EER = {eer*100:.2f} %")
    axes[0].set_title("Courbe ROC")
    axes[0].set_xlabel("Taux d'erreur classe 0")
    axes[0].set_ylabel("Taux de succès classe 1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].plot(rec0, prec0, linewidth=2, color="darkorange", label=f"PR-AUC classe 0 = {pr_auc_c0:.4f}")
    axes[1].set_title("Precision-Recall (Classe 0 minoritaire)")
    axes[1].set_xlabel("Rappel classe 0")
    axes[1].set_ylabel("Précision classe 0")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_error_grid(raw_images, val_indices, y_true, probs, threshold, save_path="error_grid.png", max_per_type=16):
    """
    Sauvegarde une planche des pires erreurs du modèle sur le jeu de validation :
    - Lignes du haut : vraies classes 0 prédites 1 avec une forte probabilité.
    - Lignes du bas  : vraies classes 1 prédites 0 avec une faible probabilité.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = (probs >= threshold).astype(np.int64)

    err0 = np.where((y_true == 0) & (y_pred == 1))[0]
    err0 = err0[np.argsort(-probs[err0])][:max_per_type]

    err1 = np.where((y_true == 1) & (y_pred == 0))[0]
    err1 = err1[np.argsort(probs[err1])][:max_per_type]

    cols = 8
    rows_half = max(1, int(np.ceil(max_per_type / cols)))
    fig, axes = plt.subplots(rows_half * 2, cols, figsize=(cols * 1.4, rows_half * 3.2))
    axes = np.atleast_2d(axes)

    for ax in axes.ravel():
        ax.axis("off")

    for k, pos in enumerate(err0):
        r, c = divmod(k, cols)
        img = np.array(raw_images[int(val_indices[pos])], copy=True)
        axes[r, c].imshow(img)
        axes[r, c].set_title(f"vrai 0 | p={probs[pos]:.2f}", fontsize=8, color="crimson")

    for k, pos in enumerate(err1):
        r, c = divmod(k, cols)
        img = np.array(raw_images[int(val_indices[pos])], copy=True)
        axes[rows_half + r, c].imshow(img)
        axes[rows_half + r, c].set_title(f"vrai 1 | p={probs[pos]:.2f}", fontsize=8, color="navy")

    fig.suptitle(
        f"Pires erreurs sur Validation (seuil = {threshold:.3f})\n"
        f"Haut : vrais 0 prédits 1 | Bas : vrais 1 prédits 0",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_embedding_pca(embeddings, labels, save_path="embedding_pca.png", max_points=4000, seed=42):
    """
    Projette les embeddings de visages en 2D par PCA pour visualiser la séparation des classes.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    rng = np.random.default_rng(seed)

    if len(embeddings) > max_points:
        sel = rng.choice(len(embeddings), size=max_points, replace=False)
        emb, y = embeddings[sel], labels[sel]
    else:
        emb, y = embeddings, labels

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(emb)
    var = pca.explained_variance_ratio_ * 100.0

    plt.figure(figsize=(7.5, 6))
    plt.scatter(coords[y == 1, 0], coords[y == 1, 1], s=8, alpha=0.25, label="Classe 1 (visages dégagés)", color="steelblue")
    plt.scatter(coords[y == 0, 0], coords[y == 0, 1], s=12, alpha=0.55, label="Classe 0 (lunettes / chapeaux / barbe)", color="crimson")
    plt.xlabel(f"Axe principal 1 ({var[0]:.1f} % de variance)")
    plt.ylabel(f"Axe principal 2 ({var[1]:.1f} % de variance)")
    plt.title("Projection PCA 2D des embeddings (Validation)")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

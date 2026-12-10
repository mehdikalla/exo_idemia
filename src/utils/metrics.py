"""
src/utils/metrics.py — Métriques d'évaluation, calibration du seuil et journalisation.

Implémente le calcul exact de la HTER et de la note officielle perf.sh, la recherche
du seuil optimal sur validation, les métriques complémentaires (ROC-AUC, PR-AUC, EER,
F1), l'écriture des logs et la vérification directe via le script bash perf.sh.
"""

import os
import subprocess
import tempfile
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_hter(y_true, y_pred):
    """
    Calcule la métrique officielle définie dans le script perf.sh :

        HTER = 0.5 * (err_0 / N_0 + err_1 / N_1)
        note = 100 - 200 * HTER

    y_true : tableau des labels réels (0 ou 1)
    y_pred : tableau des labels prédits (0 ou 1)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    mask0 = y_true == 0
    mask1 = y_true == 1
    n_0 = int(mask0.sum())
    n_1 = int(mask1.sum())

    err_0 = int((y_pred[mask0] != 0).sum()) if n_0 > 0 else 0
    err_1 = int((y_pred[mask1] != 1).sum()) if n_1 > 0 else 0

    err_rate_0 = err_0 / n_0 if n_0 > 0 else 0.0
    err_rate_1 = err_1 / n_1 if n_1 > 0 else 0.0

    hter = 0.5 * (err_rate_0 + err_rate_1)
    note = 100.0 - 200.0 * hter

    return {
        "err_0": err_0,
        "n_0": n_0,
        "err_rate_0": float(err_rate_0),
        "err_1": err_1,
        "n_1": n_1,
        "err_rate_1": float(err_rate_1),
        "hter": float(hter),
        "note": float(note),
        "balanced_accuracy": float(1.0 - hter),
    }


def find_best_threshold(y_true, probs, num_steps=399):
    """
    Recherche le seuil de décision (entre 0.01 et 0.99) qui maximise la note perf.sh.

    Un modèle renvoie une probabilité p d'appartenir à la classe 1 : on prédit 1 si p >= seuil,
    et 0 sinon. Comme la classe 0 est minoritaire (13,7 %), le meilleur seuil n'est pas
    forcément 0.5 ; on le calibre donc sur le jeu de validation.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)

    thresholds = np.linspace(0.01, 0.99, num_steps)
    mask0 = y_true == 0
    mask1 = y_true == 1
    n_0 = max(int(mask0.sum()), 1)
    n_1 = max(int(mask1.sum()), 1)

    probs0 = probs[mask0]
    probs1 = probs[mask1]

    # Taux d'erreur de chaque classe pour tous les seuils candidats
    err_rate_0 = (probs0[:, None] >= thresholds[None, :]).sum(axis=0) / n_0
    err_rate_1 = (probs1[:, None] < thresholds[None, :]).sum(axis=0) / n_1

    hters = 0.5 * (err_rate_0 + err_rate_1)
    notes = 100.0 - 200.0 * hters

    best_idx = int(np.argmin(hters))
    return {
        "best_threshold": float(thresholds[best_idx]),
        "best_hter": float(hters[best_idx]),
        "best_note": float(notes[best_idx]),
        "thresholds": thresholds,
        "hters": hters,
        "notes": notes,
    }


def compute_eer(y_true, probs):
    """
    Calcule l'Equal Error Rate (EER) : taux d'erreur au point où le taux d'erreur
    sur la classe 0 est égal au taux d'erreur sur la classe 1.
    """
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = 0.5 * (float(fpr[idx]) + float(fnr[idx]))
    return eer, float(thresholds[idx])


def compute_metrics(y_true, probs, threshold=None):
    """
    Calcule la métrique officielle (HTER, note perf.sh) ainsi que les métriques
    complémentaires (ROC-AUC, PR-AUC classe 0, EER, F1 classe 0, matrice de confusion).

    Si threshold est None, on choisit automatiquement le seuil optimal sur ces données.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)

    thr_info = find_best_threshold(y_true, probs)
    seuil = float(thr_info["best_threshold"]) if threshold is None else float(threshold)

    y_pred = (probs >= seuil).astype(np.int64)
    officiel = compute_hter(y_true, y_pred)
    a_05 = compute_hter(y_true, (probs >= 0.5).astype(np.int64))

    roc_auc = float(roc_auc_score(y_true, probs))
    # PR-AUC évaluée sur la classe 0 (minoritaire) : mesure plus sensible au déséquilibre
    pr_auc_c0 = float(average_precision_score(1 - y_true, 1.0 - probs))
    eer, eer_thr = compute_eer(y_true, probs)
    f1_c0 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        **officiel,
        "threshold": seuil,
        "note_at_05": float(a_05["note"]),
        "hter_at_05": float(a_05["hter"]),
        "roc_auc": roc_auc,
        "pr_auc_class0": pr_auc_c0,
        "eer": float(eer),
        "eer_threshold": float(eer_thr),
        "f1_class0": f1_c0,
        "pred_class0_ratio": float((y_pred == 0).mean()),
        "true_class0_ratio": float((y_true == 0).mean()),
        "confusion_matrix": cm.tolist(),
    }


def print_metrics(metrics, title="Résultats Validation"):
    """
    Affiche un résumé clair des métriques dans la console.
    """
    print(f"\n=== {title} ===")
    print(f"  Note perf.sh (seuil {metrics['threshold']:.3f}) : {metrics['note']:.2f} / 100  (HTER = {metrics['hter']*100:.2f} %)")
    print(f"  Note à seuil fixe 0.500     : {metrics['note_at_05']:.2f} / 100  (HTER = {metrics['hter_at_05']*100:.2f} %)")
    print(f"  Erreur classe 0 (minor.)    : {metrics['err_0']} / {metrics['n_0']} ({metrics['err_rate_0']*100:.2f} %)")
    print(f"  Erreur classe 1 (major.)    : {metrics['err_1']} / {metrics['n_1']} ({metrics['err_rate_1']*100:.2f} %)")
    print(f"  ROC-AUC                     : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC (classe 0)           : {metrics['pr_auc_class0']:.4f}")
    print(f"  EER                         : {metrics['eer']*100:.2f} %")
    print(f"  F1-score (classe 0)         : {metrics['f1_class0']:.4f}")
    print(f"  Proportion prédite classe 0 : {metrics['pred_class0_ratio']*100:.2f} % (réelle : {metrics['true_class0_ratio']*100:.2f} %)")


def save_logs(logs, file_path):
    """
    Sauvegarde l'historique d'entraînement dans un fichier texte lisible en tableau.

    logs      : dictionnaire contenant train_loss, val_loss, val_note, val_hter, val_auc
    file_path : chemin du fichier de sortie (.txt)
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    train_losses = logs.get("train_loss", [])
    val_losses = logs.get("val_loss", [])
    val_notes = logs.get("val_note", [])
    val_hters = logs.get("val_hter", [])
    val_aucs = logs.get("val_auc", [])

    max_len = max(len(train_losses), len(val_losses), len(val_notes), 0)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("=== TRAINING LOGS ===\n\n")
        f.write(
            f"{'Epoch':>5} | {'Train Loss':>11} | {'Val Loss':>11} | "
            f"{'Val Note':>9} | {'Val HTER':>9} | {'ROC-AUC':>8}\n"
        )
        f.write("-" * 68 + "\n")

        for i in range(max_len):
            tr_l = train_losses[i] if i < len(train_losses) else float("nan")
            va_l = val_losses[i] if i < len(val_losses) else float("nan")
            va_n = val_notes[i] if i < len(val_notes) else float("nan")
            va_h = val_hters[i] if i < len(val_hters) else float("nan")
            va_a = val_aucs[i] if i < len(val_aucs) else float("nan")
            f.write(
                f"{i + 1:>5} | {tr_l:11.4f} | {va_l:11.4f} | "
                f"{va_n:9.2f} | {va_h:9.4f} | {va_a:8.4f}\n"
            )
        f.write("\n")


def verify_perf_sh(y_true, y_pred, perf_sh_path="perf.sh"):
    """
    Vérifie notre score en exécutant directement le script officiel perf.sh d'Idemia
    dans un dossier temporaire (perf.sh lit label_test.txt et prediction.txt).
    """
    perf_abs = os.path.abspath(perf_sh_path)
    if not os.path.exists(perf_abs):
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        np.savetxt(os.path.join(tmpdir, "label_test.txt"), np.asarray(y_true, dtype=np.int64), fmt="%d")
        np.savetxt(os.path.join(tmpdir, "prediction.txt"), np.asarray(y_pred, dtype=np.int64), fmt="%d")
        res = subprocess.run(["bash", perf_abs], cwd=tmpdir, capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout.strip()
        return None

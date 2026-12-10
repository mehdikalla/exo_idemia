"""
main.py — Point d'entrée principal du projet de classification de visages (Idemia).

Centralise les 4 étapes de la pipeline en ligne de commande :
- preprocess : vérification des fichiers bruts, doublons et découpage train/val (90/10).
- train      : entraînement du modèle choisi (baseline ou improved), logs et courbes.
- eval       : évaluation sur la validation, calibration du seuil HTER et graphiques.
- predict    : génération et vérification du fichier final results/predictions/predictions.txt.
"""

import os
import random
import argparse
import numpy as np

from dataset.preprocessing import preprocess_dataset


# Fixer les graines aléatoires pour la reproductibilité
def set_seed(seed=42):
    """Fixe les graines aléatoires pour obtenir des résultats reproductibles."""
    import torch as tc

    random.seed(seed)
    np.random.seed(seed)
    tc.manual_seed(seed)
    if tc.cuda.is_available():
        tc.cuda.manual_seed(seed)
        tc.cuda.manual_seed_all(seed)
        tc.backends.cudnn.benchmark = True
    print(f"--- Seed fixée à {seed} ---")


# Fonction principale
def main():

    # --- Analyse des arguments ---
    parser = argparse.ArgumentParser(description="Pipeline de classification de visages (Idemia)")

    parser.add_argument(
        "--mode",
        type=str,
        choices=["preprocess", "train", "eval", "predict"],
        required=True,
        help="Étape du pipeline à exécuter",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "improved"],
        default="baseline",
        help="Choix du modèle (baseline : CNN_model, improved : ResNN_model avec transfer learning)",
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Désactive le téléchargement des poids ImageNet (mode improved)",
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=["weighted_bce", "bce", "focal"],
        default="weighted_bce",
        help="Fonction de perte pour gérer le déséquilibre des classes",
    )
    parser.add_argument("--weighted_sampler", action="store_true", help="Active le ré-échantillonnage équilibré")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label_smoothing", type=float, default=0.02)
    parser.add_argument("--freeze_epochs", type=int, default=1, help="Époques initiales avec backbone gelé (improved)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping après N époques sans gain (0 = désactivé)")
    parser.add_argument("--no_mixup", action="store_true", help="Désactive le Mixup pendant l'entraînement")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Part de validation (défaut : 0.1, soit 10 pourcent)")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--preload_ram", action="store_true", help="Charge les images en RAM (plus rapide sur GPU)")
    parser.add_argument("--fast_dev_run", action="store_true", help="Mode test rapide sur un petit échantillon (CPU)")
    parser.add_argument("--no_tta", action="store_true", help="Désactive la moyenne image normale + miroir")
    parser.add_argument("--weights", type=str, default=None, help="Chemin explicite vers un fichier weights_X.pth")
    parser.add_argument("--threshold", type=float, default=None, help="Seuil manuel pour le mode predict")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default="results")

    args = parser.parse_args()

    # Mode prétraitement (ne nécessite pas de charger PyTorch)
    if args.mode == "preprocess":
        preprocess_dataset(val_ratio=args.val_ratio, seed=args.seed)
        return

    import torch as tc
    from src.network import Network
    from src.utils.metrics import compute_metrics, find_best_threshold, print_metrics, save_logs, verify_perf_sh
    from src.utils.visualization import plot_loss_curve, plot_metrics_curve

    set_seed(args.seed)
    device = "cuda" if tc.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"Device utilisé : cuda ({tc.cuda.get_device_name(0)})")
    else:
        print("Device utilisé : cpu")

    # --- Configuration des chemins de base ---
    MODEL_NAME = args.model
    BASE_PATH = os.path.join(args.save_path, MODEL_NAME)
    PLOTS_PATH = os.path.join(BASE_PATH, "plots")
    LOGS_PATH = os.path.join(BASE_PATH, "logs")
    WEIGHTS_DIR = os.path.join(BASE_PATH, "weights")
    PREDICTIONS_PATH = os.path.join(args.save_path, "predictions", "predictions.txt")

    # --- VERSIONING SIMPLE ---
    version = 1
    while os.path.exists(os.path.join(WEIGHTS_DIR, f"weights_{version}.pth")):
        version += 1
    if args.mode in ("eval", "predict") and version > 1:
        version -= 1

    print(f"--- Exécution version : {version} ---")

    # Construction des chemins des fichiers
    WEIGHTS_FILE_PATH = args.weights or os.path.join(WEIGHTS_DIR, f"weights_{version}.pth")
    PLOT_LOSS_PATH = os.path.join(PLOTS_PATH, f"loss_curve_{version}.png")
    PLOT_NOTE_PATH = os.path.join(PLOTS_PATH, f"note_curve_{version}.png")
    LOGS_FILE_PATH = os.path.join(LOGS_PATH, f"training_logs_{version}.txt")
    # ----------------------------------

    use_tta = not args.no_tta

    # Initialisation du réseau
    net = Network(
        model_name=MODEL_NAME,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout_prob=args.dropout,
        loss_name=args.loss,
        pretrained=(args.mode == "train" and not args.no_pretrained),
    )

    # --- ENTRAÎNEMENT ---
    if args.mode == "train":
        os.makedirs(PLOTS_PATH, exist_ok=True)
        os.makedirs(LOGS_PATH, exist_ok=True)
        os.makedirs(WEIGHTS_DIR, exist_ok=True)

        epochs = min(args.epochs, 2) if args.fast_dev_run else args.epochs

        net.create_loaders(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            preload_ram=args.preload_ram,
            use_weighted_sampler=args.weighted_sampler,
            fast_dev_run=args.fast_dev_run,
            seed=args.seed,
        )

        logs = net.train(
            num_epochs=epochs,
            label_smoothing=args.label_smoothing,
            use_mixup=(not args.no_mixup),
            freeze_epochs=args.freeze_epochs,
            patience=args.patience,
        )

        # Sauvegarde des courbes d'entraînement (axe vertical [0, 0.15] fixe pour la loss) et des logs
        plot_loss_curve(logs["train_loss"], logs["val_loss"], save_path=PLOT_LOSS_PATH)
        plot_metrics_curve(
            metrics={
                "Validation (seuil optimal calibré)": logs["val_note"],
                "Validation (seuil fixe 0.50)": logs["val_note_05"],
            },
            metric_name="Note officielle perf.sh (/ 100)",
            save_path=PLOT_NOTE_PATH,
            title="Évolution de la note perf.sh sur la validation",
        )
        save_logs(logs, file_path=LOGS_FILE_PATH)

        # Sauvegarde des graphiques d'analyse sur la meilleure époque
        if net.val_probs is not None and net.val_true is not None:
            thr_info = find_best_threshold(net.val_true, net.val_probs)
            metrics = compute_metrics(net.val_true, net.val_probs, threshold=thr_info["best_threshold"])
            print_metrics(metrics, title=f"Meilleur modèle ({MODEL_NAME} v{version})")
            sortie_perf = verify_perf_sh(net.val_true, (net.val_probs >= metrics["threshold"]).astype(np.int64))
            if sortie_perf:
                print(f"  [Vérification perf.sh] {sortie_perf}")
            net.save_analysis_plots(
                net.val_true,
                net.val_probs,
                net.stats["active_val_idx"],
                metrics,
                thr_info,
                PLOTS_PATH,
                version=version,
                batch_size=max(args.batch_size, 128),
                num_workers=args.num_workers,
            )

        # Sauvegarde des poids du modèle
        net.save_weights(WEIGHTS_FILE_PATH)

    # --- ÉVALUATION & CALIBRATION DU SEUIL ---
    elif args.mode == "eval":
        print(f"Chargement : {WEIGHTS_FILE_PATH}")
        net.load_weights(WEIGHTS_FILE_PATH)
        net.evaluate(
            use_tta=use_tta,
            batch_size=max(args.batch_size, 128),
            num_workers=args.num_workers,
            plots_dir=PLOTS_PATH,
            version=version,
        )
        # Mise à jour du seuil calibré avec TTA dans le fichier de poids
        net.save_weights(WEIGHTS_FILE_PATH)

    # --- PRÉDICTION SUR db_test.raw ---
    elif args.mode == "predict":
        print(f"Chargement : {WEIGHTS_FILE_PATH}")
        net.load_weights(WEIGHTS_FILE_PATH)
        net.predict_test(
            output_path=PREDICTIONS_PATH,
            threshold=args.threshold,
            use_tta=use_tta,
            batch_size=max(args.batch_size, 128),
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()

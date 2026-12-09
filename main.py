"""Point d'entrée principal du pipeline de classification de visages.

Modes prévus :
    - preprocess : vérifications d'intégrité, splits stratifiés, calcul mean/std.
    - train      : entraînement du modèle (baseline ou improved) avec versionnage auto.
    - eval       : évaluation sur validation, calibration du seuil HTER et analyse d'erreurs.
    - predict    : inférence sur db_test.raw et génération vérifiée de predictions.txt.
"""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline PyTorch de classification binaire de visages (Idemia)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["preprocess", "train", "eval", "predict"],
        help="Étape du pipeline à exécuter.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="baseline",
        choices=["baseline", "improved"],
        help="Architecture à utiliser (baseline: CNN, improved: ResNet).",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Taille de batch.")
    parser.add_argument("--epochs", type=int, default=20, help="Nombre d'époques.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage initial.")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire.")
    parser.add_argument(
        "--save_path",
        type=str,
        default="results",
        help="Dossier racine des résultats (logs, plots, weights, predictions).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(
        f"Mode '{args.mode}' (model='{args.model}') prêt à être implémenté."
    )


if __name__ == "__main__":
    main()

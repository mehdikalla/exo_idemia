# Face Classification Project (Idemia Technical Exercise)

Pipeline PyTorch de classification binaire d'images de visages (`56×56×3`, format binaire `.raw`), évalué selon la métrique **HTER** (moyenne des taux d'erreur par classe définie dans `perf.sh`).

L'architecture du dépôt suit le modèle modulaire `project_DL_KALLA` avec deux familles de modèles comparables à iso-split : un modèle **Baseline** (CNN léger) et un modèle **Improved** (ResNet adapté au `56×56` / transfer learning).

## Structure du projet

```plaintext
idemia_kalla/
├── dataset/
│   ├── raw/                # Données brutes (.raw, label_train.txt) - ignorées par Git
│   ├── data/               # Splits train/val stratifiés (.npy) et statistiques
│   ├── data_loader.py      # Dataset PyTorch (np.memmap) et DataLoaders
│   └── preprocessing.py    # Vérification d'intégrité, splits stratifiés, mean/std
├── results/
│   ├── predictions/        # Fichiers de prédictions générés (predictions.txt)
│   └── visualization/      # Planches d'inspection générées par debug.py
├── src/
│   ├── models/             # Architectures PyTorch
│   │   ├── blocks.py       # Blocs élémentaires (Conv_Block, Res_Block, FC_Block)
│   │   ├── cnn_model.py    # Modèle CNN baseline
│   │   └── resnn_model.py  # Modèle ResNet amélioré
│   ├── utils/
│   │   ├── metrics.py      # Calcul exact du HTER, note perf.sh, seuil optimal
│   │   └── visualization.py # Courbes loss/HTER, matrices de confusion, grilles
│   └── network.py          # Boucles d'entraînement, validation et inférence
├── main.py                 # Point d'entrée principal (--mode preprocess/train/eval/predict)
├── debug.py                # Sanity check visuel des images (classes 0 vs 1, RGB vs BGR)
├── perf.sh                 # Script officiel d'évaluation (HTER)
└── requirements.txt        # Dépendances Python
```

## Installation

Activer l'environnement virtuel local (`dl_env`) :

```bash
source dl_env/bin/activate
```

Sur une machine équipée d'un GPU NVIDIA, installer la version CUDA de PyTorch puis les dépendances de `requirements.txt`.

## Utilisation (`main.py`)

1. **Inspection visuelle (Sanity Check)**
   ```bash
   python debug.py
   ```
   Génère des planches d'exemples des classes `0` et `1` dans `results/visualization/` (vérification RGB/BGR et découverte du critère implicite).

2. **Prétraitement & splits stratifiés**
   ```bash
   python main.py --mode preprocess
   ```

3. **Entraînement**
   ```bash
   python main.py --mode train --model baseline --epochs 30 --batch_size 64
   python main.py --mode train --model improved --epochs 30 --batch_size 64
   ```

4. **Évaluation & calibration du seuil HTER**
   ```bash
   python main.py --mode eval --model improved
   ```

5. **Prédiction sur `db_test.raw`**
   ```bash
   python main.py --mode predict --model improved
   ```
   Génère `results/predictions/predictions.txt` (10 130 lignes, `0` ou `1`).

# Deep Learning Project : Face Classification (Idemia)
### KALLA Mehdi

Ce projet implémente un pipeline PyTorch pour classer des images de visages (`56×56`, couleur) en deux classes (`0` ou `1`). L'objectif est de maximiser la note du script officiel `perf.sh`, calculée à partir de la moyenne des erreurs sur chaque classe.

## Modèles disponibles

- **`baseline` (`CNN_model`)** : réseau convolutif simple entraîné de zéro, qui sert de score de référence.
- **`improved` (`ResNN_model`)** : combine un réseau `ConvNeXt-Tiny` pré-entraîné sur ImageNet (*transfer learning*) et un vecteur résumé de 128 valeurs (*embedding*) avant de décider de la classe.

## Structure du projet

```plaintext
idemia_kalla/
├── dataset/
│   ├── raw/                # Fichiers bruts (.raw et label_train.txt)
│   ├── data/               # Splits train/validation et statistiques sauvegardés
│   ├── data_loader.py      # Dataset PyTorch et DataLoaders
│   └── preprocessing.py    # Vérification des fichiers, doublons et split 90/10
├── results/
│   ├── baseline/           # Poids, courbes et logs du modèle baseline
│   ├── improved/           # Poids, courbes et logs du modèle improved
│   ├── predictions/        # Fichier final predictions.txt (10 130 lignes)
│   └── visualization/      # Images de vérification générées par debug.py
├── src/
│   ├── models/
│   │   ├── blocks.py       # Blocs de base (Conv_Block, Res_Block, FC_Block)
│   │   ├── cnn_model.py    # Modèle baseline (CNN_model)
│   │   └── resnn_model.py  # Modèle improved (ResNN_model)
│   ├── utils/
│   │   ├── metrics.py      # Calcul de la note perf.sh, ROC-AUC, EER et logs
│   │   └── visualization.py # Courbes, matrice de confusion, erreurs et PCA
│   └── network.py          # Classe Network (entraînement, évaluation, prédiction)
├── main.py                 # Point d'entrée principal du projet
├── debug.py                # Aperçu visuel des données brutes
├── perf.sh                 # Script officiel d'évaluation
└── requirements.txt        # Dépendances Python
```

## Installation

**1. Environnement virtuel Python (`venv`)**

Créer puis activer l'environnement virtuel `dl_env`, et installer les dépendances :
```bash
python3 -m venv dl_env
source dl_env/bin/activate      # Sous Windows : dl_env\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(Pour quitter l'environnement virtuel à la fin : `deactivate`.)*

**2. Données**
Placer les fichiers fournis dans `dataset/raw/` :
- `dataset/raw/db_train.raw` (111 430 images)
- `dataset/raw/label_train.txt` (111 430 labels)
- `dataset/raw/db_test.raw` (10 130 images)

## Utilisation (main.py)

Le script `main.py` centralise toutes les étapes : `preprocess`, `train`, `eval` et `predict`.

**1. Prétraitement (`preprocess`)**
Vérifie les fichiers bruts, regroupe les doublons exacts pour éviter toute fuite de données, puis découpe l'apprentissage en 90 % train et 10 % validation.
```bash
python main.py --mode preprocess
```
* Entrées : `dataset/raw/`
* Sorties : `train_idx.npy`, `val_idx.npy` et `stats.json` dans `dataset/data/`

**2. Entraînement (`train`)**
Entraîne le modèle choisi en compensant le déséquilibre des classes (14 % de classe `0`, 86 % de classe `1`). L'option `--preload_ram` charge les images en mémoire pour accélérer l'entraînement sur GPU.
```bash
python main.py --mode train --model baseline --epochs 25 --batch_size 128 --preload_ram
python main.py --mode train --model improved --epochs 18 --batch_size 128 --lr 2e-4 --preload_ram
```
* Sorties : poids (`results/[model]/weights/`), courbes et graphiques (`plots/`), logs (`logs/`)

*(Pour vérifier rapidement le code sur CPU avant de louer un GPU, ajouter `--fast_dev_run --epochs 1`.)*

**3. Évaluation (`eval`)**
Évalue le modèle sur le jeu de validation, calcule la note officielle `perf.sh`, règle automatiquement le meilleur seuil de décision et génère les graphiques d'analyse (matrice de confusion, courbes ROC/PR, pires erreurs et projection PCA des embeddings).
```bash
python main.py --mode eval --model improved
```

**4. Prédiction finale (`predict`)**
Génère le fichier de prédictions sur `db_test.raw` et vérifie qu'il contient bien 10 130 lignes de `0` ou `1`.
```bash
python main.py --mode predict --model improved
```
* Sortie : `results/predictions/predictions.txt`

## Visualisation des données (debug.py)

```bash
python debug.py
```
Génère les planches de vérification dans `results/visualization/` (couleurs RGB, exemples classe 0 vs 1, zones discriminantes).

## Lancer l'entraînement sur Vast.ai (GPU)

- Louer une instance équipée d'une image **PyTorch** (CUDA déjà pré-installé) avec au moins 15 Go de disque.
- Cloner le dépôt puis transférer `db_train.raw`, `db_test.raw` et `label_train.txt` dans `dataset/raw/` (via `scp` ou Jupyter).
- Installer les paquets manquants avec `pip install -r requirements.txt` (sans écraser CUDA), puis lancer les étapes `preprocess`, `train`, `eval` et `predict`.
- Récupérer `results/predictions/predictions.txt` puis supprimer l'instance pour respecter la confidentialité des données.

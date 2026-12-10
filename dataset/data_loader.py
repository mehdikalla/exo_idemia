"""
dataset/data_loader.py — Dataset PyTorch, augmentations d'images et DataLoaders.

Définit FaceDataset (lecture disque memmap ou préchargement en RAM), les augmentations
douces adaptées aux visages centrés 56x56, ainsi que les DataLoaders d'entraînement,
de validation et de test.
"""

import numpy as np
import torch as tc
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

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
    load_splits,
)


class FaceDataset(Dataset):
    """
    Dataset PyTorch permettant de lire les images 56x56x3 depuis un fichier binaire .raw.

    raw_path    : chemin vers db_train.raw ou db_test.raw
    nb_total    : nombre total d'images contenues dans le fichier binaire
    indices     : indices des images appartenant au split (train, val ou test)
    labels      : tableau des labels (None pour le jeu de test)
    transform   : transformations PyTorch appliquées à chaque image
    preload_ram : si True, charge le split en RAM pour accélérer l'entraînement sur GPU
    """

    def __init__(self, raw_path, nb_total, indices, labels=None, transform=None, preload_ram=False):
        self.raw_path = raw_path
        self.nb_total = int(nb_total)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.float32)
        self.transform = transform
        self.preload_ram = preload_ram

        self._memmap = None
        self._ram_images = None

        if self.preload_ram:
            # Le dataset pèse environ 1 Go en uint8 : le charger en RAM évite
            # les accès disque répétés pendant l'entraînement sur serveur GPU.
            mm = open_raw_memmap(self.raw_path, expected_count=self.nb_total)
            self._ram_images = np.array(mm[self.indices], copy=True)

    def _get_memmap(self):
        # Ouverture différée dans chaque worker pour rester compatible avec num_workers > 0
        if self._memmap is None:
            self._memmap = np.memmap(
                self.raw_path,
                dtype=np.uint8,
                mode="r",
                shape=(self.nb_total, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
            )
        return self._memmap

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        if self._ram_images is not None:
            img_np = self._ram_images[pos]
        else:
            raw_idx = int(self.indices[pos])
            img_np = np.array(self._get_memmap()[raw_idx], copy=True)

        img = Image.fromarray(img_np, mode="RGB")

        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        if self.labels is None:
            return img

        label = tc.tensor(self.labels[pos], dtype=tc.float32)
        return img, label


def build_transforms(mean, std, is_train=False):
    """
    Construit les transformations appliquées aux images 56x56x3.

    mean     : moyenne RGB calculée sur le split d'entraînement
    std      : écart-type RGB calculé sur le split d'entraînement
    is_train : active les augmentations douces si True
    """
    ops = []

    if is_train:
        # Les visages étant déjà bien centrés, on applique uniquement des variations douces :
        # - miroir horizontal (préserve lunettes, chapeau et barbe)
        # - légère rotation / translation / zoom (sans couper le front ni le menton)
        # - légère variation de luminosité et de contraste
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=8,
                translate=(0.04, 0.04),
                scale=(0.94, 1.06),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02,
            ),
        ])

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def _subsample_stratified(indices, labels, max_samples, seed=42):
    """
    Réduit la taille d'un split en conservant la même proportion de classes
    (utilisé uniquement avec --fast_dev_run pour tester vite sur CPU).
    """
    if len(indices) <= max_samples:
        return indices, labels

    rng = np.random.default_rng(seed)
    pos0 = np.where(labels == 0)[0]
    pos1 = np.where(labels == 1)[0]

    nb0 = max(1, int(round(max_samples * len(pos0) / len(labels))))
    nb1 = max(1, max_samples - nb0)

    sel0 = rng.choice(pos0, size=min(nb0, len(pos0)), replace=False)
    sel1 = rng.choice(pos1, size=min(nb1, len(pos1)), replace=False)
    sel = np.sort(np.concatenate([sel0, sel1]))
    return indices[sel], labels[sel]


def get_dataloaders(
    batch_size=64,
    num_workers=4,
    pin_memory=True,
    preload_ram=False,
    use_weighted_sampler=False,
    fast_dev_run=False,
    seed=42,
):
    """
    Retourne les DataLoaders PyTorch pour l'entraînement et la validation,
    ainsi que les statistiques et indices actifs associés.
    """
    train_idx, val_idx, stats = load_splits()
    all_labels = load_labels(TRAIN_LABELS_PATH)

    y_train = all_labels[train_idx]
    y_val = all_labels[val_idx]

    if fast_dev_run:
        train_idx, y_train = _subsample_stratified(train_idx, y_train, 2000, seed)
        val_idx, y_val = _subsample_stratified(val_idx, y_val, 600, seed + 1)

    mean = stats["mean_rgb"]
    std = stats["std_rgb"]

    train_tf = build_transforms(mean, std, is_train=True)
    val_tf = build_transforms(mean, std, is_train=False)

    train_set = FaceDataset(
        TRAIN_RAW_PATH, NB_TRAIN, train_idx, y_train, transform=train_tf, preload_ram=preload_ram
    )
    val_set = FaceDataset(
        TRAIN_RAW_PATH, NB_TRAIN, val_idx, y_val, transform=val_tf, preload_ram=preload_ram
    )

    # Ré-échantillonnage équilibré optionnel pour présenter autant de classe 0 que de classe 1
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        effectifs = np.bincount(y_train.astype(np.int64), minlength=2)
        poids_classe = 1.0 / np.maximum(effectifs, 1)
        poids_exemples = tc.as_tensor(poids_classe[y_train.astype(np.int64)], dtype=tc.double)
        sampler = WeightedRandomSampler(poids_exemples, num_samples=len(poids_exemples), replacement=True)
        shuffle = False

    persistent = num_workers > 0
    # drop_last=True évite un dernier mini-batch trop petit qui déstabiliserait BatchNorm
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=False,
    )

    infos = dict(stats)
    infos["active_train_idx"] = train_idx
    infos["active_val_idx"] = val_idx
    infos["norm_mean"] = list(mean)
    infos["norm_std"] = list(std)
    return train_loader, val_loader, infos


def get_eval_loader(indices, labels, mean, std, batch_size=128, num_workers=4, pin_memory=True):
    """
    Crée un DataLoader déterministe sans augmentation ni mélange (validation et embeddings).
    """
    eval_tf = build_transforms(mean, std, is_train=False)
    dataset = FaceDataset(TRAIN_RAW_PATH, NB_TRAIN, indices, labels, transform=eval_tf)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def get_test_loader(mean, std, batch_size=128, num_workers=4, pin_memory=True):
    """
    Crée le DataLoader ordonné (shuffle=False) sur les 10 130 images de db_test.raw
    afin que la ligne i de predictions.txt corresponde exactement à l'image i.
    """
    test_idx = np.arange(NB_TEST, dtype=np.int64)
    test_tf = build_transforms(mean, std, is_train=False)
    dataset = FaceDataset(TEST_RAW_PATH, NB_TEST, test_idx, labels=None, transform=test_tf)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

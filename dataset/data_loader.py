"""Dataset PyTorch (basé sur np.memmap) et création des DataLoaders.

Responsabilités :
    - FaceRawDataset : accès indexé aux images 56×56×3 sans charger 1 Go en RAM.
    - Pipelines de transformations (augmentations train, normalisation train/val/test).
    - Gestion optionnelle du déséquilibre via WeightedRandomSampler.
"""

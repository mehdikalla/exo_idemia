"""
src/models/cnn_model.py — Architecture du modèle de référence (baseline).

Définit CNN_model, un réseau convolutif léger à 4 étages entraîné de zéro directement
sur les images 56x56x3 pour établir un score de référence propre et rapide.
"""

import torch.nn as nn
from .blocks import Conv_Block, FC_Block


# Classe principale du modèle baseline (CNN entraîné de zéro sur 56x56)
class CNN_model(nn.Module):
    def __init__(self, in_channels=3, dropout_prob=0.3):
        """
        Modèle CNN simple servant de référence (baseline).

        Architecture :
        - 4 étages convolutifs (32 -> 64 -> 128 -> 256 canaux) avec MaxPool 2x2
          qui réduisent progressivement l'image : 56x56 -> 28 -> 14 -> 7 -> 3x3.
        - Aplatissement des cartes de caractéristiques (256 * 3 * 3 = 2304 valeurs).
        - Un bloc fully connected qui renvoie un score brut (logit) par image.
        """
        super().__init__()

        # Définition des blocs convolutifs
        self.conv_layers = nn.Sequential(
            Conv_Block(in_channels, 32, pool_size=2, dropout_prob=0.10),
            Conv_Block(32, 64, pool_size=2, dropout_prob=0.15),
            Conv_Block(64, 128, pool_size=2, dropout_prob=0.15),
            Conv_Block(128, 256, pool_size=2, dropout_prob=0.20),
        )

        # Définition du FC (images 56x56 -> 3x3 après 4 poolings 2x2)
        self.fc = FC_Block([256 * 3 * 3, 256, 1], dropout_prob=dropout_prob)

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.squeeze(-1)

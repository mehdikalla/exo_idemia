"""
src/models/blocks.py — Briques élémentaires réutilisables des réseaux de neurones.

Regroupe Conv_Block (double convolution + BatchNorm + MaxPool + Dropout),
Res_Block (bloc résiduel multi-échelles) et FC_Block (couches entièrement connectées).
"""

import torch as tc
import torch.nn as nn
import torch.nn.functional as F


# Classes de blocs de construction pour les modèles CNN et ResNN

class Conv_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, pool_size=2, dropout_prob=0.15):
        """
        Bloc convolutif standard (deux convolutions 3x3 + BatchNorm + ReLU + Pooling + Dropout).

        in_channels  : nombre de canaux en entrée
        out_channels : nombre de canaux en sortie
        kernel_size  : taille du noyau de convolution
        padding      : marge autour de l'image pour conserver la taille spatiale
        pool_size    : facteur de réduction spatiale (1 pour désactiver le pooling)
        dropout_prob : taux de dropout spatial appliqué en fin de bloc
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(pool_size, pool_size) if pool_size > 1 else nn.Identity()
        self.dropout = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        return x


class Res_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=(3, 5), pool_size=2, dropout_prob=0.15):
        """
        Bloc résiduel multi-échelles (inspiré de project_DL_KALLA) :
        - Plusieurs convolutions parallèles de tailles différentes (ex. 3x3 et 5x5)
          pour capter à la fois les détails fins (montures de lunettes, moustache) et
          des motifs plus larges (casquette, chapeau, barbe)
        - Une connexion résiduelle (shortcut) qui additionne directement l'entrée
          à la somme des branches convolutives
        - Un pooling et un dropout optionnels en fin de bloc

        kernel_sizes : tuple des tailles de noyaux parallèles
        pool_size    : facteur de réduction spatiale (1 pour conserver la résolution)
        dropout_prob : taux de dropout spatial en sortie du bloc
        """
        super().__init__()
        # Branches convolutives parallèles à plusieurs échelles
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=k, padding=(k - 1) // 2, bias=False)
            for k in kernel_sizes
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(out_channels) for _ in kernel_sizes])

        self.pool = nn.MaxPool2d(pool_size, pool_size) if pool_size > 1 else nn.Identity()
        self.dropout = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else nn.Identity()

        # Shortcut pour adapter la dimension de l'entrée lors d'un changement de canaux
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = self.shortcut(x)
        x_sum = 0
        for conv, bn in zip(self.convs, self.bns):
            x_sum = x_sum + bn(conv(x))
        x = F.relu(tc.add(x_sum, residual))
        x = self.pool(x)
        x = self.dropout(x)
        return x


class FC_Block(nn.Module):
    def __init__(self, layer_sizes, dropout_prob=0.3):
        """
        Bloc de couches entièrement connectées (MLP).

        layer_sizes  : liste d'entiers [in_dim, hidden1, ..., out_dim]
        dropout_prob : probabilité de dropout appliquée après chaque couche cachée
        """
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(in_dim, out_dim)
            for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:])
        ])
        self.dropout = nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        # Propagation à travers toutes les couches sauf la dernière avec ReLU + Dropout
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
            x = self.dropout(x)
        return self.layers[-1](x)

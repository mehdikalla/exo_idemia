import torch as tc
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .blocks import FC_Block, Res_Block


# Classe principale du modèle improved (Transfer Learning ResNet-18 + Res_Block + Embedding)
class ResNN_model(nn.Module):
    def __init__(
        self,
        embedding_dim=128,
        dropout_prob=0.3,
        pretrained=True,
        dataset_mean=(0.578065, 0.436659, 0.367519),
        dataset_std=(0.281006, 0.242673, 0.231165),
    ):
        """
        Modèle amélioré combinant Transfer Learning, bloc résiduel maison et embedding :

        - Utilise les mêmes images 56x56 que la baseline en entrée.
        - Réadapte automatiquement les couleurs vers ImageNet et agrandit l'image en 112x112.
        - Passe dans ResNet-18 pré-entraîné sur ImageNet (carte 512 x 4 x 4).
        - Affine ces cartes avec notre Res_Block multi-échelles (512 -> 256 canaux).
        - Garde une grille spatiale 2x2 (haut vs bas du visage), puis projette en un
          vecteur d'embedding de dimension 128 normalisé à 1 avant la décision finale.
        """
        super().__init__()
        self.embedding_dim = embedding_dim

        # Statistiques du dataset et d'ImageNet stockées dans le modèle
        self.register_buffer("ds_mean", tc.tensor(dataset_mean, dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("ds_std", tc.tensor(dataset_std, dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("im_mean", tc.tensor((0.485, 0.456, 0.406), dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", tc.tensor((0.229, 0.224, 0.225), dtype=tc.float32).view(1, 3, 1, 1))

        # Tronc convolutif ResNet-18 pré-entraîné (sans avgpool ni fc pour garder la grille 4x4)
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        # Raffinement résiduel multi-échelles via notre Res_Block (conserve la grille 4x4)
        self.res_head = Res_Block(512, 256, kernel_sizes=(1, 3), pool_size=1, dropout_prob=0.20)

        # Pooling spatial 2x2 pour distinguer le haut du visage (chapeau/yeux) du bas (barbe)
        self.spatial_pool = nn.AdaptiveAvgPool2d((2, 2))

        # Projection vers l'espace d'embedding de dimension 128
        self.embedding_proj = nn.Sequential(
            nn.Linear(256 * 2 * 2, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )

        # Facteur d'échelle apprenable pour contraster les scores après normalisation L2
        self.scale = nn.Parameter(tc.tensor(10.0))

        # Tête de classification finale à partir de l'embedding
        self.fc = FC_Block([embedding_dim, 64, 1], dropout_prob=dropout_prob)

    def set_dataset_stats(self, mean, std):
        """
        Met à jour la moyenne et l'écart-type du dataset utilisés pour la conversion vers ImageNet.
        """
        mean_t = tc.tensor(mean, dtype=self.ds_mean.dtype, device=self.ds_mean.device).view(1, 3, 1, 1)
        std_t = tc.tensor(std, dtype=self.ds_std.dtype, device=self.ds_std.device).view(1, 3, 1, 1)
        self.ds_mean.copy_(mean_t)
        self.ds_std.copy_(std_t)

    def _prepare_input(self, x):
        """
        Passe de la normalisation du dataset vers ImageNet et agrandit l'image en 112x112.
        """
        x = x * self.ds_std + self.ds_mean
        x = (x - self.im_mean) / self.im_std
        return F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)

    def get_embedding(self, x):
        """
        Extrait le vecteur d'embedding normalisé (norme L2 = 1) de dimension 128.
        """
        x = self._prepare_input(x)
        x = self.backbone(x)
        x = self.res_head(x)
        x = self.spatial_pool(x)
        x = x.view(x.size(0), -1)
        emb = self.embedding_proj(x)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x):
        emb = self.get_embedding(x)
        out = self.fc(emb * self.scale)
        return out.squeeze(-1)

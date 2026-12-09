import torch as tc
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .blocks import FC_Block


# Classe principale du modèle improved (Transfer Learning ConvNeXt-Tiny + Embedding 128D)
class ResNN_model(nn.Module):
    def __init__(
        self,
        embedding_dim=128,
        dropout_prob=0.4,
        pretrained=True,
        dataset_mean=(0.578065, 0.436659, 0.367519),
        dataset_std=(0.281006, 0.242673, 0.231165),
    ):
        """
        Modèle amélioré combinant ConvNeXt-Tiny pré-entraîné sur ImageNet et embedding 128D :

        - Reçoit les mêmes images 56x56 que la baseline en entrée.
        - Réadapte automatiquement les couleurs vers ImageNet et agrandit l'image en 112x112.
        - Extrait 768 caractéristiques avec ConvNeXt-Tiny (qui intègre nativement LayerNorm
          et Stochastic Depth pour limiter le sur-apprentissage).
        - Projette vers un embedding léger de dimension 128 normalisé à la norme 1 avant
          la décision finale par FC_Block.
        """
        super().__init__()
        self.embedding_dim = embedding_dim

        # Statistiques du dataset et d'ImageNet stockées dans le modèle
        self.register_buffer("ds_mean", tc.tensor(dataset_mean, dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("ds_std", tc.tensor(dataset_std, dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("im_mean", tc.tensor((0.485, 0.456, 0.406), dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", tc.tensor((0.229, 0.224, 0.225), dtype=tc.float32).view(1, 3, 1, 1))

        # Chargement de ConvNeXt-Tiny pré-entraîné (sortie : vecteur de 768 valeurs normalisé)
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        net = models.convnext_tiny(weights=weights)
        self.backbone = nn.Sequential(
            net.features,
            net.avgpool,
            net.classifier[0],  # LayerNorm2d(768)
            nn.Flatten(1),
        )

        # Tête légère vers l'espace d'embedding (évite de sur-apprendre sur le bruit de labels)
        self.head_dropout = nn.Dropout(dropout_prob)
        self.embedding_proj = nn.Sequential(
            nn.Linear(768, embedding_dim, bias=False),
            nn.LayerNorm(embedding_dim),
        )

        # Facteur d'échelle apprenable pour contraster les scores après normalisation L2
        self.scale = nn.Parameter(tc.tensor(10.0))

        # Tête de classification finale à partir de l'embedding
        self.fc = FC_Block([embedding_dim, 64, 1], dropout_prob=dropout_prob)

    def freeze_backbone(self):
        """
        Gèle le backbone ConvNeXt-Tiny pour entraîner d'abord la tête (époque de chauffe).
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """
        Dégèle l'ensemble du backbone pour affiner les filtres sur nos images de visages.
        """
        for param in self.backbone.parameters():
            param.requires_grad = True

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
        feat = self.backbone(x)
        emb = self.embedding_proj(self.head_dropout(feat))
        # Normalisation L2 effectuée en float32 pour éviter tout underflow/NaN en demi-précision FP16
        return F.normalize(emb.float(), p=2, dim=1)

    def forward(self, x):
        emb = self.get_embedding(x)
        out = self.fc(emb * self.scale)
        return out.squeeze(-1)

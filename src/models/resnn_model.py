"""
src/models/resnn_model.py — Architecture du modèle amélioré (improved).

Définit ResNN_model : transfer learning sur ConvNeXt-Tiny pré-entraîné (ImageNet) avec
extraction), projection vers un embedding 128D, dégel progressif en 3 phases et taux d'apprentissage adaptés par étage.
"""

import torch as tc
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# Classe principale du modèle improved (ConvNeXt-Tiny multi-échelle + Embedding 128D)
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
        Modèle amélioré basé sur ConvNeXt-Tiny pré-entraîné sur ImageNet :

        - Reçoit les mêmes images 56x56 que la baseline en entrée.
        - Réadapte automatiquement les couleurs vers ImageNet et agrandit l'image en 112x112.
        - Extrait une représentation multi-échelle :
            * Stage 3 (384 canaux, grille 7x7 moyennée en 2x2 -> 1536 valeurs) pour garder
              les détails locaux (lunettes, chapeau, barbe).
            * Stage 4 (768 canaux, moyenne globale -> 768 valeurs) pour le contexte global.
        - Projette les 2304 valeurs vers un embedding compact de dimension 128, suivi
          d'un classifieur linéaire simple (sans normalisation L2 forcée avant décision).
        - La méthode get_embedding(x) renvoie l'embedding normalisé L2 pour la visualisation PCA.
        """
        super().__init__()
        self.embedding_dim = embedding_dim

        # Statistiques du dataset et d'ImageNet stockées dans le modèle
        self.register_buffer("ds_mean", tc.tensor(dataset_mean, dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("ds_std", tc.tensor(dataset_std, dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("im_mean", tc.tensor((0.485, 0.456, 0.406), dtype=tc.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", tc.tensor((0.229, 0.224, 0.225), dtype=tc.float32).view(1, 3, 1, 1))

        # Découpage de ConvNeXt-Tiny en 4 étages pour le dégel progressif et l'extraction multi-échelle
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        net = models.convnext_tiny(weights=weights)
        self.stage1 = nn.Sequential(net.features[0], net.features[1])  # Stem + Stage 1 -> 96x28x28
        self.stage2 = nn.Sequential(net.features[2], net.features[3])  # Stage 2 -> 192x14x14
        self.stage3 = nn.Sequential(net.features[4], net.features[5])  # Stage 3 -> 384x7x7
        self.stage4 = nn.Sequential(net.features[6], net.features[7])  # Stage 4 -> 768x3x3
        self.stage4_norm = net.classifier[0]  # LayerNorm2d(768) pré-entraînée

        # Agrégation multi-échelle (Stage 3 en grille 2x2 + Stage 4 global = 1536 + 768 = 2304)
        self.stage3_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.stage3_norm = nn.LayerNorm(384 * 4)
        self.stage4_pool = nn.AdaptiveAvgPool2d(1)

        # Projection vers l'espace d'embedding 128D
        feature_dim = 384 * 4 + 768
        self.embedding_proj = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

        # Classifieur linéaire direct sur l'embedding non normalisé
        self.classifier = nn.Linear(embedding_dim, 1)

        # Suivi des étages gelés (maintenus en mode eval pour couper le Stochastic Depth)
        self._frozen_modules = []

    def set_unfreeze_phase(self, phase):
        """
        Règle le niveau de dégel du backbone en 3 phases :
        - Phase 1 : tout le backbone est gelé (seule la tête est entraînée).
        - Phase 2 : seul le Stage 4 (plus haut niveau) est dégelé avec la tête.
        - Phase 3 : tous les étages sont dégelés (fine-tuning complet).
        """
        tous_les_etages = [self.stage1, self.stage2, self.stage3, self.stage4, self.stage4_norm]

        if phase == 1:
            geles = tous_les_etages
        elif phase == 2:
            geles = [self.stage1, self.stage2, self.stage3]
        elif phase == 3:
            geles = []
        else:
            raise ValueError(f"Phase de dégel inconnue : {phase} (attendu : 1, 2 ou 3).")

        self._frozen_modules = geles
        geles_ids = {id(m) for m in geles}

        for mod in tous_les_etages:
            est_gele = id(mod) in geles_ids
            for param in mod.parameters():
                param.requires_grad = not est_gele
            if est_gele:
                mod.eval()
            else:
                mod.train(self.training)

    def freeze_backbone(self):
        """Gèle entièrement le backbone (Phase 1)."""
        self.set_unfreeze_phase(1)

    def unfreeze_backbone(self):
        """Dégèle l'ensemble du backbone (Phase 3)."""
        self.set_unfreeze_phase(3)

    def train(self, mode=True):
        """
        Empêche model.train() de réactiver le Stochastic Depth dans les étages gelés.
        """
        super().train(mode)
        if mode:
            for mod in self._frozen_modules:
                mod.eval()
        return self

    def get_parameter_groups(self, base_lr, weight_decay):
        """
        Construit des groupes de paramètres pour AdamW avec :
        - Un taux d'apprentissage croissant du début du réseau vers la tête :
          Stage 1 (base/30), Stage 2 (base/15), Stage 3 (base/6), Stage 4 (base/3), Tête (base).
        - Aucun weight decay sur les biais, les couches de normalisation et layer_scale.
        """
        lr_par_groupe = {
            "stage1": base_lr / 30.0,
            "stage2": base_lr / 15.0,
            "stage3": base_lr / 6.0,
            "stage4": base_lr / 3.0,
            "head": base_lr,
        }
        buckets = {k: {"decay": [], "no_decay": []} for k in lr_par_groupe}

        for name, param in self.named_parameters():
            if name.startswith("stage1."):
                cle = "stage1"
            elif name.startswith("stage2."):
                cle = "stage2"
            elif name.startswith("stage3."):
                cle = "stage3"
            elif name.startswith(("stage4.", "stage4_norm.")):
                cle = "stage4"
            else:
                cle = "head"

            # On exclut les biais, les poids de normalisation (1D) et layer_scale du weight decay
            sans_decay = (
                param.ndim < 2
                or name.endswith(".bias")
                or name == "bias"
                or "layer_scale" in name
            )
            buckets[cle]["no_decay" if sans_decay else "decay"].append(param)

        groupes = []
        for cle, lr in lr_par_groupe.items():
            if buckets[cle]["decay"]:
                groupes.append({"params": buckets[cle]["decay"], "lr": lr, "weight_decay": weight_decay})
            if buckets[cle]["no_decay"]:
                groupes.append({"params": buckets[cle]["no_decay"], "lr": lr, "weight_decay": 0.0})
        return groupes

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

    def _extract_raw_embedding(self, x):
        """
        Extrait le vecteur d'embedding de dimension 128 avant normalisation L2.
        """
        x = self._prepare_input(x)
        x = self.stage1(x)
        x = self.stage2(x)
        f3 = self.stage3(x)
        f4 = self.stage4(f3)

        # Branche Stage 3 : grille spatiale 2x2 aplatie (1536) + LayerNorm
        v3 = self.stage3_pool(f3).flatten(1)
        v3 = self.stage3_norm(v3)

        # Branche Stage 4 : moyenne globale + LayerNorm2d pré-entraînée (768)
        v4 = self.stage4_norm(self.stage4_pool(f4)).flatten(1)

        feat = tc.cat([v3, v4], dim=1)
        return self.embedding_proj(feat)

    def get_embedding(self, x):
        """
        Extrait le vecteur d'embedding normalisé (norme L2 = 1) de dimension 128 pour la PCA.
        """
        emb = self._extract_raw_embedding(x)
        # Normalisation L2 effectuée en float32 pour éviter tout underflow/NaN en demi-précision FP16
        return F.normalize(emb.float(), p=2, dim=1)

    def forward(self, x):
        emb = self._extract_raw_embedding(x)
        return self.classifier(emb).squeeze(-1)

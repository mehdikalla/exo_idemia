"""
src/network.py — Orchestration de l'entraînement, de l'évaluation et de l'inférence.

Contient la fonction de perte pondérée symétrique (WeightedBCELoss), l'export vérifié
des prédictions et la classe Network qui pilote les modèles baseline et improved.
"""

import os
import math
import json
import time
import numpy as np
import torch as tc
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from dataset.preprocessing import (
    NB_TRAIN,
    NB_TEST,
    STATS_PATH,
    TRAIN_RAW_PATH,
    TRAIN_LABELS_PATH,
    open_raw_memmap,
    load_labels,
    load_splits,
)
from dataset.data_loader import (
    get_dataloaders,
    get_eval_loader,
    get_test_loader,
)
from src.models.cnn_model import CNN_model
from src.models.resnn_model import ResNN_model
from src.utils.metrics import (
    compute_metrics,
    find_best_threshold,
    print_metrics,
    verify_perf_sh,
)
from src.utils.visualization import (
    plot_threshold_curve,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    plot_error_grid,
    plot_embedding_pca,
)


class WeightedBCELoss(nn.Module):
    """
    BCE pondérée symétrique : applique le poids de classe (pos_weight pour la classe 1,
    1.0 pour la classe 0) sur l'ensemble de la perte de chaque image.

    Contrairement à BCEWithLogitsLoss(pos_weight), cette formulation reste parfaitement
    symétrique quand on utilise du label smoothing ou du Mixup (pas de plafond sur p).
    """

    def __init__(self, pos_weight=1.0):
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(self, logits, targets, sample_weights=None):
        logits = logits.float()
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if sample_weights is None:
            sample_weights = targets * self.pos_weight + (1.0 - targets) * 1.0
        return (sample_weights.float() * bce).mean()


class BinaryFocalLoss(nn.Module):
    """
    Focal Loss binaire pondérée : diminue l'importance des images faciles et concentre
    l'entraînement sur les cas limites (lunettes fines, chapeau en bordure, barbe légère).
    """

    def __init__(self, pos_weight=1.0, gamma=2.0):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.gamma = float(gamma)

    def forward(self, logits, targets, sample_weights=None):
        logits = logits.float()
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = tc.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal = (1.0 - pt).pow(self.gamma)
        if sample_weights is None:
            sample_weights = targets * self.pos_weight + (1.0 - targets) * 1.0
        return (sample_weights.float() * focal * bce).mean()


def _amp_config(device):
    """
    Active la demi-précision automatique uniquement sur GPU CUDA (environ 2x plus rapide).
    """
    if device != "cuda":
        return False, tc.float32, False
    bf16_ok = getattr(tc.cuda, "is_bf16_supported", lambda: False)()
    if bf16_ok:
        return True, tc.bfloat16, False
    return True, tc.float16, True


def _make_grad_scaler(enabled):
    """
    Initialise le GradScaler de manière compatible avec PyTorch 2.0 jusqu'aux versions récentes.
    """
    if hasattr(tc, "amp") and hasattr(tc.amp, "GradScaler"):
        try:
            return tc.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return tc.amp.GradScaler(enabled=enabled)
    return tc.cuda.amp.GradScaler(enabled=enabled)


def _build_optimizer_groups(model, lr, weight_decay):
    """
    Construit les groupes de paramètres AdamW en excluant les biais et couches
    de normalisation du weight decay (et en appliquant un LR par étage pour improved).
    """
    if hasattr(model, "get_parameter_groups"):
        return model.get_parameter_groups(base_lr=lr, weight_decay=weight_decay)

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim < 2 or name.endswith(".bias") or name == "bias":
            no_decay.append(param)
        else:
            decay.append(param)

    groupes = []
    if decay:
        groupes.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groupes.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groupes


def export_predictions(probs, threshold, output_path):
    """
    Applique le seuil de décision, écrit le fichier predictions.txt (10 130 lignes, 0 ou 1)
    et vérifie immédiatement le format du fichier généré.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    preds = (np.asarray(probs, dtype=np.float64) >= float(threshold)).astype(np.int64)

    if len(preds) != NB_TEST:
        raise ValueError(f"Nombre de prédictions invalide : {len(preds)} (attendu : {NB_TEST}).")

    with open(output_path, "w", encoding="ascii", newline="\n") as f:
        for val in preds:
            f.write(f"{int(val)}\n")

    # Contrôle de relecture du fichier écrit
    with open(output_path, "r", encoding="ascii") as f:
        lignes = [l.strip() for l in f]
    assert len(lignes) == NB_TEST, f"Nombre de lignes incorrect : {len(lignes)}"
    assert set(lignes).issubset({"0", "1"}), "Le fichier ne doit contenir que 0 ou 1."

    n0 = int((preds == 0).sum())
    n1 = int((preds == 1).sum())
    pct0 = 100.0 * n0 / len(preds)
    print(f"Fichier sauvegardé et vérifié : {output_path}")
    print(f"  10 130 lignes | Classe 0 : {n0} ({pct0:.2f} %) | Classe 1 : {n1} ({100 - pct0:.2f} %)")
    if pct0 < 8.0 or pct0 > 22.0:
        print("  [ATTENTION] La proportion de classe 0 s'éloigne des ~13,7 % attendus.")
    return preds


# Classe principale pour gérer le modèle, l'entraînement, la validation et les prédictions
class Network:
    def __init__(
        self,
        model_name,
        device,
        lr=1e-3,
        weight_decay=1e-2,
        dropout_prob=0.3,
        loss_name="weighted_bce",
        pretrained=True,
    ):
        self.model_name = model_name
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout_prob = dropout_prob
        self.loss_name = loss_name

        if model_name == "baseline":
            self.model = CNN_model(dropout_prob=dropout_prob).to(self.device)
        elif model_name == "improved":
            self.model = ResNN_model(dropout_prob=dropout_prob, pretrained=pretrained).to(self.device)
        else:
            raise ValueError(f"Modèle inconnu : {model_name} (attendu : baseline ou improved).")

        # Statistiques de normalisation (mises à jour depuis stats.json si disponible)
        self.norm_mean = [0.578065, 0.436659, 0.367519]
        self.norm_std = [0.281006, 0.242673, 0.231165]
        if os.path.exists(STATS_PATH):
            with open(STATS_PATH, "r", encoding="utf-8") as f:
                stats = json.load(f)
            self.norm_mean = stats.get("mean_rgb", self.norm_mean)
            self.norm_std = stats.get("std_rgb", self.norm_std)

        if hasattr(self.model, "set_dataset_stats"):
            self.model.set_dataset_stats(self.norm_mean, self.norm_std)

        # Construction d'AdamW sans weight decay sur les biais/normalisations (et LR par étage sur improved)
        param_groups = _build_optimizer_groups(self.model, self.lr, self.weight_decay)
        self.optimizer = tc.optim.AdamW(param_groups)
        self.scheduler = None
        self.criterion = None
        self.eff_pos_weight = 1.0

        # Stockage des DataLoaders et des meilleurs résultats de validation
        self.train_loader = None
        self.val_loader = None
        self.stats = None
        self.val_probs = None
        self.val_true = None
        self.best_threshold = 0.5
        self.best_note = -1e9
        self.best_state_dict = None

    def _build_criterion(self, pos_weight):
        self.eff_pos_weight = float(pos_weight)
        if self.loss_name == "weighted_bce":
            # pos_weight = N_0 / N_1 ≈ 0.1586 : rééquilibre symétriquement les deux classes
            return WeightedBCELoss(pos_weight=pos_weight)
        if self.loss_name == "bce":
            return nn.BCEWithLogitsLoss()
        if self.loss_name == "focal":
            return BinaryFocalLoss(pos_weight=pos_weight, gamma=2.0)
        raise ValueError(f"Loss inconnue : {self.loss_name}")

    def _compute_loss(self, logits, targets, sample_weights=None):
        if isinstance(self.criterion, (WeightedBCELoss, BinaryFocalLoss)):
            return self.criterion(logits.float(), targets.float(), sample_weights=sample_weights)
        return self.criterion(logits.float(), targets.float())

    def create_loaders(
        self,
        batch_size=64,
        num_workers=4,
        preload_ram=False,
        use_weighted_sampler=False,
        fast_dev_run=False,
        seed=42,
    ):
        """
        Crée les DataLoaders train et validation ainsi que la fonction de perte associée.
        """
        nw = num_workers if self.device == "cuda" else min(num_workers, 2)
        self.train_loader, self.val_loader, self.stats = get_dataloaders(
            batch_size=batch_size,
            num_workers=nw,
            pin_memory=(self.device == "cuda"),
            preload_ram=preload_ram,
            use_weighted_sampler=use_weighted_sampler,
            fast_dev_run=fast_dev_run,
            seed=seed,
        )
        self.norm_mean = self.stats["norm_mean"]
        self.norm_std = self.stats["norm_std"]
        if hasattr(self.model, "set_dataset_stats"):
            self.model.set_dataset_stats(self.norm_mean, self.norm_std)

        # Si on ré-équilibre déjà les batchs par sampler, on garde pos_weight = 1.0
        eff_pos_weight = 1.0 if use_weighted_sampler else self.stats["pos_weight"]
        self.criterion = self._build_criterion(eff_pos_weight)

    def train(
        self,
        num_epochs,
        label_smoothing=0.02,
        use_mixup=True,
        mixup_alpha=0.2,
        freeze_epochs=1,
        patience=5,
    ):
        """
        Lance l'entraînement et la validation sur num_epochs époques.

        Mesures anti-overfitting et stabilité intégrées :
        - label_smoothing (0.02) : limite la sur-confiance sur les labels bruités sans biaiser la loss.
        - Mixup léger (50 % des batchs) : régularise les frontières sans casser l'alignement.
        - Dégel progressif en 3 phases (improved) : tête seule -> Stage 4 -> réseau complet
          avec taux d'apprentissage par étage et étages gelés maintenus en mode eval.
        - Early Stopping (patience) : arrête l'entraînement si la note val ne progresse plus.
        """
        use_amp, amp_dtype, use_scaler = _amp_config(self.device)
        scaler = _make_grad_scaler(True) if use_scaler else None

        # Décroissance cosinus proportionnelle à chaque groupe de LR (de 100 % jusqu'à 1 %)
        total_steps = max(num_epochs, 1)
        min_ratio = 0.01
        self.scheduler = tc.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda ep: min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(ep, total_steps) / total_steps)),
        )

        logs = {
            "train_loss": [],
            "val_loss": [],
            "val_note": [],
            "val_note_05": [],
            "val_hter": [],
            "val_auc": [],
        }

        nb_params = sum(p.numel() for p in self.model.parameters())
        res_str = "112x112 (ConvNeXt-Tiny multi-échelle)" if self.model_name == "improved" else "56x56"
        print(f"Modèle : {self.model_name} ({self.model.__class__.__name__}) | {nb_params/1e6:.2f} M paramètres | entrée {res_str}")

        # Planification du dégel progressif pour le modèle improved
        degel_progressif = hasattr(self.model, "set_unfreeze_phase") and freeze_epochs > 0 and num_epochs > 1
        phase1_end = 0
        phase2_end = 0
        if degel_progressif:
            phase1_end = min(freeze_epochs, max(num_epochs - 2, 1))
            if num_epochs >= phase1_end + 4:
                stage4_epochs = 2
            elif num_epochs >= phase1_end + 2:
                stage4_epochs = 1
            else:
                stage4_epochs = 0
            phase2_end = phase1_end + stage4_epochs

            self.model.set_unfreeze_phase(1)
            print(f"--- Phase 1 (époques 1 à {phase1_end}) : backbone gelé (tête seule, lr={self.lr:.1e}) ---")
        elif hasattr(self.model, "set_unfreeze_phase"):
            self.model.set_unfreeze_phase(3)

        epochs_sans_gain = 0

        for epoch in range(1, num_epochs + 1):
            print("--------------------------------")
            print(f"--- Epoch {epoch}/{num_epochs} ---")
            t0 = time.perf_counter()

            if degel_progressif:
                if phase2_end > phase1_end and epoch == phase1_end + 1:
                    self.model.set_unfreeze_phase(2)
                    print(
                        f"--- Phase 2 (époques {phase1_end + 1} à {phase2_end}) : "
                        f"dégel du Stage 4 + tête (lr stage4={self.lr / 3.0:.1e}) ---"
                    )
                elif epoch == phase2_end + 1:
                    self.model.set_unfreeze_phase(3)
                    epochs_sans_gain = 0
                    print(
                        f"--- Phase 3 (époques {phase2_end + 1} à {num_epochs}) : "
                        f"dégel complet avec LR par étage ({self.lr / 30.0:.1e} -> {self.lr:.1e}) ---"
                    )

            # ------- TRAIN -------
            self.model.train()
            somme_loss = 0.0
            nb_exemples = 0

            pbar = tqdm(self.train_loader, desc=f"Train {epoch}/{num_epochs}", leave=False)
            for inputs, labels in pbar:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # Poids calculé sur les vrais labels (avant lissage) pour préserver la symétrie des classes
                sample_weights = labels * self.eff_pos_weight + (1.0 - labels) * 1.0

                # Lissage léger des labels pour limiter la sur-confiance sur les cas bruités
                if label_smoothing > 0.0:
                    targets = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
                else:
                    targets = labels

                # Mixup léger sur 50 % des batchs : empêche de mémoriser par cœur le train
                if use_mixup and mixup_alpha > 0.0 and np.random.rand() < 0.5:
                    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                    perm = tc.randperm(inputs.size(0), device=self.device)
                    inputs = lam * inputs + (1.0 - lam) * inputs[perm]
                    targets = lam * targets + (1.0 - lam) * targets[perm]
                    sample_weights = lam * sample_weights + (1.0 - lam) * sample_weights[perm]

                self.optimizer.zero_grad(set_to_none=True)
                with tc.amp.autocast(device_type=self.device, dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(inputs)
                loss = self._compute_loss(logits, targets, sample_weights=sample_weights)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    tc.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    tc.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    self.optimizer.step()

                bs = inputs.size(0)
                somme_loss += float(loss.item()) * bs
                nb_exemples += bs
                pbar.set_postfix(loss=f"{somme_loss / max(nb_exemples, 1):.4f}")

            train_loss = somme_loss / max(nb_exemples, 1)
            self.scheduler.step()

            # ------- VALIDATION -------
            self.model.eval()
            val_somme_loss = 0.0
            val_nb = 0
            val_probs_list = []
            val_true_list = []

            with tc.no_grad():
                for inputs, labels in self.val_loader:
                    inputs = inputs.to(self.device, non_blocking=True)
                    labels_dev = labels.to(self.device, non_blocking=True)

                    with tc.amp.autocast(device_type=self.device, dtype=amp_dtype, enabled=use_amp):
                        logits = self.model(inputs)
                    logits_f32 = logits.float()
                    loss = self._compute_loss(logits_f32, labels_dev.float())
                    probs = tc.sigmoid(logits_f32)

                    bs = inputs.size(0)
                    val_somme_loss += float(loss.item()) * bs
                    val_nb += bs
                    val_probs_list.append(probs.cpu().numpy())
                    val_true_list.append(labels.numpy().astype(np.int64))

            val_loss = val_somme_loss / max(val_nb, 1)
            val_probs = np.concatenate(val_probs_list)
            val_true = np.concatenate(val_true_list)
            metrics = compute_metrics(val_true, val_probs, threshold=None)

            logs["train_loss"].append(train_loss)
            logs["val_loss"].append(val_loss)
            logs["val_note"].append(metrics["note"])
            logs["val_note_05"].append(metrics["note_at_05"])
            logs["val_hter"].append(metrics["hter"])
            logs["val_auc"].append(metrics["roc_auc"])

            duree = time.perf_counter() - t0
            print(f"Train Loss : {train_loss:.4f} | Val Loss : {val_loss:.4f} | Temps : {duree:.1f}s")
            print(
                f"Val Note : {metrics['note']:.2f}/100 (seuil={metrics['threshold']:.3f}) | "
                f"HTER : {metrics['hter']*100:.2f} % | "
                f"Err0 : {metrics['err_rate_0']*100:.2f} % | Err1 : {metrics['err_rate_1']*100:.2f} % | "
                f"ROC-AUC : {metrics['roc_auc']:.4f}"
            )

            # On garde en mémoire (sur CPU pour économiser la VRAM) les meilleurs poids selon la note officielle
            if metrics["note"] > self.best_note:
                self.best_note = metrics["note"]
                self.best_threshold = metrics["threshold"]
                self.best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
                self.val_probs = val_probs
                self.val_true = val_true
                epochs_sans_gain = 0
                print("  --> Nouveau meilleur modèle retenu")
            else:
                epochs_sans_gain += 1
                if patience > 0 and epochs_sans_gain >= patience and epoch > phase2_end:
                    print(f"  [Early Stopping] Aucune amélioration depuis {patience} époques, arrêt.")
                    break

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        return logs

    def predict_probs(self, loader, use_tta=True, desc="Inférence"):
        """
        Calcule les probabilités prédites (classe 1) sur un DataLoader.

        Si use_tta=True, on moyenne la probabilité de l'image normale et de son
        miroir gauche/droite (prédiction plus stable).
        """
        self.model.eval()
        use_amp, amp_dtype, _ = _amp_config(self.device)

        probs_list = []
        targets_list = []
        avec_labels = False

        with tc.no_grad():
            for batch in tqdm(loader, desc=desc, leave=False):
                if isinstance(batch, (list, tuple)):
                    inputs, labels = batch
                    avec_labels = True
                    targets_list.append(labels.numpy())
                else:
                    inputs = batch

                inputs = inputs.to(self.device, non_blocking=True)
                with tc.amp.autocast(device_type=self.device, dtype=amp_dtype, enabled=use_amp):
                    probs = tc.sigmoid(self.model(inputs).float())
                    if use_tta:
                        inputs_miroir = tc.flip(inputs, dims=[-1])
                        probs_miroir = tc.sigmoid(self.model(inputs_miroir).float())
                        probs = 0.5 * (probs + probs_miroir)

                probs_list.append(probs.cpu().numpy())

        probs_arr = np.concatenate(probs_list)
        targets_arr = np.concatenate(targets_list).astype(np.int64) if avec_labels else None
        return probs_arr, targets_arr

    def extract_embeddings(self, loader, desc="Extraction embeddings"):
        """
        Extrait les vecteurs d'embedding (128 dimensions) pour un modèle improved.
        Retourne (None, None) si le modèle (ex. baseline) ne possède pas de couche d'embedding.
        """
        if not hasattr(self.model, "get_embedding"):
            return None, None

        self.model.eval()
        use_amp, amp_dtype, _ = _amp_config(self.device)

        embs_list = []
        targets_list = []
        avec_labels = False

        with tc.no_grad():
            for batch in tqdm(loader, desc=desc, leave=False):
                if isinstance(batch, (list, tuple)):
                    inputs, labels = batch
                    avec_labels = True
                    targets_list.append(labels.numpy())
                else:
                    inputs = batch

                inputs = inputs.to(self.device, non_blocking=True)
                with tc.amp.autocast(device_type=self.device, dtype=amp_dtype, enabled=use_amp):
                    emb = self.model.get_embedding(inputs)
                embs_list.append(emb.float().cpu().numpy())

        embs = np.concatenate(embs_list)
        targets = np.concatenate(targets_list).astype(np.int64) if avec_labels else None
        return embs, targets

    def save_analysis_plots(
        self, y_true, probs, val_idx, metrics, thr_info, plots_dir, version=1, batch_size=128, num_workers=4
    ):
        """
        Enregistre les graphiques d'analyse sur validation :
        seuil, matrice de confusion, courbes ROC/PR, planche d'erreurs, et projection PCA
        des embeddings pour le modèle improved.
        """
        os.makedirs(plots_dir, exist_ok=True)
        plot_threshold_curve(
            thr_info["thresholds"], thr_info["notes"],
            thr_info["best_threshold"], thr_info["best_note"],
            save_path=os.path.join(plots_dir, f"threshold_curve_{version}.png"),
        )
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            save_path=os.path.join(plots_dir, f"confusion_matrix_{version}.png"),
        )
        plot_roc_pr_curves(
            y_true, probs, metrics["roc_auc"], metrics["pr_auc_class0"], metrics["eer"],
            save_path=os.path.join(plots_dir, f"roc_pr_curves_{version}.png"),
        )
        raw_images = open_raw_memmap(TRAIN_RAW_PATH, expected_count=NB_TRAIN)
        plot_error_grid(
            raw_images, val_idx, y_true, probs, metrics["threshold"],
            save_path=os.path.join(plots_dir, f"error_grid_{version}.png"),
        )

        # Projection 2D automatique de l'espace d'embedding pour le modèle improved
        if hasattr(self.model, "get_embedding"):
            nw = num_workers if self.device == "cuda" else min(num_workers, 2)
            val_loader = get_eval_loader(
                val_idx, y_true, self.norm_mean, self.norm_std,
                batch_size=batch_size, num_workers=nw, pin_memory=(self.device == "cuda"),
            )
            embs, labels = self.extract_embeddings(val_loader, desc="PCA embeddings val")
            if embs is not None:
                pca_path = os.path.join(plots_dir, f"embedding_pca_{version}.png")
                plot_embedding_pca(embs, labels, save_path=pca_path)
                print(f"Projection PCA des embeddings sauvegardée : {pca_path}")

    def evaluate(self, use_tta=True, batch_size=128, num_workers=4, plots_dir=None, version=1):
        """
        Évalue le modèle sur le jeu de validation complet, calibre le seuil optimal
        et génère les graphiques de diagnostic.
        """
        _, val_idx, _ = load_splits()
        all_labels = load_labels(TRAIN_LABELS_PATH)
        y_val = all_labels[val_idx]

        nw = num_workers if self.device == "cuda" else min(num_workers, 2)
        val_loader = get_eval_loader(
            val_idx, y_val, self.norm_mean, self.norm_std,
            batch_size=batch_size, num_workers=nw, pin_memory=(self.device == "cuda"),
        )

        probs, targets = self.predict_probs(val_loader, use_tta=use_tta, desc="Évaluation val")
        self.val_probs = probs
        self.val_true = targets

        thr_info = find_best_threshold(targets, probs)
        metrics = compute_metrics(targets, probs, threshold=thr_info["best_threshold"])
        self.best_threshold = metrics["threshold"]
        self.best_note = metrics["note"]

        print_metrics(metrics, title=f"Validation {self.model_name} (TTA={use_tta})")

        # Contrôle direct avec le script officiel perf.sh d'Idemia
        y_pred = (probs >= metrics["threshold"]).astype(np.int64)
        sortie_perf = verify_perf_sh(targets, y_pred)
        if sortie_perf:
            print(f"  [Vérification perf.sh] {sortie_perf}")

        if plots_dir is not None:
            self.save_analysis_plots(
                targets, probs, val_idx, metrics, thr_info, plots_dir,
                version=version, batch_size=batch_size, num_workers=num_workers,
            )

        return metrics

    def predict_test(self, output_path="results/predictions/predictions.txt", threshold=None, use_tta=True, batch_size=128, num_workers=4):
        """
        Prédit les 10 130 images de db_test.raw et génère le fichier predictions.txt.
        """
        seuil = self.best_threshold if threshold is None else float(threshold)
        print(f"Inférence sur db_test.raw | seuil = {seuil:.3f} | TTA = {use_tta}")

        nw = num_workers if self.device == "cuda" else min(num_workers, 2)
        test_loader = get_test_loader(
            self.norm_mean, self.norm_std,
            batch_size=batch_size, num_workers=nw, pin_memory=(self.device == "cuda"),
        )

        test_probs, _ = self.predict_probs(test_loader, use_tta=use_tta, desc="Prédiction test")
        export_predictions(test_probs, threshold=seuil, output_path=output_path)
        return test_probs

    def save_weights(self, file_path):
        """
        Sauvegarde les poids du modèle, la normalisation et le seuil calibré.
        """
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "model_name": self.model_name,
            "dropout_prob": self.dropout_prob,
            "norm_mean": self.norm_mean,
            "norm_std": self.norm_std,
            "best_threshold": float(self.best_threshold),
            "best_note": float(self.best_note),
        }
        tc.save(checkpoint, file_path)
        print(f"Modèle sauvegardé : {file_path}")

    def load_weights(self, file_path):
        """
        Charge les poids et les paramètres associés depuis un fichier weights_X.pth.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Poids introuvables : {file_path}")

        ckpt = tc.load(file_path, map_location=self.device, weights_only=False)
        if ckpt.get("model_name") != self.model_name:
            raise ValueError(
                f"Incohérence de modèle : le fichier {file_path} correspond à "
                f"'{ckpt.get('model_name')}', mais --model '{self.model_name}' a été demandé."
            )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.norm_mean = ckpt.get("norm_mean", self.norm_mean)
        self.norm_std = ckpt.get("norm_std", self.norm_std)
        if hasattr(self.model, "set_dataset_stats"):
            self.model.set_dataset_stats(self.norm_mean, self.norm_std)
        self.best_threshold = float(ckpt.get("best_threshold", 0.5))
        self.best_note = float(ckpt.get("best_note", 0.0))

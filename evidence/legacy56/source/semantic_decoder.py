from __future__ import annotations

import math

import torch
import torch.nn as nn
import lightning as L
from typing import Any

from brainmagick.brain_model import BrainModel, ConformerBrainModel
from augmentation import apply_easy_augmentation, apply_hard_augmentation
from losses import vicreg_loss, uniformity_loss_normalized
from losses import mmd_loss
from losses import variance_alignment_loss
from contrastive import SigLipLoss, DSigLipLoss, ClipLoss
from evaluating_model import EvaluatingModel
import torch.nn.functional as F


class SemanticDecoder(L.LightningModule):
    def __init__(self, input_dim, embedding_dim, loss_type, learning_rate, dropout=0.0, aggregation: str="avg", eval_mode = False, normalize_embeddings = False, attention_heads = 4, use_vicreg=False, vicreg_weight=1.0, use_projection_head=True, use_mmd=False, mmd_weight=1.0, vicreg_sim_coeff=1.0, vicreg_std_coeff=1.0, vicreg_cov_coeff=1.0, norm_loss_weight=0.0, alignment_loss_weight=0.0, norm_loss_start_epoch=0, cosine_loss_weight=0.0, contrastive_loss_weight=1.0, variance_alignment_start_epoch=0, variance_alignment_var_weight=1.0, variance_alignment_cov_weight=0.0, uniformity_loss_weight=0.0, use_dynamic_loss_weights=False,
                 schedule_learning_progression_epochs_num=40,
                 cosine_schedule_mode="increase",
                 uniformity_schedule_mode="constant",
                 contrastive_schedule_mode="increase",
                 warmup_epochs=0,
                 min_learning_rate=1e-6,
                 model_norm = "batch",
                 brain_model_arch: str = "brainmagick",
                 brain_conv_channels: int = 320,
                 brain_conv_layers: int = 10,
                 brain_conv_dilation_growth: int = 2,
                 conformer_dim: int = 256,
                 conformer_layers: int = 4,
                 conformer_downsample: int = 4,
                 conformer_ff_mult: int = 4,
                 conformer_conv_kernel: int = 31,
                 loss_norm_kind="xy",
                 val_rsa_every_n_epochs: int = 5,
                 use_attention_mask: bool = False,
                 evaluated_vectors_dir=None,
                 use_easy_positive_augmentation: bool = False,
                 use_hard_negative_augmentation: bool = False,
                 num_easy_augmentations: int = 1,
                 num_hard_augmentations: int = 1,
                 easy_noise_std: float = 0.01,
                 easy_time_jitter: int = 5,
                 easy_channel_drop_p: float = 0.05,
                 hard_noise_std: float = 0.05,
                 hard_time_jitter: int = 25,
                 hard_channel_drop_p: float = 0.2,
                 hard_augmentation_mode: str = "shift",
                 hard_neg_start_epoch: int = 0,
                 use_negative_queue: bool = False,
                 negative_queue_size: int = 0,
                 n_subjects: int = 1,
                 subject_id_map: dict | None = None,
                 auxiliary_loss_mode: str = "all",
                 target_type: str = "semantic_vector",
                 t5_num_tokens: int = 128,
                 t5_hidden_dim: int = 512,
                 residual_cosine_loss_weight: float = 0.0,
                 residual_contrastive_loss_weight: float = 0.0,
                 residual_center_mean: Any = None,
                 contrastive_init_temperature: float | None = None,
                 contrastive_init_bias: float | None = None,
                 ada_residual_target_mode: str = "none",
                 ada_residual_target_mu: Any = None,
                 ada_residual_target_pca_basis: Any = None,
                 ada_residual_target_coeff_mean: Any = None,
                 ada_residual_target_coeff_std: Any = None,
                 ada_residual_component_metadata: dict | None = None,
                 ada_residual_target_scale: float = 1.0,
                 residual_target_cosine_loss_weight: float = 0.0,
                 residual_target_mse_loss_weight: float = 0.0,
                 residual_target_contrastive_loss_weight: float = 0.0,
                 semantic_negative_bank: Any = None,
                 semantic_negative_bank_mode: str = "off",
                 semantic_negative_bank_size: int = 0,
                 semantic_negative_bank_topk: int = 16,
                 semantic_negative_bank_start_epoch: int = 0,
                 semantic_negative_bank_exclude_positive_threshold: float = 0.9995,
                 **kwargs):
        super(SemanticDecoder, self).__init__()
        self.save_hyperparameters(ignore=[
            "residual_center_mean",
            "ada_residual_target_mu",
            "ada_residual_target_pca_basis",
            "ada_residual_target_coeff_mean",
            "ada_residual_target_coeff_std",
            "semantic_negative_bank",
        ])
        self.learning_rate = learning_rate
        self.input_dim = input_dim
        self.eval_mode = eval_mode
        self.normalize_embeddings = normalize_embeddings
        self.use_vicreg = use_vicreg
        self.vicreg_weight = vicreg_weight
        self.use_projection_head = use_projection_head
        self.vicreg_sim_coeff = vicreg_sim_coeff
        self.vicreg_std_coeff = vicreg_std_coeff
        self.vicreg_cov_coeff = vicreg_cov_coeff
        self.norm_loss_weight = norm_loss_weight
        self.alignment_loss_weight = alignment_loss_weight
        self.norm_loss_start_epoch = norm_loss_start_epoch
        self.use_dynamic_loss_weights = use_dynamic_loss_weights
        self.schedule_learning_progression_epochs_num = schedule_learning_progression_epochs_num
        self.cosine_schedule_mode = cosine_schedule_mode
        self.uniformity_schedule_mode = uniformity_schedule_mode
        self.contrastive_schedule_mode = contrastive_schedule_mode
        self.warmup_epochs = warmup_epochs
        self.min_learning_rate = min_learning_rate
        self.loss_norm_kind = loss_norm_kind
        self.val_rsa_every_n_epochs = max(1, int(val_rsa_every_n_epochs))
        self.use_attention_mask = use_attention_mask
        self.auxiliary_loss_mode = str(auxiliary_loss_mode).lower()
        if self.auxiliary_loss_mode not in {"all", "direct"}:
            raise ValueError(
                "auxiliary_loss_mode must be one of {'all', 'direct'}; "
                f"got {auxiliary_loss_mode!r}"
            )
        self.target_type = str(target_type)
        self.t5_num_tokens = int(t5_num_tokens)
        self.t5_hidden_dim = int(t5_hidden_dim)
        self.residual_cosine_loss_weight = float(residual_cosine_loss_weight)
        self.residual_contrastive_loss_weight = float(residual_contrastive_loss_weight)
        self.ada_residual_target_mode = str(ada_residual_target_mode).lower()
        if self.ada_residual_target_mode not in {"none", "mean_only", "pca_coeff"}:
            raise ValueError(
                "ada_residual_target_mode must be one of {'none', 'mean_only', 'pca_coeff'}; "
                f"got {ada_residual_target_mode!r}"
            )
        self.residual_target_cosine_loss_weight = float(residual_target_cosine_loss_weight)
        self.residual_target_mse_loss_weight = float(residual_target_mse_loss_weight)
        self.ada_residual_target_scale = float(ada_residual_target_scale)
        if self.ada_residual_target_scale <= 0.0:
            raise ValueError("ada_residual_target_scale must be positive")
        self.residual_target_contrastive_loss_weight = float(residual_target_contrastive_loss_weight)
        self.ada_residual_component_metadata = dict(ada_residual_component_metadata or {})
        if residual_center_mean is None:
            residual_center_mean_tensor = torch.empty(0, dtype=torch.float32)
        else:
            residual_center_mean_tensor = torch.as_tensor(residual_center_mean, dtype=torch.float32).flatten()
        if (
            (self.residual_cosine_loss_weight > 0.0 or self.residual_contrastive_loss_weight > 0.0)
            and residual_center_mean_tensor.numel() != int(embedding_dim)
        ):
            raise ValueError(
                "residual_center_mean must be provided with shape [embedding_dim] "
                "when a residual-space loss is enabled"
            )
        self.register_buffer(
            "residual_center_mean",
            residual_center_mean_tensor,
            persistent=False,
        )
        if ada_residual_target_mu is None:
            ada_residual_target_mu_tensor = torch.empty(0, dtype=torch.float32)
        else:
            ada_residual_target_mu_tensor = torch.as_tensor(ada_residual_target_mu, dtype=torch.float32).flatten()
        ada_dim = int(ada_residual_target_mu_tensor.numel()) if ada_residual_target_mu_tensor.numel() > 0 else int(embedding_dim)
        if self.ada_residual_target_mode == "mean_only" and ada_residual_target_mu_tensor.numel() != int(embedding_dim):
            raise ValueError(
                "ada_residual_target_mu must be provided with shape [embedding_dim] "
                "when ada_residual_target_mode == 'mean_only'"
            )
        if self.ada_residual_target_mode == "pca_coeff" and ada_residual_target_mu_tensor.numel() == 0:
            raise ValueError(
                "ada_residual_target_mu must be provided with shape [ada_embedding_dim] "
                "when ada_residual_target_mode == 'pca_coeff'"
            )
        self.register_buffer(
            "ada_residual_target_mu",
            ada_residual_target_mu_tensor,
            persistent=False,
        )
        if ada_residual_target_pca_basis is None:
            pca_basis_tensor = torch.empty((0, 0), dtype=torch.float32)
        else:
            pca_basis_tensor = torch.as_tensor(ada_residual_target_pca_basis, dtype=torch.float32)
            if pca_basis_tensor.ndim != 2:
                raise ValueError("ada_residual_target_pca_basis must have shape [K, ada_embedding_dim]")
        if self.ada_residual_target_mode == "pca_coeff":
            if pca_basis_tensor.numel() == 0:
                raise ValueError("ada_residual_target_pca_basis is required when ada_residual_target_mode == 'pca_coeff'")
            if pca_basis_tensor.shape[0] != int(embedding_dim):
                raise ValueError(
                    "For pca_coeff mode, embedding_dim is the model output coefficient count "
                    f"and must equal pca_basis rows; got embedding_dim={embedding_dim}, "
                    f"basis_rows={pca_basis_tensor.shape[0]}"
                )
            if pca_basis_tensor.shape[1] != ada_dim:
                raise ValueError(
                    "pca_basis columns must match ada_residual_target_mu dimension; "
                    f"got basis_cols={pca_basis_tensor.shape[1]}, mu_dim={ada_dim}"
                )
        self.register_buffer(
            "ada_residual_target_pca_basis",
            pca_basis_tensor,
            persistent=False,
        )
        if ada_residual_target_coeff_mean is None:
            coeff_mean_tensor = torch.empty(0, dtype=torch.float32)
        else:
            coeff_mean_tensor = torch.as_tensor(ada_residual_target_coeff_mean, dtype=torch.float32).flatten()
        if ada_residual_target_coeff_std is None:
            coeff_std_tensor = torch.empty(0, dtype=torch.float32)
        else:
            coeff_std_tensor = torch.as_tensor(ada_residual_target_coeff_std, dtype=torch.float32).flatten()
        if self.ada_residual_target_mode == "pca_coeff":
            if coeff_mean_tensor.numel() == 0:
                coeff_mean_tensor = torch.zeros(int(embedding_dim), dtype=torch.float32)
            if coeff_std_tensor.numel() == 0:
                coeff_std_tensor = torch.ones(int(embedding_dim), dtype=torch.float32)
            if coeff_mean_tensor.numel() != int(embedding_dim):
                raise ValueError(
                    "ada_residual_target_coeff_mean must have shape [embedding_dim] "
                    "when ada_residual_target_mode == 'pca_coeff'"
                )
            if coeff_std_tensor.numel() != int(embedding_dim):
                raise ValueError(
                    "ada_residual_target_coeff_std must have shape [embedding_dim] "
                    "when ada_residual_target_mode == 'pca_coeff'"
                )
            if bool((coeff_std_tensor <= 0).any()):
                raise ValueError("ada_residual_target_coeff_std must be strictly positive")
        self.register_buffer(
            "ada_residual_target_coeff_mean",
            coeff_mean_tensor,
            persistent=False,
        )
        self.register_buffer(
            "ada_residual_target_coeff_std",
            coeff_std_tensor,
            persistent=False,
        )
        self.semantic_negative_bank_mode = str(semantic_negative_bank_mode).lower()
        if self.semantic_negative_bank_mode not in {"off", "all", "sample", "hard", "hard_mixed"}:
            raise ValueError(
                "semantic_negative_bank_mode must be one of "
                "{'off', 'all', 'sample', 'hard', 'hard_mixed'}; "
                f"got {semantic_negative_bank_mode!r}"
            )
        self.semantic_negative_bank_size = max(0, int(semantic_negative_bank_size))
        self.semantic_negative_bank_topk = max(0, int(semantic_negative_bank_topk))
        self.semantic_negative_bank_start_epoch = max(0, int(semantic_negative_bank_start_epoch))
        self.semantic_negative_bank_exclude_positive_threshold = float(
            semantic_negative_bank_exclude_positive_threshold
        )
        if semantic_negative_bank is None:
            semantic_negative_bank_tensor = torch.empty((0, ada_dim if self.ada_residual_target_mode != "none" else int(embedding_dim)), dtype=torch.float32)
        else:
            semantic_negative_bank_tensor = torch.as_tensor(semantic_negative_bank, dtype=torch.float32)
            if semantic_negative_bank_tensor.ndim != 2:
                raise ValueError(
                    "semantic_negative_bank must have shape [N, D], "
                    f"got {tuple(semantic_negative_bank_tensor.shape)}"
                )
            expected_bank_dim = ada_dim if self.ada_residual_target_mode != "none" else int(embedding_dim)
            if semantic_negative_bank_tensor.shape[1] != expected_bank_dim:
                raise ValueError(
                    "semantic_negative_bank embedding dim mismatch: "
                    f"got {semantic_negative_bank_tensor.shape[1]}, expected {expected_bank_dim}"
                )
        self.register_buffer(
            "semantic_negative_bank",
            semantic_negative_bank_tensor,
            persistent=False,
        )
        self.is_t5_elf_target = self.target_type.lower() in {"t5", "t5_elf", "t5-small", "t5_small_elf"}
        self.evaluated_vectors_dir = evaluated_vectors_dir
        # Validation-epoch accumulators for full-set cosine stats.
        self._val_cosine_values = []
        self._val_residual_cosine_values = []
        self._val_pred_epoch = []
        self._val_tgt_epoch = []
        self._val_residual_pred_epoch = []
        self._val_residual_tgt_epoch = []
        self.subject_id_map = {
            str(k): int(v) for k, v in (subject_id_map or {"0": 0}).items()
        }
        self.default_subject_idx = 0
        self.brain_model_arch = str(brain_model_arch).lower()
        if self.brain_model_arch in {"brainmagick", "conv"}:
            self.brain_model = BrainModel(
                in_channels=input_dim,
                out_channels=embedding_dim,
                n_subjects=n_subjects,
                dropout=dropout,
                aggregation=aggregation,
                attention_heads=attention_heads,
                use_project_head=use_projection_head,
                norm_type=model_norm,
                conv_channels=brain_conv_channels,
                conv_layers=brain_conv_layers,
                dilation_growth=brain_conv_dilation_growth,
            )
        elif self.brain_model_arch in {"conformer", "conv_conformer", "brain2qwerty"}:
            self.brain_model = ConformerBrainModel(
                in_channels=input_dim,
                out_channels=embedding_dim,
                n_subjects=n_subjects,
                dropout=dropout,
                aggregation=aggregation,
                attention_heads=attention_heads,
                use_project_head=use_projection_head,
                norm_type=model_norm,
                conformer_dim=conformer_dim,
                conformer_layers=conformer_layers,
                conformer_downsample=conformer_downsample,
                conformer_ff_mult=conformer_ff_mult,
                conformer_conv_kernel=conformer_conv_kernel,
            )
        else:
            raise ValueError(
                "brain_model_arch must be one of {'brainmagick', 'conformer'}; "
                f"got {brain_model_arch!r}"
            )
        if self.is_t5_elf_target:
            self.t5_latent_head = nn.Linear(
                embedding_dim,
                self.t5_num_tokens * self.t5_hidden_dim,
            )
        else:
            self.t5_latent_head = nn.Identity()


        self.use_mmd = use_mmd
        self.mmd_weight = mmd_weight

        # Augmentation toggles
        self.use_easy_positive_augmentation = use_easy_positive_augmentation
        self.use_hard_negative_augmentation = use_hard_negative_augmentation
        self.num_easy_augmentations = max(0, int(num_easy_augmentations))
        self.num_hard_augmentations = max(0, int(num_hard_augmentations))
        self.easy_noise_std = easy_noise_std
        self.easy_time_jitter = easy_time_jitter
        self.easy_channel_drop_p = easy_channel_drop_p
        self.hard_noise_std = hard_noise_std
        self.hard_time_jitter = hard_time_jitter
        self.hard_channel_drop_p = hard_channel_drop_p
        self.hard_augmentation_mode = hard_augmentation_mode
        self.hard_neg_start_epoch = max(0, int(hard_neg_start_epoch))
        self.use_negative_queue = use_negative_queue
        self.negative_queue_size = max(0, int(negative_queue_size))
        # Memory bank for extra contrastive negatives from recent batches.
        # Kept as [Q, D] target embeddings and updated FIFO.
        self.register_buffer(
            "negative_queue",
            torch.empty((0, embedding_dim), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_target_negative_queue",
            torch.empty((0, embedding_dim), dtype=torch.float32),
            persistent=False,
        )

        self.cosine_loss_weight = cosine_loss_weight

        self.contrastive_loss_weight = contrastive_loss_weight
        self.variance_alignment_start_epoch = variance_alignment_start_epoch

        self.variance_alignment_var_weight = variance_alignment_var_weight
        self.variance_alignment_cov_weight = variance_alignment_cov_weight
        self.uniformity_loss_weight = uniformity_loss_weight
        self.use_attention_mask = use_attention_mask

        if loss_type == "siglip":
            self.contrastive_loss = SigLipLoss(norm_kind=self.loss_norm_kind)
        elif loss_type == "dsiglip":
            self.contrastive_loss = DSigLipLoss(
                norm_kind=self.loss_norm_kind,
                temperature=True,
                bias=True,
                identical_candidates_threshold=None,
                reduction="sum",
            )
        elif loss_type == "clip":
            self.contrastive_loss = ClipLoss(norm_kind=self.loss_norm_kind)
        self._initialize_contrastive_loss(
            temperature=contrastive_init_temperature,
            bias=contrastive_init_bias,
        )

    def _initialize_contrastive_loss(
        self,
        *,
        temperature: float | None,
        bias: float | None,
    ) -> None:
        if temperature is not None:
            temperature = float(temperature)
            if temperature <= 0.0:
                raise ValueError("--contrastive_init_temperature must be positive")
            if not hasattr(self.contrastive_loss, "temperature"):
                raise ValueError(
                    f"{type(self.contrastive_loss).__name__} has no temperature parameter"
                )
            with torch.no_grad():
                self.contrastive_loss.temperature.fill_(math.log(temperature))
        if bias is not None:
            if not hasattr(self.contrastive_loss, "bias"):
                raise ValueError(
                    f"{type(self.contrastive_loss).__name__} has no bias parameter"
                )
            with torch.no_grad():
                self.contrastive_loss.bias.fill_(float(bias))

    def on_save_checkpoint(self, checkpoint):
        if self.residual_center_mean.numel() > 0:
            checkpoint.setdefault("hyper_parameters", {})[
                "residual_center_mean"
            ] = self.residual_center_mean.detach().cpu().tolist()
        if self.ada_residual_target_mu.numel() > 0:
            hyper = checkpoint.setdefault("hyper_parameters", {})
            hyper["ada_residual_target_mu"] = self.ada_residual_target_mu.detach().cpu().tolist()
            hyper["ada_residual_component_metadata"] = dict(self.ada_residual_component_metadata)
            hyper["ada_residual_target_scale"] = self.ada_residual_target_scale
            checkpoint["ada_residual_target_mu"] = self.ada_residual_target_mu.detach().cpu()
            checkpoint["ada_residual_component_metadata"] = dict(self.ada_residual_component_metadata)
            checkpoint["ada_residual_target_scale"] = self.ada_residual_target_scale
        if self.ada_residual_target_pca_basis.numel() > 0:
            hyper = checkpoint.setdefault("hyper_parameters", {})
            checkpoint["ada_residual_target_pca_basis"] = self.ada_residual_target_pca_basis.detach().cpu()
            checkpoint["ada_residual_target_coeff_mean"] = self.ada_residual_target_coeff_mean.detach().cpu()
            checkpoint["ada_residual_target_coeff_std"] = self.ada_residual_target_coeff_std.detach().cpu()
            hyper["ada_residual_target_pca_basis"] = self.ada_residual_target_pca_basis.detach().cpu().tolist()
            hyper["ada_residual_target_coeff_mean"] = self.ada_residual_target_coeff_mean.detach().cpu().tolist()
            hyper["ada_residual_target_coeff_std"] = self.ada_residual_target_coeff_std.detach().cpu().tolist()

    def get_dynamic_loss_weights(self, epoch):
        """
        Returns dynamic weights for contrastive, cosine, and uniformity losses.
        Each loss can be scheduled as 'increase', 'decrease', or 'constant'
        over `self.schedule_learning_progression_epochs_num` epochs.
        """
        progress = min(epoch / self.schedule_learning_progression_epochs_num, 1.0)  # 0 → 1

        def schedule(weight, mode):
            if mode == "increase":
                return weight * progress
            elif mode == "decrease":
                return weight * (1 - progress)
            else:  # constant
                return weight

        contrastive_weight = schedule(self.contrastive_loss_weight, self.contrastive_schedule_mode)
        cosine_weight = schedule(self.cosine_loss_weight, self.cosine_schedule_mode)
        uniformity_weight = schedule(self.uniformity_loss_weight, self.uniformity_schedule_mode)

        return contrastive_weight, cosine_weight, uniformity_weight

    def _subject_tensor_from_infos(self, infos, device: torch.device, batch_size: int) -> torch.Tensor:
        if not infos:
            return torch.full((batch_size,), self.default_subject_idx, device=device, dtype=torch.long)

        subject_ids = []
        for info in infos:
            if not isinstance(info, dict):
                subject_ids.append(self.default_subject_idx)
                continue
            subject_key = str(info.get("subject", self.default_subject_idx))
            subject_ids.append(self.subject_id_map.get(subject_key, self.default_subject_idx))
        return torch.tensor(subject_ids, device=device, dtype=torch.long)

    @staticmethod
    def _auxiliary_mask_from_infos(infos, device: torch.device, batch_size: int) -> torch.Tensor:
        if not infos:
            return torch.zeros(batch_size, dtype=torch.bool, device=device)
        values = []
        for info in infos:
            if isinstance(info, dict):
                values.append(bool(info.get("is_auxiliary", False)))
            else:
                values.append(False)
        if len(values) != batch_size:
            values = [False] * batch_size
        return torch.tensor(values, dtype=torch.bool, device=device)

    def _encode_brain(self, x: torch.Tensor, seg_lengths, subjects: torch.Tensor):
        return self.brain_model(
            x,
            subjects=subjects,
            functional=False,
            segments_length=seg_lengths,
        )

    def _t5_mask_from_infos(self, infos, device: torch.device, batch_size: int) -> torch.Tensor:
        if infos is None:
            return torch.ones(
                (batch_size, self.t5_num_tokens),
                dtype=torch.float32,
                device=device,
            )
        masks = []
        for info in infos:
            if isinstance(info, dict) and "t5_attention_mask" in info:
                mask = info["t5_attention_mask"]
                if not torch.is_tensor(mask):
                    mask = torch.tensor(mask, dtype=torch.float32)
                masks.append(mask.float())
            else:
                masks.append(torch.ones(self.t5_num_tokens, dtype=torch.float32))
        return torch.stack(masks, dim=0).to(device=device, dtype=torch.float32)

    @staticmethod
    def _masked_t5_mse(pred_t5_latents: torch.Tensor, target_t5_latents: torch.Tensor, t5_attention_mask: torch.Tensor) -> torch.Tensor:
        mse = ((pred_t5_latents - target_t5_latents) ** 2).mean(dim=-1)
        return (mse * t5_attention_mask).sum() / t5_attention_mask.sum().clamp_min(1.0)

    @staticmethod
    def _masked_t5_token_cosine(pred_t5_latents: torch.Tensor, target_t5_latents: torch.Tensor, t5_attention_mask: torch.Tensor) -> torch.Tensor:
        cosine = F.cosine_similarity(pred_t5_latents, target_t5_latents, dim=-1)
        valid = t5_attention_mask > 0
        if valid.any():
            return cosine[valid].mean()
        return cosine.mean()

    def _enqueue_fifo(self, buffer_name: str, target_embeds: torch.Tensor):
        """Append current target embeddings to a FIFO negative queue."""
        if not self.use_negative_queue or self.negative_queue_size <= 0:
            return
        if target_embeds.ndim != 2:
            return
        with torch.no_grad():
            new_items = target_embeds.detach()
            old_queue = getattr(self, buffer_name)
            if old_queue.numel() == 0:
                updated = new_items
            else:
                old_items = old_queue.to(device=new_items.device, dtype=new_items.dtype)
                updated = torch.cat([old_items, new_items], dim=0)
            if updated.shape[0] > self.negative_queue_size:
                updated = updated[-self.negative_queue_size:]
            setattr(self, buffer_name, updated)

    def _enqueue_negative_targets(self, target_embeds: torch.Tensor):
        self._enqueue_fifo("negative_queue", target_embeds)

    def _enqueue_residual_target_negatives(self, target_embeds: torch.Tensor):
        self._enqueue_fifo("residual_target_negative_queue", target_embeds)

    def _prepare_target_spaces(
        self,
        raw_targets: torch.Tensor,
        model_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ada_residual_target_mode == "none":
            target_ada = F.normalize(raw_targets, dim=-1)
            return raw_targets, target_ada, model_output, model_output

        if self.ada_residual_target_mu.numel() != raw_targets.shape[-1]:
            raise RuntimeError(
                "ada_residual_target_mu is not initialized for residual-target training"
            )
        mu = self.ada_residual_target_mu.to(
            device=raw_targets.device,
            dtype=raw_targets.dtype,
        ).reshape(1, -1)
        target_ada = F.normalize(raw_targets, dim=-1)
        raw_residual = target_ada - mu
        if self.ada_residual_target_mode == "mean_only":
            scale = float(self.ada_residual_target_scale)
            target_residual = raw_residual * scale
            pred_residual = model_output
            pred_residual_raw = self._decode_ada_residual_model_space(pred_residual)
            pred_ada = F.normalize(mu.to(dtype=model_output.dtype) + pred_residual_raw, dim=-1)
            return target_residual, target_ada, pred_residual, pred_ada

        if self.ada_residual_target_mode == "pca_coeff":
            basis = self.ada_residual_target_pca_basis.to(
                device=raw_targets.device,
                dtype=raw_targets.dtype,
            )
            coeff_mean = self.ada_residual_target_coeff_mean.to(
                device=raw_targets.device,
                dtype=raw_targets.dtype,
            ).reshape(1, -1)
            coeff_std = self.ada_residual_target_coeff_std.to(
                device=raw_targets.device,
                dtype=raw_targets.dtype,
            ).reshape(1, -1)
            target_coeff = raw_residual @ basis.T
            target_residual = (target_coeff - coeff_mean) / coeff_std
            pred_residual = model_output
            pred_residual_raw = self._decode_ada_residual_model_space(pred_residual)
            pred_ada = F.normalize(mu.to(dtype=model_output.dtype) + pred_residual_raw, dim=-1)
            return target_residual, target_ada, pred_residual, pred_ada

        raise RuntimeError(f"Unsupported ada_residual_target_mode={self.ada_residual_target_mode!r}")

    def _decode_ada_residual_model_space(self, residual_model_space: torch.Tensor) -> torch.Tensor:
        if self.ada_residual_target_mode == "mean_only":
            return residual_model_space / float(self.ada_residual_target_scale)
        if self.ada_residual_target_mode == "pca_coeff":
            basis = self.ada_residual_target_pca_basis.to(
                device=residual_model_space.device,
                dtype=residual_model_space.dtype,
            )
            coeff_mean = self.ada_residual_target_coeff_mean.to(
                device=residual_model_space.device,
                dtype=residual_model_space.dtype,
            ).reshape(1, -1)
            coeff_std = self.ada_residual_target_coeff_std.to(
                device=residual_model_space.device,
                dtype=residual_model_space.dtype,
            ).reshape(1, -1)
            coeff = residual_model_space * coeff_std + coeff_mean
            return coeff @ basis
        return residual_model_space

    def _raw_targets_to_ada_residual_space(self, raw_targets: torch.Tensor) -> torch.Tensor:
        if self.ada_residual_target_mode == "none":
            return raw_targets
        mu = self.ada_residual_target_mu.to(
            device=raw_targets.device,
            dtype=raw_targets.dtype,
        ).reshape(1, -1)
        raw_residual = F.normalize(raw_targets, dim=-1) - mu
        if self.ada_residual_target_mode == "mean_only":
            return raw_residual * float(self.ada_residual_target_scale)
        if self.ada_residual_target_mode == "pca_coeff":
            basis = self.ada_residual_target_pca_basis.to(
                device=raw_targets.device,
                dtype=raw_targets.dtype,
            )
            coeff_mean = self.ada_residual_target_coeff_mean.to(
                device=raw_targets.device,
                dtype=raw_targets.dtype,
            ).reshape(1, -1)
            coeff_std = self.ada_residual_target_coeff_std.to(
                device=raw_targets.device,
                dtype=raw_targets.dtype,
            ).reshape(1, -1)
            return ((raw_residual @ basis.T) - coeff_mean) / coeff_std
        raise RuntimeError(f"Unsupported ada_residual_target_mode={self.ada_residual_target_mode!r}")

    def _semantic_bank_to_target_space(self, raw_bank: torch.Tensor) -> torch.Tensor:
        if self.ada_residual_target_mode != "none":
            return F.normalize(raw_bank, dim=-1)
        return raw_bank

    def _candidate_subset_without_exact_positives(
        self,
        anchors: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        threshold = self.semantic_negative_bank_exclude_positive_threshold
        if threshold <= 0.0 or candidates.shape[0] == 0 or anchors.shape[0] == 0:
            return candidates
        anchor_norm = F.normalize(anchors.detach().float(), dim=-1)
        candidate_norm = F.normalize(
            self._semantic_bank_to_target_space(candidates).detach().float(),
            dim=-1,
        )
        max_sim = (candidate_norm @ anchor_norm.T).max(dim=1).values
        keep = max_sim < threshold
        if bool(keep.any().item()):
            return candidates[keep]
        return candidates[:0]

    def _select_semantic_bank_negatives(
        self,
        anchors: torch.Tensor,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        if (
            self.semantic_negative_bank_mode == "off"
            or self.semantic_negative_bank.numel() == 0
            or anchors.shape[0] == 0
            or self.current_epoch < self.semantic_negative_bank_start_epoch
        ):
            return None, {}

        bank = self.semantic_negative_bank.to(device=anchors.device, dtype=anchors.dtype)
        mode = self.semantic_negative_bank_mode
        n_bank = bank.shape[0]
        stats: dict[str, torch.Tensor] = {}

        if mode == "all":
            selected = bank
        elif mode == "sample":
            sample_size = self.semantic_negative_bank_size or min(n_bank, max(anchors.shape[0], 1) * max(self.semantic_negative_bank_topk, 1))
            sample_size = min(n_bank, sample_size)
            selected = bank[torch.randperm(n_bank, device=bank.device)[:sample_size]]
        else:
            anchor_norm = F.normalize(anchors.detach().float(), dim=-1)
            bank_targets = self._semantic_bank_to_target_space(bank)
            bank_norm = F.normalize(bank_targets.detach().float(), dim=-1)
            sims = anchor_norm @ bank_norm.T
            threshold = self.semantic_negative_bank_exclude_positive_threshold
            if threshold > 0.0:
                sims = sims.masked_fill(sims >= threshold, -float("inf"))
            finite = torch.isfinite(sims)
            if bool(finite.any().item()):
                finite_values = sims[finite]
                stats["semantic_negative_bank_max_sim"] = finite_values.max()
                stats["semantic_negative_bank_mean_sim"] = finite_values.mean()
            topk = self.semantic_negative_bank_topk
            if topk <= 0:
                topk = max(1, (self.semantic_negative_bank_size or anchors.shape[0]) // max(anchors.shape[0], 1))
            topk = min(int(topk), n_bank)
            top_values, top_indices = torch.topk(sims, k=topk, dim=1)
            valid_indices = top_indices[torch.isfinite(top_values)]
            if valid_indices.numel() == 0:
                selected = bank[:0]
            else:
                unique_indices = torch.unique(valid_indices)
                if self.semantic_negative_bank_size > 0 and unique_indices.numel() > self.semantic_negative_bank_size:
                    per_candidate_score = sims[:, unique_indices].max(dim=0).values
                    keep = torch.topk(per_candidate_score, k=self.semantic_negative_bank_size).indices
                    unique_indices = unique_indices[keep]
                selected = bank[unique_indices]
            if mode == "hard_mixed" and self.semantic_negative_bank_size > selected.shape[0]:
                n_random = min(n_bank, self.semantic_negative_bank_size - selected.shape[0])
                if n_random > 0:
                    random_items = bank[torch.randperm(n_bank, device=bank.device)[:n_random]]
                    selected = torch.cat([selected, random_items], dim=0)

        selected = self._candidate_subset_without_exact_positives(anchors, selected)
        if selected.shape[0] == 0:
            return None, stats
        stats["semantic_negative_bank_count"] = torch.tensor(
            float(selected.shape[0]),
            device=anchors.device,
        )
        return selected, stats

    @staticmethod
    def _retrieval_metrics(predicted: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        pred = F.normalize(predicted.float(), dim=-1)
        tgt = F.normalize(targets.float(), dim=-1)
        sim = pred @ tgt.T
        n = sim.shape[0]
        if n == 0:
            nan = torch.tensor(float("nan"), device=sim.device)
            return {
                "cosine": nan,
                "top1": nan,
                "top5": nan,
                "top10": nan,
                "mean_rank": nan,
                "ndcg": nan,
                "nearest_wrong_margin": nan,
                "nearest_wrong_beats_true_fraction": nan,
            }
        true = torch.arange(n, device=sim.device)
        diag = sim[true, true]
        ranks = torch.argsort(sim, dim=1, descending=True)
        true_rank = (ranks == true[:, None]).nonzero(as_tuple=False)[:, 1] + 1
        top1 = (true_rank <= 1).float().mean()
        top5 = (true_rank <= min(5, n)).float().mean()
        top10 = (true_rank <= min(10, n)).float().mean()
        ndcg = (1.0 / torch.log2(true_rank.float() + 1.0)).mean()
        if n > 1:
            masked = sim.masked_fill(torch.eye(n, dtype=torch.bool, device=sim.device), -float("inf"))
            nearest_wrong = masked.max(dim=1).values
            margin = diag - nearest_wrong
            beats = (nearest_wrong > diag).float().mean()
        else:
            margin = torch.tensor(float("nan"), device=sim.device)
            beats = torch.tensor(0.0, device=sim.device)
        return {
            "cosine": diag.mean(),
            "top1": top1,
            "top5": top5,
            "top10": top10,
            "mean_rank": true_rank.float().mean(),
            "ndcg": ndcg,
            "nearest_wrong_margin": margin.mean(),
            "nearest_wrong_beats_true_fraction": beats,
        }

    @staticmethod
    def _retrieval_random_baselines(n: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        n = int(n)
        if n <= 0:
            nan = torch.tensor(float("nan"), device=device)
            return {
                "top1": nan,
                "top3": nan,
                "top5": nan,
                "top10": nan,
                "mean_rank": nan,
                "ndcg": nan,
            }

        ranks = torch.arange(1, n + 1, device=device, dtype=torch.float32)
        return {
            "top1": torch.tensor(min(1, n) / n, device=device, dtype=torch.float32),
            "top3": torch.tensor(min(3, n) / n, device=device, dtype=torch.float32),
            "top5": torch.tensor(min(5, n) / n, device=device, dtype=torch.float32),
            "top10": torch.tensor(min(10, n) / n, device=device, dtype=torch.float32),
            "mean_rank": torch.tensor((n + 1) / 2.0, device=device, dtype=torch.float32),
            "ndcg": (1.0 / torch.log2(ranks + 1.0)).mean(),
        }

    def _log_retrieval_metrics(
        self,
        prefix: str,
        predicted: torch.Tensor,
        targets: torch.Tensor,
        *,
        prog_bar: bool = False,
    ) -> None:
        metrics = self._retrieval_metrics(predicted, targets)
        for name, value in metrics.items():
            self.log(
                f"{prefix}_{name}",
                value.detach(),
                prog_bar=prog_bar and name in {"top5", "ndcg"},
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )
            slash_name = {
                "nearest_wrong_margin": "nearest_wrong/margin",
                "nearest_wrong_beats_true_fraction": "nearest_wrong/beats_true_fraction",
            }.get(name, name)
            self.log(
                f"{prefix}/{slash_name}",
                value.detach(),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

    def _log_retrieval_random_baselines(self, prefix: str, n: int) -> None:
        metrics = self._retrieval_random_baselines(n)
        self.log(f"{prefix}_n_rows", float(n), prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        for name, value in metrics.items():
            self.log(
                f"{prefix}_random_{name}",
                value.detach(),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )
            self.log(
                f"{prefix}/random/{name}",
                value.detach(),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

    def _log_pca_coeff_diagnostics(
        self,
        prefix: str,
        predicted: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        if self.ada_residual_target_mode != "pca_coeff":
            return
        pred = predicted.detach().float()
        tgt = targets.detach().float()
        if pred.ndim != 2 or tgt.ndim != 2 or pred.shape != tgt.shape or pred.shape[0] < 2:
            return

        pred_centered = pred - pred.mean(dim=0, keepdim=True)
        tgt_centered = tgt - tgt.mean(dim=0, keepdim=True)
        denom = pred_centered.pow(2).sum(dim=0).sqrt() * tgt_centered.pow(2).sum(dim=0).sqrt()
        corr = (pred_centered * tgt_centered).sum(dim=0) / denom.clamp_min(1e-8)
        corr = corr[torch.isfinite(corr)]
        if corr.numel() == 0:
            return

        ss_res = (pred - tgt).pow(2).sum(dim=0)
        ss_tot = tgt_centered.pow(2).sum(dim=0).clamp_min(1e-8)
        r2 = 1.0 - (ss_res / ss_tot)
        mse = (pred - tgt).pow(2).mean(dim=0)

        self.log(f"{prefix}_pca_coeff_corr_mean", corr.mean(), on_step=False, on_epoch=True, sync_dist=False)
        self.log(f"{prefix}_pca_coeff_corr_max", corr.max(), on_step=False, on_epoch=True, sync_dist=False)
        self.log(
            f"{prefix}_pca_coeff_corr_pos_frac",
            (corr > 0).float().mean(),
            on_step=False,
            on_epoch=True,
            sync_dist=False,
        )
        self.log(f"{prefix}_pca_coeff_r2_mean", r2.mean(), on_step=False, on_epoch=True, sync_dist=False)
        for k in (4, 8, 16, 32):
            if pred.shape[1] >= k:
                self.log(
                    f"{prefix}_pca_coeff_corr_top{k}_mean",
                    corr[:k].mean(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )
                self.log(
                    f"{prefix}_pca_coeff_r2_top{k}_mean",
                    r2[:k].mean(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )
                self.log(
                    f"{prefix}_pca_coeff_mse_top{k}_mean",
                    mse[:k].mean(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )

    def forward(self, batch, split):

        x = batch[0] # (batch, channels, length)
        y = batch[1] # (batch, semantic_vector_dim)
        raw_sentence_embeds = y

        infos = batch[2] if len(batch) > 2 else None
        subjects = self._subject_tensor_from_infos(infos, x.device, x.shape[0])
        auxiliary_mask = self._auxiliary_mask_from_infos(infos, x.device, x.shape[0])
        if split == "train" and auxiliary_mask.numel() > 0:
            self.log(
                f"{split}_auxiliary_fraction",
                auxiliary_mask.float().mean(),
                prog_bar=False,
                on_step=True,
                on_epoch=True,
            )
        # Optionally pass an attention mask to the transformer via segments_length
        seg_lengths = None
        if infos is not None and self.use_attention_mask:
            seg_lengths = [item['segment_length'] for item in infos if isinstance(item, dict) and 'segment_length' in item]
            if len(seg_lengths) != x.shape[0]:
                seg_lengths = None
        model_output = self._encode_brain(x, seg_lengths, subjects)
        if self.is_t5_elf_target:
            pred_t5_latents = self.t5_latent_head(model_output).view(
                model_output.shape[0],
                self.t5_num_tokens,
                self.t5_hidden_dim,
            )
            t5_attention_mask = self._t5_mask_from_infos(
                infos,
                pred_t5_latents.device,
                pred_t5_latents.shape[0],
            )
            loss = self._masked_t5_mse(pred_t5_latents, y, t5_attention_mask)
            token_cosine = self._masked_t5_token_cosine(pred_t5_latents, y, t5_attention_mask)
            self.log(f"{split}_loss", loss, prog_bar=True)
            self.log(f"{split}_t5_masked_mse", loss, prog_bar=True)
            self.log(f"{split}_t5_token_cosine", token_cosine, prog_bar=True)
            return pred_t5_latents, y, loss, pred_t5_latents

        # Optional augmented views
        easy_outputs = []
        if split == "train" and self.use_easy_positive_augmentation and self.num_easy_augmentations > 0:
            for _ in range(self.num_easy_augmentations):
                x_easy = apply_easy_augmentation(
                    x,
                    noise_std=self.easy_noise_std,
                    time_jitter=self.easy_time_jitter,
                    channel_drop_p=self.easy_channel_drop_p,
            )
                easy_outputs.append(self._encode_brain(x_easy, seg_lengths, subjects))

        hard_candidates = []
        if (
            split == "train"
            and self.use_hard_negative_augmentation
            and self.num_hard_augmentations > 0
            and self.current_epoch >= self.hard_neg_start_epoch
        ):
            for _ in range(self.num_hard_augmentations):
                x_hard = apply_hard_augmentation(
                    x,
                    noise_std=self.hard_noise_std,
                    time_jitter=self.hard_time_jitter,
                    channel_drop_p=self.hard_channel_drop_p,
                    mode=self.hard_augmentation_mode,
                )
                with torch.no_grad():
                    hard_embeds = self._encode_brain(x_hard, seg_lengths, subjects)
                    if self.ada_residual_target_mode != "none":
                        _, _, _, hard_pred_ada = self._prepare_target_spaces(
                            raw_sentence_embeds,
                            hard_embeds,
                        )
                        hard_embeds = hard_pred_ada
                hard_candidates.append(hard_embeds.detach())

        target_residual_full, target_ada, pred_residual_full, pred_ada = self._prepare_target_spaces(
            raw_sentence_embeds,
            model_output,
        )
        sentence_embeds = target_ada if self.ada_residual_target_mode != "none" else raw_sentence_embeds
        y_hat_pre_norm = pred_residual_full if self.ada_residual_target_mode != "none" else model_output
        y_hat = pred_ada if self.ada_residual_target_mode != "none" else (
            F.normalize(y_hat_pre_norm, p=2, dim=-1) if self.normalize_embeddings else y_hat_pre_norm
        )
        easy_y_hat = []
        if len(easy_outputs) > 0:
            for easy_pre in easy_outputs:
                if self.ada_residual_target_mode != "none":
                    _, _, _, easy_pred_ada = self._prepare_target_spaces(
                        raw_sentence_embeds,
                        easy_pre,
                    )
                    easy_y_hat.append(easy_pred_ada)
                else:
                    easy_y_hat.append(F.normalize(easy_pre, p=2, dim=-1) if self.normalize_embeddings else easy_pre)

        if self.use_dynamic_loss_weights:
            contrastive_loss_weight, cosine_loss_weight, uniformity_loss_weight = \
                self.get_dynamic_loss_weights(self.current_epoch)
        else:
            contrastive_loss_weight = self.contrastive_loss_weight
            cosine_loss_weight = self.cosine_loss_weight
            uniformity_loss_weight = self.uniformity_loss_weight

        use_direct_aux_mode = (
            split == "train"
            and self.auxiliary_loss_mode == "direct"
            and bool(auxiliary_mask.any().item())
        )
        contrastive_row_mask = ~auxiliary_mask if use_direct_aux_mode else torch.ones_like(auxiliary_mask, dtype=torch.bool)

        # Build candidate pool (ground truth + optional hard negatives).
        # In direct aux mode, aux rows use pairwise alignment losses only and
        # are removed from the contrastive estimate/candidate matrix to avoid
        # nested short segments becoming false negatives for main sentences.
        contrastive_sentence_embeds = sentence_embeds[contrastive_row_mask]
        contrastive_y_hat = y_hat[contrastive_row_mask]
        contrastive_easy_y_hat = [view[contrastive_row_mask] for view in easy_y_hat]
        candidate_embeds = [contrastive_sentence_embeds]
        semantic_bank_raw_negatives, semantic_bank_stats = self._select_semantic_bank_negatives(
            contrastive_sentence_embeds
        )
        # Add memory-bank negatives only in training to avoid val/test leakage.
        if split == "train" and self.use_negative_queue and self.negative_queue.shape[0] > 0:
            queue_items = self.negative_queue.to(
                device=contrastive_sentence_embeds.device,
                dtype=contrastive_sentence_embeds.dtype,
            )
            candidate_embeds.append(queue_items)
        if semantic_bank_raw_negatives is not None:
            candidate_embeds.append(self._semantic_bank_to_target_space(semantic_bank_raw_negatives))
        if len(hard_candidates) > 0:
            candidate_embeds.append(
                torch.cat([item[contrastive_row_mask] for item in hard_candidates], dim=0)
            )
        candidates = torch.cat(candidate_embeds, dim=0) if contrastive_y_hat.shape[0] > 0 else None

        # same_key_mask for DSigLip: extend with False columns for extra negatives
        same_key_mask = None
        contrastive_infos = None
        if infos is not None:
            keep = contrastive_row_mask.detach().cpu().tolist()
            contrastive_infos = [info for info, should_keep in zip(infos, keep) if should_keep]
        if isinstance(self.contrastive_loss, DSigLipLoss) and candidates is not None:
            infos = batch[2] if len(batch) > 2 else None
            if contrastive_infos is not None:
                base_mask = DSigLipLoss.build_same_key_mask_from_infos(
                    [label['sentence'] for label in contrastive_infos], device=y_hat.device
                )
                if candidates.shape[0] > base_mask.shape[1]:
                    pad_cols = candidates.shape[0] - base_mask.shape[1]
                    pad = torch.zeros((base_mask.shape[0], pad_cols), dtype=torch.bool, device=y_hat.device)
                    same_key_mask = torch.cat([base_mask, pad], dim=1)
                else:
                    same_key_mask = base_mask

        # Calculate contrastive loss for clean (and optional easy) views
        contrastive_terms = []
        if candidates is not None and contrastive_y_hat.shape[0] > 0:
            if isinstance(self.contrastive_loss, DSigLipLoss):
                contrastive_terms.append(self.contrastive_loss(contrastive_y_hat, candidates, same_key_mask=same_key_mask))
                for easy_view in contrastive_easy_y_hat:
                    contrastive_terms.append(self.contrastive_loss(easy_view, candidates, same_key_mask=same_key_mask))
            else:
                contrastive_terms.append(self.contrastive_loss(contrastive_y_hat, candidates))
                for easy_view in contrastive_easy_y_hat:
                    contrastive_terms.append(self.contrastive_loss(easy_view, candidates))

        contrastive = (
            torch.stack(contrastive_terms).mean()
            if contrastive_terms
            else y_hat_pre_norm.new_tensor(0.0)
        )

        loss = contrastive_loss_weight * contrastive
        self.log(f"{split}_contrastive_loss", contrastive, prog_bar=True)
        for stat_name, stat_value in semantic_bank_stats.items():
            self.log(
                f"{split}_{stat_name}",
                stat_value,
                prog_bar=(stat_name == "semantic_negative_bank_count"),
                on_step=True,
                on_epoch=True,
            )
        if contrastive_y_hat.shape[0] > 1 and contrastive_sentence_embeds.shape[0] == contrastive_y_hat.shape[0]:
            with torch.no_grad():
                base_sim = self.contrastive_loss._compute_similarity(
                    contrastive_y_hat.detach().float(),
                    contrastive_sentence_embeds.detach().float(),
                    norm=self.loss_norm_kind,
                )
                diag_sim = torch.diagonal(base_sim)
                eye = torch.eye(base_sim.shape[0], dtype=torch.bool, device=base_sim.device)
                offdiag_sim = base_sim.masked_select(~eye)
                batch_top1 = (
                    base_sim.argmax(dim=1)
                    == torch.arange(base_sim.shape[0], device=base_sim.device)
                ).float().mean()
                self.log(f"{split}_contrastive_diag_sim", diag_sim.mean(), on_step=False, on_epoch=True)
                self.log(f"{split}_contrastive_offdiag_sim", offdiag_sim.mean(), on_step=False, on_epoch=True)
                self.log(
                    f"{split}_contrastive_margin_sim",
                    diag_sim.mean() - offdiag_sim.mean(),
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                )
                self.log(
                    f"{split}_contrastive_batch_top1",
                    batch_top1,
                    prog_bar=True,
                    on_step=False,
                    on_epoch=True,
                )
        if hasattr(self.contrastive_loss, "temperature"):
            self.log(
                f"{split}_contrastive_temperature",
                self.contrastive_loss.temperature.exp().detach(),
                on_step=False,
                on_epoch=True,
            )
        if hasattr(self.contrastive_loss, "bias"):
            self.log(
                f"{split}_contrastive_bias",
                self.contrastive_loss.bias.detach(),
                on_step=False,
                on_epoch=True,
            )
        # Calculate VicReg loss if enabled
        if self.use_vicreg:
            vicreg_total_loss, components = vicreg_loss(
                y_hat_pre_norm,
                target_residual_full if self.ada_residual_target_mode != "none" else sentence_embeds,
                sim_coeff=self.vicreg_sim_coeff,
                std_coeff=self.vicreg_std_coeff,
                cov_coeff=self.vicreg_cov_coeff
            )

            loss += self.vicreg_weight * vicreg_total_loss
            self.log(f"{split}_vicreg_loss", vicreg_total_loss, prog_bar=True)

        # Calculate MMD loss if enabled
        if self.use_mmd:
            mmd = mmd_loss(
                y_hat_pre_norm,
                target_residual_full if self.ada_residual_target_mode != "none" else sentence_embeds,
            )
            loss += self.mmd_weight * mmd
            self.log(f"{split}_mmd_loss", mmd, prog_bar=True)

        # Calculate norm loss if norm_loss_weight > 0 and current_epoch >= norm_loss_start_epoch
        if self.norm_loss_weight > 0.0 and self.current_epoch >= self.norm_loss_start_epoch:
            norm_target = target_residual_full if self.ada_residual_target_mode != "none" else sentence_embeds
            norm_loss = ((y_hat_pre_norm.norm(dim=-1) - norm_target.norm(dim=-1)) ** 2).mean()
            loss += self.norm_loss_weight * norm_loss
            self.log(f"{split}_norm_loss", norm_loss, prog_bar=True)

        # Calculate alignment loss (cosine alignment via MSE on normalized vectors)
        if self.alignment_loss_weight > 0.0:
            alignment_target = target_residual_full if self.ada_residual_target_mode != "none" else sentence_embeds
            alignment_loss_value = ((F.normalize(y_hat_pre_norm, dim=-1) - F.normalize(alignment_target, dim=-1)) ** 2).mean()
            loss += self.alignment_loss_weight * alignment_loss_value
            self.log(f"{split}_alignment_loss", alignment_loss_value, prog_bar=True)
        if cosine_loss_weight > 0.0:
            cosine_sim = F.cosine_similarity(
                F.normalize(y_hat, dim=-1),
                F.normalize(sentence_embeds, dim=-1),
                dim=-1
            )
            cosine_loss_value = 1 - cosine_sim.mean()
            loss += cosine_loss_weight * cosine_loss_value
            self.log(f"{split}_cosine_loss", cosine_loss_value, prog_bar=True)
            self.log(f"{split}_cosine_std", cosine_sim.std(), prog_bar=True)
            self.log(f"{split}_cosine_min", cosine_sim.min(), prog_bar=True)
        if self.ada_residual_target_mode != "none":
            residual_norm = pred_residual_full.norm(dim=-1)
            true_residual_norm = target_residual_full.norm(dim=-1).clamp_min(1e-8)
            log_train_step = split == "train"
            self.log(
                f"{split}_residual_norm_mean",
                residual_norm.mean(),
                prog_bar=False,
                on_step=log_train_step,
                on_epoch=True,
            )
            self.log(
                f"{split}_residual_norm_ratio_to_true",
                (residual_norm / true_residual_norm).mean(),
                prog_bar=False,
                on_step=log_train_step,
                on_epoch=True,
            )
            pred_residual_raw = self._decode_ada_residual_model_space(pred_residual_full)
            target_residual_raw = self._decode_ada_residual_model_space(target_residual_full)
            raw_residual_norm = pred_residual_raw.norm(dim=-1)
            true_raw_residual_norm = target_residual_raw.norm(dim=-1).clamp_min(1e-8)
            self.log(
                f"{split}_raw_residual_norm_mean",
                raw_residual_norm.mean(),
                prog_bar=False,
                on_step=log_train_step,
                on_epoch=True,
            )
            self.log(
                f"{split}_true_raw_residual_norm_mean",
                true_raw_residual_norm.mean(),
                prog_bar=False,
                on_step=log_train_step,
                on_epoch=True,
            )
            residual_cosine_sim = F.cosine_similarity(
                pred_residual_full,
                target_residual_full,
                dim=-1,
            )
            self.log(
                f"{split}_residual_target_cosine_mean",
                residual_cosine_sim.mean(),
                prog_bar=True,
                on_step=log_train_step,
                on_epoch=True,
            )
            if self.residual_target_cosine_loss_weight > 0.0:
                residual_target_cosine_loss = 1 - residual_cosine_sim.mean()
                loss += self.residual_target_cosine_loss_weight * residual_target_cosine_loss
                self.log(
                    f"{split}_residual_target_cosine_loss",
                    residual_target_cosine_loss,
                    prog_bar=True,
                    on_step=log_train_step,
                    on_epoch=True,
                )
            if self.residual_target_mse_loss_weight > 0.0:
                residual_target_mse = F.mse_loss(pred_residual_full, target_residual_full)
                loss += self.residual_target_mse_loss_weight * residual_target_mse
                self.log(
                    f"{split}_residual_target_mse_loss",
                    residual_target_mse,
                    prog_bar=True,
                    on_step=log_train_step,
                    on_epoch=True,
                )
            if self.residual_target_contrastive_loss_weight > 0.0:
                residual_target_y_hat = pred_residual_full[contrastive_row_mask]
                residual_target_base_candidates = target_residual_full[contrastive_row_mask]
                residual_target_candidate_parts = [residual_target_base_candidates]
                if (
                    split == "train"
                    and self.use_negative_queue
                    and self.residual_target_negative_queue.shape[0] > 0
                ):
                    queue_items = self.residual_target_negative_queue.to(
                        device=target_residual_full.device,
                        dtype=target_residual_full.dtype,
                    )
                    residual_target_candidate_parts.append(queue_items)
                if semantic_bank_raw_negatives is not None:
                    residual_target_candidate_parts.append(
                        self._raw_targets_to_ada_residual_space(semantic_bank_raw_negatives)
                    )
                residual_target_candidates = torch.cat(residual_target_candidate_parts, dim=0)
                if residual_target_y_hat.shape[0] > 0:
                    residual_target_same_key_mask = None
                    if same_key_mask is not None:
                        residual_target_same_key_mask = same_key_mask[
                            :, : residual_target_base_candidates.shape[0]
                        ]
                        if residual_target_candidates.shape[0] > residual_target_same_key_mask.shape[1]:
                            pad_cols = (
                                residual_target_candidates.shape[0]
                                - residual_target_same_key_mask.shape[1]
                            )
                            pad = torch.zeros(
                                (residual_target_same_key_mask.shape[0], pad_cols),
                                dtype=torch.bool,
                                device=residual_target_same_key_mask.device,
                            )
                            residual_target_same_key_mask = torch.cat(
                                [residual_target_same_key_mask, pad],
                                dim=1,
                            )
                    if isinstance(self.contrastive_loss, DSigLipLoss):
                        residual_target_contrastive = self.contrastive_loss(
                            residual_target_y_hat,
                            residual_target_candidates,
                            same_key_mask=residual_target_same_key_mask,
                        )
                    else:
                        residual_target_contrastive = self.contrastive_loss(
                            residual_target_y_hat,
                            residual_target_candidates,
                        )
                else:
                    residual_target_contrastive = y_hat_pre_norm.new_tensor(0.0)
                loss += self.residual_target_contrastive_loss_weight * residual_target_contrastive
                self.log(
                    f"{split}_residual_target_contrastive_loss",
                    residual_target_contrastive,
                    prog_bar=True,
                    on_step=log_train_step,
                    on_epoch=True,
                )
                if residual_target_y_hat.shape[0] > 1:
                    with torch.no_grad():
                        residual_target_sim = self.contrastive_loss._compute_similarity(
                            residual_target_y_hat.detach().float(),
                            residual_target_base_candidates.detach().float(),
                            norm=self.loss_norm_kind,
                        )
                        residual_target_diag = torch.diagonal(residual_target_sim)
                        residual_target_eye = torch.eye(
                            residual_target_sim.shape[0],
                            dtype=torch.bool,
                            device=residual_target_sim.device,
                        )
                        residual_target_offdiag = residual_target_sim.masked_select(~residual_target_eye)
                        residual_target_batch_top1 = (
                            residual_target_sim.argmax(dim=1)
                            == torch.arange(residual_target_sim.shape[0], device=residual_target_sim.device)
                        ).float().mean()
                        self.log(
                            f"{split}_residual_target_contrastive_margin_sim",
                            residual_target_diag.mean() - residual_target_offdiag.mean(),
                            prog_bar=True,
                            on_step=False,
                            on_epoch=True,
                        )
                        self.log(
                            f"{split}_residual_target_contrastive_batch_top1",
                            residual_target_batch_top1,
                            prog_bar=True,
                            on_step=False,
                            on_epoch=True,
                        )
        pred_residual = None
        target_residual = None
        if self.residual_cosine_loss_weight > 0.0 or self.residual_contrastive_loss_weight > 0.0:
            if self.residual_center_mean.numel() != y_hat_pre_norm.shape[-1]:
                raise RuntimeError(
                    "residual_center_mean is not initialized for residual-space losses"
                )
            center_mean = self.residual_center_mean.to(
                device=y_hat_pre_norm.device,
                dtype=y_hat_pre_norm.dtype,
            ).reshape(1, -1)
            pred_residual = F.normalize(
                F.normalize(y_hat_pre_norm, dim=-1) - center_mean,
                dim=-1,
            )
            target_residual = F.normalize(
                F.normalize(sentence_embeds, dim=-1) - center_mean,
                dim=-1,
            )
        if self.residual_contrastive_loss_weight > 0.0:
            residual_y_hat = pred_residual[contrastive_row_mask]
            residual_base_candidates = target_residual[contrastive_row_mask]
            residual_candidate_parts = [residual_base_candidates]
            if split == "train" and self.use_negative_queue and self.negative_queue.shape[0] > 0:
                queue_items = self.negative_queue.to(
                    device=target_residual.device,
                    dtype=target_residual.dtype,
                )
                queue_residual = F.normalize(
                    F.normalize(queue_items, dim=-1) - center_mean,
                    dim=-1,
                )
                residual_candidate_parts.append(queue_residual)
            if semantic_bank_raw_negatives is not None:
                bank_target = self._semantic_bank_to_target_space(semantic_bank_raw_negatives).to(
                    device=target_residual.device,
                    dtype=target_residual.dtype,
                )
                bank_residual = F.normalize(
                    F.normalize(bank_target, dim=-1) - center_mean,
                    dim=-1,
                )
                residual_candidate_parts.append(bank_residual)
            residual_candidates = torch.cat(residual_candidate_parts, dim=0)
            if residual_y_hat.shape[0] > 0:
                residual_same_key_mask = None
                if same_key_mask is not None:
                    residual_same_key_mask = same_key_mask[:, : residual_base_candidates.shape[0]]
                    if residual_candidates.shape[0] > residual_same_key_mask.shape[1]:
                        pad_cols = residual_candidates.shape[0] - residual_same_key_mask.shape[1]
                        pad = torch.zeros(
                            (residual_same_key_mask.shape[0], pad_cols),
                            dtype=torch.bool,
                            device=residual_same_key_mask.device,
                        )
                        residual_same_key_mask = torch.cat([residual_same_key_mask, pad], dim=1)
                if isinstance(self.contrastive_loss, DSigLipLoss):
                    residual_contrastive = self.contrastive_loss(
                        residual_y_hat,
                        residual_candidates,
                        same_key_mask=residual_same_key_mask,
                    )
                else:
                    residual_contrastive = self.contrastive_loss(
                        residual_y_hat,
                        residual_candidates,
                    )
            else:
                residual_contrastive = y_hat_pre_norm.new_tensor(0.0)
            loss += self.residual_contrastive_loss_weight * residual_contrastive
            self.log(f"{split}_residual_contrastive_loss", residual_contrastive, prog_bar=True)
            if residual_y_hat.shape[0] > 1 and residual_base_candidates.shape[0] == residual_y_hat.shape[0]:
                with torch.no_grad():
                    residual_sim = self.contrastive_loss._compute_similarity(
                        residual_y_hat.detach().float(),
                        residual_base_candidates.detach().float(),
                        norm=self.loss_norm_kind,
                    )
                    residual_diag = torch.diagonal(residual_sim)
                    residual_eye = torch.eye(
                        residual_sim.shape[0],
                        dtype=torch.bool,
                        device=residual_sim.device,
                    )
                    residual_offdiag = residual_sim.masked_select(~residual_eye)
                    residual_batch_top1 = (
                        residual_sim.argmax(dim=1)
                        == torch.arange(residual_sim.shape[0], device=residual_sim.device)
                    ).float().mean()
                    self.log(
                        f"{split}_residual_contrastive_margin_sim",
                        residual_diag.mean() - residual_offdiag.mean(),
                        prog_bar=True,
                        on_step=False,
                        on_epoch=True,
                    )
                    self.log(
                        f"{split}_residual_contrastive_batch_top1",
                        residual_batch_top1,
                        prog_bar=True,
                        on_step=False,
                        on_epoch=True,
                    )
        if self.residual_cosine_loss_weight > 0.0:
            residual_cosine_sim = F.cosine_similarity(
                pred_residual,
                target_residual,
                dim=-1,
            )
            residual_cosine_loss = 1 - residual_cosine_sim.mean()
            loss += self.residual_cosine_loss_weight * residual_cosine_loss
            self.log(f"{split}_residual_cosine_loss", residual_cosine_loss, prog_bar=True)
            self.log(f"{split}_residual_cosine_std", residual_cosine_sim.std(), prog_bar=True)
            self.log(f"{split}_residual_cosine_min", residual_cosine_sim.min(), prog_bar=False)
            if split == "val":
                self._val_residual_cosine_values.append(
                    residual_cosine_sim.detach().float().cpu()
                )
                self._val_residual_pred_epoch.append(
                    pred_residual.detach().float().cpu()
                )
                self._val_residual_tgt_epoch.append(
                    target_residual.detach().float().cpu()
                )
        if (self.variance_alignment_var_weight > 0.0 or self.variance_alignment_cov_weight > 0.0) and self.current_epoch >= self.variance_alignment_start_epoch:
            var_loss, var_components = variance_alignment_loss(
                y_hat_pre_norm,
                sentence_embeds,
                var_weight=self.variance_alignment_var_weight,
                cov_weight=self.variance_alignment_cov_weight
            )
            loss += var_loss
            self.log(f"{split}_variance_alignment_loss", var_loss, prog_bar=True)
            self.log(f"{split}_variance_alignment_var", var_components.get("var", 0.0), prog_bar=True)
            if "cov" in var_components:
                self.log(f"{split}_variance_alignment_cov", var_components["cov"], prog_bar=True)

        if uniformity_loss_weight > 0.0:
            uni_loss = uniformity_loss_normalized(y_hat_pre_norm)
            loss += uniformity_loss_weight * uni_loss
            self.log(f"{split}_uniformity_loss", uni_loss, prog_bar=True)

        self.log(f"{split}_loss", loss, prog_bar=True)

        if split == "train":
            queue_targets = sentence_embeds
            if use_direct_aux_mode:
                queue_targets = sentence_embeds[~auxiliary_mask]
            self._enqueue_negative_targets(queue_targets)
            if self.ada_residual_target_mode != "none":
                residual_queue_targets = target_residual_full
                if use_direct_aux_mode:
                    residual_queue_targets = target_residual_full[~auxiliary_mask]
                self._enqueue_residual_target_negatives(residual_queue_targets)

        # Compute anisotropy metric: median cosine similarity of shuffled vectors
        with torch.no_grad():
            normed_preds = F.normalize(y_hat_pre_norm, dim=1)
            shuffled = normed_preds[torch.randperm(normed_preds.size(0))]
            cos_sim = F.cosine_similarity(normed_preds, shuffled, dim=1)
            anisotropy_median = cos_sim.median()
            self.log(f"{split}_anisotropy_median", anisotropy_median, prog_bar=True)

        return y_hat, y, loss , y_hat_pre_norm

    def training_step(self, batch, batch_idx):
        y_hat, y, loss, y_hat_pre_norm = self(batch, "train")
        # Optionally log the LR each epoch
        if hasattr(self, "trainer") and hasattr(self.trainer, "optimizers") and self.trainer.optimizers:
            self.log("lr", self.trainer.optimizers[0].param_groups[0]['lr'], prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        y_hat, y, loss, y_hat_pre_norm = self(batch, "val")
        if self.is_t5_elf_target:
            infos = batch[2] if len(batch) > 2 else None
            t5_attention_mask = self._t5_mask_from_infos(infos, y_hat_pre_norm.device, y_hat_pre_norm.shape[0])
            mse = self._masked_t5_mse(y_hat_pre_norm, y, t5_attention_mask)
            token_cosine = self._masked_t5_token_cosine(y_hat_pre_norm, y, t5_attention_mask)
            self.log("val_mse", mse, prog_bar=True)
            self.log("val_t5_masked_mse", mse, prog_bar=True)
            self.log("val_t5_token_cosine", token_cosine, prog_bar=True)
            self._val_cosine_values.append(token_cosine.detach().float().cpu().reshape(1))
            return
        # Detach and move to CPU for metric computation
        with torch.no_grad():
            y_hat_epoch_cpu = y_hat.detach().float().cpu()
            y_cpu = (
                F.normalize(y.detach().float(), dim=-1).cpu()
                if self.ada_residual_target_mode != "none"
                else y.detach().float().cpu()
            )

        mse_target = y_hat if self.ada_residual_target_mode != "none" else y_hat_pre_norm
        mse = F.mse_loss(mse_target, F.normalize(y, dim=-1) if self.ada_residual_target_mode != "none" else y)
        self.log("val_mse", mse, prog_bar=True)

        # Also accumulate per-sample cosine similarities and log once per epoch
        # using y_hat (post-norm path) as requested.
        batch_cos = F.cosine_similarity(y_hat_epoch_cpu, y_cpu, dim=-1)
        batch_cos = batch_cos[torch.isfinite(batch_cos)]
        if batch_cos.numel() > 0:
            self._val_cosine_values.append(batch_cos)
        self._val_pred_epoch.append(y_hat_epoch_cpu)
        self._val_tgt_epoch.append(y_cpu)
        if self.ada_residual_target_mode != "none":
            with torch.no_grad():
                target_residual_cpu, _, pred_residual_cpu, _ = self._prepare_target_spaces(
                    y.detach().float(),
                    y_hat_pre_norm.detach().float(),
                )
            self._val_residual_pred_epoch.append(pred_residual_cpu.cpu())
            self._val_residual_tgt_epoch.append(target_residual_cpu.cpu())
            residual_batch_cos = F.cosine_similarity(
                pred_residual_cpu.cpu(),
                target_residual_cpu.cpu(),
                dim=-1,
            )
            residual_batch_cos = residual_batch_cos[torch.isfinite(residual_batch_cos)]
            if residual_batch_cos.numel() > 0:
                self._val_residual_cosine_values.append(residual_batch_cos)
        # Compute and log Spearman correlation vs BERTScore ranking
        #mean_spearman_bert = evaluator.compute_spearman_against_bertscore(y_hat_pre_norm, y)
        #self.log("val_spearman_vs_bertscore", mean_spearman_bert, prog_bar=True)

    def on_validation_epoch_start(self):
        self._val_cosine_values = []
        self._val_residual_cosine_values = []
        self._val_pred_epoch = []
        self._val_tgt_epoch = []
        self._val_residual_pred_epoch = []
        self._val_residual_tgt_epoch = []

    def on_validation_epoch_end(self):
        if not self._val_cosine_values:
            return
        cos_all = torch.cat(self._val_cosine_values, dim=0)
        cos_all = cos_all[torch.isfinite(cos_all)]
        if cos_all.numel() == 0:
            return

        epoch_cosine_mean = torch.mean(cos_all).item()
        epoch_cosine_median = torch.median(cos_all).item()
        epoch_n_rows = int(cos_all.numel())

        # One scalar per epoch over the full validation set.
        self.log("epoch_cosine_mean", epoch_cosine_mean, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        self.log("epoch_cosine_median", epoch_cosine_median, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
        # Explicit val_* aliases for easier sweep selection scripts.
        self.log("val_cosine_mean_epoch", epoch_cosine_mean, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        self.log("val_cosine_median_epoch", epoch_cosine_median, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
        self.log("val_epoch_n_rows", float(epoch_n_rows), prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        residual_cos_all = None
        if self._val_residual_cosine_values:
            residual_cos_all = torch.cat(self._val_residual_cosine_values, dim=0)
            residual_cos_all = residual_cos_all[torch.isfinite(residual_cos_all)]
            if residual_cos_all.numel() > 0:
                self.log(
                    "val_residual_cosine_mean_epoch",
                    torch.mean(residual_cos_all).item(),
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )
        if self._val_residual_pred_epoch and self._val_residual_tgt_epoch and not self.is_t5_elf_target:
            residual_pred_all = torch.cat(self._val_residual_pred_epoch, dim=0)
            residual_tgt_all = torch.cat(self._val_residual_tgt_epoch, dim=0)
            evaluator = EvaluatingModel(device="cpu", output_dir=self.evaluated_vectors_dir)
            residual_ndcg = evaluator.compute_ndcg(
                residual_pred_all,
                residual_tgt_all,
                step=None,
                prefix="val_residual",
            )
            residual_top10 = evaluator.identification_accuracy(
                residual_pred_all,
                residual_tgt_all,
                top_k=10,
            )
            residual_top3 = evaluator.identification_accuracy(
                residual_pred_all,
                residual_tgt_all,
                top_k=3,
            )
            self.log("val_residual_nDCG_epoch", residual_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_residual_ndcg_epoch", residual_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_residual_top10_acc", residual_top10, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_residual_top3_acc", residual_top3, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self._log_retrieval_metrics(
                "val_residual",
                residual_pred_all,
                residual_tgt_all,
                prog_bar=False,
            )
            self._log_pca_coeff_diagnostics(
                "val",
                residual_pred_all,
                residual_tgt_all,
            )
            if (int(self.current_epoch) % self.val_rsa_every_n_epochs) == 0:
                residual_rsa = evaluator.compute_rsa_spearman(
                    residual_pred_all,
                    residual_tgt_all,
                    sample_n=1200,
                    seed=0,
                )
                self.log("val_residual_rsa_spearman", residual_rsa, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
                if residual_cos_all is not None and residual_cos_all.numel() > 0:
                    self.log(
                        "val_residual_cosine_median_epoch",
                        torch.median(residual_cos_all).item(),
                        prog_bar=True,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=False,
                    )
        if self.is_t5_elf_target:
            self._val_cosine_values = []
            self._val_residual_cosine_values = []
            self._val_pred_epoch = []
            self._val_tgt_epoch = []
            self._val_residual_pred_epoch = []
            self._val_residual_tgt_epoch = []
            return
        if self._val_pred_epoch and self._val_tgt_epoch:
            pred_all = torch.cat(self._val_pred_epoch, dim=0)
            tgt_all = torch.cat(self._val_tgt_epoch, dim=0)
            evaluator = EvaluatingModel(device="cpu", output_dir=self.evaluated_vectors_dir)
            epoch_ndcg = evaluator.compute_ndcg(pred_all, tgt_all, step=None, prefix="epoch")
            # Keep historical behavior for top-k accuracy: one validation batch only.
            # This preserves apples-to-apples comparisons against prior runs.
            pred_one_batch = self._val_pred_epoch[0]
            tgt_one_batch = self._val_tgt_epoch[0]
            batch_ndcg = evaluator.compute_ndcg(pred_one_batch, tgt_one_batch, step=None, prefix="val_batch")
            top10_acc = evaluator.identification_accuracy(pred_one_batch, tgt_one_batch, top_k=10)
            top3_acc = evaluator.identification_accuracy(pred_one_batch, tgt_one_batch, top_k=3)
            self.log("val_top10_acc", top10_acc, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_top3_acc", top3_acc, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("epoch_nDCG", epoch_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_nDCG_epoch", epoch_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_nDCG_first_batch", batch_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self._log_retrieval_random_baselines("val_ada", pred_all.shape[0])
            self._log_retrieval_metrics(
                "val_ada",
                pred_all,
                tgt_all,
                prog_bar=True,
            )
            if self.ada_residual_target_mode != "none":
                self.log("val_recon_ada_nDCG_epoch", epoch_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
                self.log("val_recon_ada_ndcg_epoch", epoch_ndcg, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
                self._log_retrieval_metrics(
                    "val_recon_ada",
                    pred_all,
                    tgt_all,
                    prog_bar=True,
                )
            if (int(self.current_epoch) % self.val_rsa_every_n_epochs) == 0:
                val_rsa = evaluator.compute_rsa_spearman(pred_all, tgt_all, sample_n=1200, seed=0)
                # Spearman RSA over the full validation epoch, computed periodically.
                self.log("val_rsa_spearman", val_rsa, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
                self.log("epoch_rsa_spearman", val_rsa, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)

            # Procrustes disparity over the full validation epoch (lower is better).
            pred_np = pred_all.numpy()
            tgt_np = tgt_all.numpy()
            epoch_procrustes = evaluator.safe_procrustes(tgt_np, pred_np)
            self.log("val_procrustes_disparity", epoch_procrustes, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("epoch_procrustes", epoch_procrustes, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            self.log("val_procrustes_epoch", epoch_procrustes, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
            # Convenience maximize-style proxy for selection scripts that assume "higher is better".
            self.log("epoch_neg_procrustes", -float(epoch_procrustes), prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)

        self._val_cosine_values = []
        self._val_residual_cosine_values = []
        self._val_pred_epoch = []
        self._val_tgt_epoch = []
        self._val_residual_pred_epoch = []
        self._val_residual_tgt_epoch = []


    def on_test_epoch_start(self):
        self._test_pred_epoch = []
        self._test_tgt_epoch = []
        self._test_residual_pred_epoch = []
        self._test_residual_tgt_epoch = []
        self._test_raw_residual_pred_epoch = []
        self._test_raw_residual_tgt_epoch = []

    def test_step(self, batch, batch_idx):
        self.eval()
        y_hat, y, loss, y_hat_pre_norm = self(batch, "test")
        if self.is_t5_elf_target:
            infos = batch[2] if len(batch) > 2 else None
            t5_attention_mask = self._t5_mask_from_infos(infos, y_hat_pre_norm.device, y_hat_pre_norm.shape[0])
            mse = self._masked_t5_mse(y_hat_pre_norm, y, t5_attention_mask)
            token_cosine = self._masked_t5_token_cosine(y_hat_pre_norm, y, t5_attention_mask)
            self.log("test_loss", loss, prog_bar=True)
            self.log("test_mse", mse, prog_bar=True)
            self.log("test_t5_masked_mse", mse, prog_bar=True)
            self.log("test_t5_token_cosine", token_cosine, prog_bar=True)
            print(f"[Test] T5 masked MSE: {mse.item():.4f}")
            return {"loss": loss, "t5_masked_mse": mse, "t5_token_cosine": token_cosine}
        # Detach and move to CPU for metric computation
        with torch.no_grad():
            y_hat_cpu = (
                y_hat.detach().float().cpu()
                if self.ada_residual_target_mode != "none"
                else y_hat_pre_norm.detach().float().cpu()
            )
            y_cpu = (
                F.normalize(y.detach().float(), dim=-1).cpu()
                if self.ada_residual_target_mode != "none"
                else y.detach().float().cpu()
            )
            if self.ada_residual_target_mode != "none":
                target_residual_cpu, _, pred_residual_cpu, _ = self._prepare_target_spaces(
                    y.detach().float(),
                    y_hat_pre_norm.detach().float(),
                )
                target_residual_raw_cpu = self._decode_ada_residual_model_space(target_residual_cpu)
                pred_residual_raw_cpu = self._decode_ada_residual_model_space(pred_residual_cpu)
            self._test_pred_epoch.append(y_hat_cpu.cpu())
            self._test_tgt_epoch.append(y_cpu.cpu())
            if self.ada_residual_target_mode != "none":
                self._test_residual_pred_epoch.append(pred_residual_cpu.cpu())
                self._test_residual_tgt_epoch.append(target_residual_cpu.cpu())
                self._test_raw_residual_pred_epoch.append(pred_residual_raw_cpu.cpu())
                self._test_raw_residual_tgt_epoch.append(target_residual_raw_cpu.cpu())

        evaluator = EvaluatingModel(device="cpu", output_dir=self.evaluated_vectors_dir)
        top10_acc = evaluator.identification_accuracy(y_hat_cpu, y_cpu, top_k=10)
        top3_acc = evaluator.identification_accuracy(y_hat_cpu, y_cpu, top_k=3)
        top1_acc = evaluator.identification_accuracy(y_hat_cpu, y_cpu, top_k=1)

        self.log("test_loss", loss, prog_bar=True)
        self.log("test_top10_acc", top10_acc, prog_bar=True)
        self.log("test_top3_acc", top3_acc, prog_bar=True)
        self.log("test_top1_acc", top1_acc, prog_bar=True)

        # Global, top-weighted, N-agnostic ranking metric
        ndcg_test = evaluator.compute_ndcg(y_hat_cpu, y_cpu, step=self.global_step, prefix="test")
        self.log("test_nDCG", ndcg_test, prog_bar=True)
        if self.ada_residual_target_mode != "none":
            self.log("test_recon_ada_nDCG", ndcg_test, prog_bar=True)
            self.log("test_recon_ada_ndcg", ndcg_test, prog_bar=True)
            self._log_retrieval_metrics(
                "test_recon_ada",
                y_hat_cpu,
                y_cpu,
                prog_bar=True,
            )
            self._log_retrieval_metrics(
                "test_residual",
                pred_residual_cpu.cpu(),
                target_residual_cpu.cpu(),
                prog_bar=False,
            )
            self._log_retrieval_metrics(
                "test_raw_residual",
                pred_residual_raw_cpu.cpu(),
                target_residual_raw_cpu.cpu(),
                prog_bar=False,
            )
            self._log_pca_coeff_diagnostics(
                "test",
                pred_residual_cpu.cpu(),
                target_residual_cpu.cpu(),
            )
        test_rsa = evaluator.compute_rsa_spearman(y_hat_cpu, y_cpu, sample_n=1200, seed=0)
        self.log("test_rsa_spearman", test_rsa, prog_bar=True)

        pred_np = y_hat_cpu.numpy()
        tgt_np = y_cpu.numpy()
        disparity = evaluator.safe_procrustes(tgt_np, pred_np)
        self.log("test_procrustes_disparity", disparity, prog_bar=True)

        # Evaluation Mode, just for testing
        if self.eval_mode:
            evaluator.save_semantic_vectors_to_decode(y_hat_cpu, y_cpu, [batch_item['sentence'] for batch_item in batch[2]], csv_file_name="semantic_vectors", batch_idx=batch_idx)
            evaluator.deep_check_which_sentences_are_close(y_hat_cpu, y_cpu, [batch_item['sentence'] for batch_item in batch[2]],csv_file_name="similarity_report", batch_idx=batch_idx)

        mse = F.mse_loss(
            y_hat_cpu,
            y_cpu,
        )
        print(f"[Test] MSE (no transform): {mse.item():.4f}")
        self.log("test_mse", mse, prog_bar=True)
        # Compute and log Spearman correlation vs BERTScore ranking
        #mean_spearman_bert = evaluator.compute_spearman_against_bertscore(y_hat_pre_norm, y)
        #self.log("test_spearman_vs_bertscore", mean_spearman_bert, prog_bar=True)

        return {"loss": loss, "top10_acc": top10_acc, "top3_acc": top3_acc}

    def on_test_epoch_end(self):
        if self.is_t5_elf_target or not getattr(self, "_test_pred_epoch", None):
            return

        pred_all = torch.cat(self._test_pred_epoch, dim=0)
        tgt_all = torch.cat(self._test_tgt_epoch, dim=0)
        self._log_retrieval_random_baselines("test_ada", pred_all.shape[0])
        self._log_retrieval_metrics(
            "test_ada",
            pred_all,
            tgt_all,
            prog_bar=True,
        )

        if getattr(self, "_test_residual_pred_epoch", None) and self._test_residual_pred_epoch:
            residual_pred_all = torch.cat(self._test_residual_pred_epoch, dim=0)
            residual_tgt_all = torch.cat(self._test_residual_tgt_epoch, dim=0)
            self._log_retrieval_metrics(
                "test_residual_global",
                residual_pred_all,
                residual_tgt_all,
                prog_bar=False,
            )
        if getattr(self, "_test_raw_residual_pred_epoch", None) and self._test_raw_residual_pred_epoch:
            raw_residual_pred_all = torch.cat(self._test_raw_residual_pred_epoch, dim=0)
            raw_residual_tgt_all = torch.cat(self._test_raw_residual_tgt_epoch, dim=0)
            self._log_retrieval_metrics(
                "test_raw_residual_global",
                raw_residual_pred_all,
                raw_residual_tgt_all,
                prog_bar=False,
            )

        self._test_pred_epoch = []
        self._test_tgt_epoch = []
        self._test_residual_pred_epoch = []
        self._test_residual_tgt_epoch = []
        self._test_raw_residual_pred_epoch = []
        self._test_raw_residual_tgt_epoch = []

    def set_eval(self, eval_mode=True):
        self.eval_mode = True
    def configure_optimizers(self):
        # Define the optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate
        )
        # Learning rate schedule with warmup and cosine decay
        warmup_epochs = self.warmup_epochs
        min_lr = self.min_learning_rate
        base_lr = self.learning_rate
        # If no warmup, fixed LR
        if min_lr <= 0:
            return optimizer
        # else, set up lambda for LR schedule
        def lr_lambda(current_epoch):
            # Linear warmup
            if current_epoch < warmup_epochs:
                return float(current_epoch + 1) / float(warmup_epochs)
            # Cosine decay
            #total_epochs = self.trainer.max_epochs if hasattr(self, "trainer") and hasattr(self.trainer, "max_epochs") else 100
            total_epochs = 60  # Default total epochs if not set
            decay_epochs = max(1, total_epochs - warmup_epochs)
            progress = float(current_epoch - warmup_epochs) / decay_epochs
            progress = min(max(progress, 0.0), 1.0)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            min_lr_ratio = min_lr / base_lr
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return [optimizer], [dict(scheduler=scheduler, interval="epoch")]

    def on_train_epoch_end(self):
        t = self.trainer
        print(
            f"[EpochEnd] epoch={t.current_epoch} should_stop={t.should_stop} "
            f"global_step={t.global_step} "
            f"num_train_batches={getattr(t, 'num_training_batches', 'NA')}"
        )
    def set_attention_mask(self, enabled: bool = True):
        """Enable/disable passing the transformer attention mask derived from segments_length."""
        self.use_attention_mask = enabled

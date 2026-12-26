"""Parameter & Subspace TTA baselines:
TPT (NeurIPS'22), TENT (V-LN), BATCLIP (ICCV'25), BITTA (ICLR'26), GOLD (CVPR'26).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .dov_base import BackboneWrapper, DynamicOVAdapter, count_tensor_bytes


def _entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(dim=-1) * logits.log_softmax(dim=-1)).sum(dim=-1)


def _optimizer_state_bytes(opt: Optional[torch.optim.Optimizer]) -> int:
    if opt is None:
        return 0
    return count_tensor_bytes(opt.state)


class TENTAdapter(DynamicOVAdapter):
    """TENT (ICLR'21) adapted to CLIP visual LayerNorm with continuous online updates."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 5e-4,
        num_views: int = 8,
        top_frac: float = 0.5,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.top_frac = top_frac
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)
        sims = v @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(probs[0].argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs[0].detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        T_t = self._maybe_update_vocab(active_vocab, template)
        views = self.backbone.make_views(image, num_views=self.num_views)
        self.optimizer.zero_grad(set_to_none=True)
        feats = self.backbone.encode_image(views, normalize=True, use_amp=True)
        sims = feats @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        k_sel = max(1, int(round(self.num_views * self.top_frac)))
        sel_idx = torch.topk(norm_ent, k=k_sel, largest=False).indices
        p_bar = probs[sel_idx].mean(dim=0).clamp(min=1e-7)
        loss = -(p_bar * p_bar.log()).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.params) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)


class TPTAdapter(DynamicOVAdapter):
    """TPT (NeurIPS'22): Continuous shared prompt-space tuning across dynamic vocabularies."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 5e-3,
        num_views: int = 16,
        top_frac: float = 0.25,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.top_frac = top_frac
        self.backbone.set_visual_ln_trainable(False)
        # Learnable shared semantic prompt residual in text embedding space (portable across CLIP/OpenCLIP/SigLIP)
        self.prompt_delta = nn.Parameter(torch.zeros(backbone.embed_dim, 1, device=self.device, dtype=torch.float32))
        self.optimizer = torch.optim.AdamW([self.prompt_delta], lr=self.lr, weight_decay=0.0)

    def _adapted_text(self, T_t: torch.Tensor) -> torch.Tensor:
        return F.normalize(T_t + self.prompt_delta, dim=0)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)
        T_adapt = self._adapted_text(T_t)
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)
        sims = v @ T_adapt
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(probs[0].argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs[0].detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        T_t = self._maybe_update_vocab(active_vocab, template)
        views = self.backbone.make_views(image, num_views=self.num_views)
        with torch.no_grad():
            feats = self.backbone.encode_image(views, normalize=True, use_amp=True)
        self.optimizer.zero_grad(set_to_none=True)
        T_adapt = self._adapted_text(T_t)
        sims = feats @ T_adapt
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        k_sel = max(1, int(round(self.num_views * self.top_frac)))
        sel_idx = torch.topk(norm_ent, k=k_sel, largest=False).indices
        p_bar = probs[sel_idx].mean(dim=0).clamp(min=1e-7)
        loss = -(p_bar * p_bar.log()).sum()
        loss.backward()
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.prompt_delta) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        with torch.no_grad():
            self.prompt_delta.zero_()
        self.optimizer = torch.optim.AdamW([self.prompt_delta], lr=self.lr, weight_decay=0.0)


class BATCLIPAdapter(DynamicOVAdapter):
    """BATCLIP (ICCV'25): Bimodal online TTA (Visual LN + I2T alignment + inter-mean separation)."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 5e-4,
        num_views: int = 8,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.text_shift = nn.Parameter(torch.zeros(backbone.embed_dim, 1, device=self.device, dtype=torch.float32))
        self.optimizer = torch.optim.AdamW(self.params + [self.text_shift], lr=self.lr, weight_decay=0.0)

    def _adapted_text(self, T_t: torch.Tensor) -> torch.Tensor:
        return F.normalize(T_t + self.text_shift, dim=0)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)
        T_adapt = self._adapted_text(T_t)
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)
        sims = v @ T_adapt
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(probs[0].argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs[0].detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        T_t = self._maybe_update_vocab(active_vocab, template)
        views = self.backbone.make_views(image, num_views=self.num_views)
        self.optimizer.zero_grad(set_to_none=True)
        feats = self.backbone.encode_image(views, normalize=True, use_amp=True)  # [M, D]
        T_adapt = self._adapted_text(T_t)  # [D, K]
        sims = feats @ T_adapt
        logits = self.backbone.sims_to_logits(sims)
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        # Entropy minimization
        loss_ent = _entropy_from_logits(logits).mean()
        # I2T alignment loss: pull mean visual feature toward top predicted text prototype
        preds = probs.argmax(dim=-1)
        unique_l = torch.unique(preds)
        i2t_loss = torch.tensor(0.0, device=self.device)
        class_means = []
        for l in unique_l.tolist():
            m = F.normalize(feats[preds == l].mean(dim=0), dim=-1)
            class_means.append(m)
            i2t_loss = i2t_loss + (m * T_adapt[:, l]).sum()
        i2t_loss = i2t_loss / max(len(class_means), 1)

        # Inter-class mean separation (if multiple classes predicted across views)
        inter_loss = torch.tensor(0.0, device=self.device)
        if len(class_means) > 1:
            M_mat = torch.stack(class_means, dim=0)
            cmat = M_mat @ M_mat.T
            off_diag = (1.0 - cmat)
            off_diag.fill_diagonal_(0.0)
            inter_loss = off_diag.mean()

        loss = loss_ent - 0.5 * i2t_loss - 0.1 * inter_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params + [self.text_shift], 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.params) + count_tensor_bytes(self.text_shift) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        with torch.no_grad():
            self.text_shift.zero_()
        self.optimizer = torch.optim.AdamW(self.params + [self.text_shift], lr=self.lr, weight_decay=0.0)


class BITTAAdapter(DynamicOVAdapter):
    """BITTA (ICLR'26): Bilateral Information-Aware TTA (faithful to tmlr-group/BITTA).

    Adapts visual LayerNorm continuously across dynamic vocabularies C_t using high-confidence
    learning (Entropy - I2T - InterMean) minus scaled low-confidence unlearning.
    """

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 5e-4,
        num_views: int = 8,
        unlearn_weight: float = 1.2,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.unlearn_weight = unlearn_weight
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)
        sims = v @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(probs[0].argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs[0].detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        views = self.backbone.make_views(image, num_views=self.num_views)
        self.optimizer.zero_grad(set_to_none=True)

        feats = self.backbone.encode_image(views, normalize=True, use_amp=True)  # [M, D]
        sims = feats @ T_t  # [M, K]
        logits = self.backbone.sims_to_logits(sims)
        ent = _entropy_from_logits(logits)  # [M]

        # Bilateral split: top-50% confident views (learning) vs bottom-25% uncertain views (unlearning)
        M = feats.shape[0]
        k_high = max(1, M // 2)
        k_low = max(1, M // 4)
        idx_high = torch.topk(ent, k=k_high, largest=False).indices
        idx_low = torch.topk(ent, k=k_low, largest=True).indices

        logits_high = logits[idx_high]
        feats_high = feats[idx_high]
        logits_low = logits[idx_low]

        loss_ent = _entropy_from_logits(logits_high).mean()

        # I2T alignment on high-confidence views
        preds = logits_high.argmax(dim=-1)
        unique_l = torch.unique(preds)
        i2t = torch.tensor(0.0, device=self.device)
        means = []
        for l in unique_l.tolist():
            m = feats_high[preds == l].mean(dim=0)
            m_norm = F.normalize(m, dim=-1)
            means.append(m_norm)
            i2t = i2t + (m_norm * T_t[:, l]).sum()
        i2t = i2t / max(len(means), 1)

        inter = torch.tensor(0.0, device=self.device)
        if len(means) > 1:
            M_mat = torch.stack(means, dim=0)
            cmat = M_mat @ M_mat.T
            off = 1.0 - cmat
            off.fill_diagonal_(0.0)
            inter = off.mean()

        loss_learning = loss_ent - i2t - inter
        loss_unlearning = _entropy_from_logits(logits_low).mean()
        scale = (loss_ent.detach() / (loss_unlearning.detach() + 1e-6)).clamp(max=2.0)
        # Note: in BITTA, maximizing entropy of low-conf views (-unlearn) is balanced with learning
        loss = loss_learning - 0.15 * self.unlearn_weight * scale * loss_unlearning

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.params) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)


class GOLDAdapter(DynamicOVAdapter):
    """GOLD (CVPR'26): The Golden Subspace (AGOP classifier-sensitive low-rank projection + scaling)."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 5e-4,
        subspace_rank: int = 32,
        num_views: int = 8,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.subspace_rank = subspace_rank
        self.num_views = num_views
        self.params = self.backbone.set_visual_ln_trainable(True)
        self._U_gold: Optional[torch.Tensor] = None  # [D, r]
        self.scale_vec = nn.Parameter(torch.ones(subspace_rank, device=self.device, dtype=torch.float32))
        self.optimizer = torch.optim.AdamW(self.params + [self.scale_vec], lr=self.lr, weight_decay=0.0)

    def on_vocab_change(self, active_vocab: List[str], template: str) -> torch.Tensor:
        T_t = super().on_vocab_change(active_vocab, template)  # [D, K] float32
        # Compute AGOP-aligned golden subspace via economy SVD of active classifier T_t in float32
        U, S, _ = torch.linalg.svd(T_t.float(), full_matrices=False)
        r = min(self.subspace_rank, U.shape[1])
        self._U_gold = U[:, :r].detach().contiguous()  # [D, r]
        return T_t

    def _project_gold(self, v: torch.Tensor) -> torch.Tensor:
        """Apply golden-subspace scaling: v' = Norm(v + U_gold @ ((g - 1) * (U_gold^T v)))."""
        if self._U_gold is None:
            return v
        r = self._U_gold.shape[1]
        g = self.scale_vec[:r]
        proj_coeff = v @ self._U_gold  # [B, r]
        delta = (proj_coeff * (g - 1.0)) @ self._U_gold.T  # [B, D]
        return F.normalize(v + delta, dim=-1)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)
        v_g = self._project_gold(v)
        sims = v_g @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(probs[0].argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs[0].detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        T_t = self._maybe_update_vocab(active_vocab, template)
        views = self.backbone.make_views(image, num_views=self.num_views)
        self.optimizer.zero_grad(set_to_none=True)
        feats = self.backbone.encode_image(views, normalize=True, use_amp=True)
        feats_g = self._project_gold(feats)
        sims = feats_g @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        k_sel = max(1, self.num_views // 2)
        sel_idx = torch.topk(norm_ent, k=k_sel, largest=False).indices
        p_bar = probs[sel_idx].mean(dim=0).clamp(min=1e-7)
        loss = -(p_bar * p_bar.log()).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params + [self.scale_vec], 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return (
            count_tensor_bytes(self.params)
            + count_tensor_bytes(self.scale_vec)
            + count_tensor_bytes(self._U_gold)
            + _optimizer_state_bytes(self.optimizer)
        )

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        with torch.no_grad():
            self.scale_vec.fill_(1.0)
        self._U_gold = None
        self.optimizer = torch.optim.AdamW(self.params + [self.scale_vec], lr=self.lr, weight_decay=0.0)

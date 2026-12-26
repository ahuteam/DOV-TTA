"""Open-Set & OOD TTA baselines:
CLIPTTA (NeurIPS'25), TTL (CVPR'26), DOCO (CVPR'26), TALOR (NeurIPS'26).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .dov_base import BackboneWrapper, DynamicOVAdapter, count_tensor_bytes


def _optimizer_state_bytes(opt: Optional[torch.optim.Optimizer]) -> int:
    if opt is None:
        return 0
    return count_tensor_bytes(opt.state)


class CLIPTTAAdapter(DynamicOVAdapter):
    """CLIPTTA (NeurIPS'25): Soft contrastive VL adaptation + Outlier Contrastive Exposure (OCE)."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 3e-4,
        num_views: int = 8,
        oce_weight: float = 0.3,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.oce_weight = oce_weight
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
        # Soft-contrastive max-logit / energy OOD score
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
        sims = feats @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        # Soft pseudo-text target (weighted average of text prototypes)
        p_soft = probs.detach()
        pseudo_text = F.normalize(p_soft @ T_t.T, dim=-1)  # [M, D]
        # Soft contrastive alignment gated by certainty (OCE suppresses high-entropy OOV samples)
        cert = (1.0 - norm_ent.detach()).clamp(0.0, 1.0)
        loss_align = (cert * (1.0 - (feats * pseudo_text).sum(dim=-1))).mean()
        # Outlier exposure regularization: push uncertain views toward uniform distribution
        uncert = (norm_ent.detach() > 0.75).float()
        if uncert.sum() > 0:
            K = T_t.shape[1]
            unif = torch.full_like(probs, 1.0 / K)
            kl_unif = (probs * (probs.clamp(min=1e-7).log() - unif.log())).sum(dim=-1)
            loss_oce = (uncert * kl_unif).sum() / (uncert.sum() + 1e-6)
        else:
            loss_oce = torch.tensor(0.0, device=self.device)

        loss = loss_align + self.oce_weight * loss_oce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.params) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)


class TTLAdapter(DynamicOVAdapter):
    """TTL (CVPR'26): Test-Time Textual Learning for VLM OOD Detection."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 2e-3,
        num_views: int = 8,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.backbone.set_visual_ln_trainable(False)
        D = backbone.embed_dim
        # Lightweight text-side residual bottleneck adapter (persisted across dynamic vocabularies)
        r = 32
        self.down = nn.Linear(D, r, bias=False).to(self.device)
        self.up = nn.Linear(r, D, bias=False).to(self.device)
        nn.init.zeros_(self.up.weight)
        self.neg_proto = nn.Parameter(torch.zeros(D, 1, device=self.device, dtype=torch.float32))
        self.params = list(self.down.parameters()) + list(self.up.parameters()) + [self.neg_proto]
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=1e-4)

    def _adapt_text(self, T_t: torch.Tensor) -> torch.Tensor:
        # T_t: [D, K] -> [K, D]
        t_in = T_t.T
        delta = self.up(F.gelu(self.down(t_in)))
        return F.normalize(t_in + 0.1 * delta, dim=-1).T  # [D, K]

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)
        T_adapt = self._adapt_text(T_t)
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)
        sims = v @ T_adapt
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        # MCM-style + negative prototype margin OOD score
        max_sim = sims[0].max()
        neg_sim = (v @ F.normalize(self.neg_proto, dim=0))[0, 0] if self.neg_proto.norm() > 1e-6 else 0.0
        iv_score = float((0.5 * (1.0 - norm_ent[0]) + 0.5 * (max_sim - 0.5 * neg_sim)).item())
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
        T_adapt = self._adapt_text(T_t)
        sims = feats @ T_adapt
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        mean_ent = norm_ent.mean()
        if mean_ent.item() < 0.65:
            # Confident IV sample: sharpen text alignment
            p_bar = probs.mean(dim=0).clamp(min=1e-7)
            loss = -(p_bar * p_bar.log()).sum() / math.log(max(T_t.shape[1], 2))
        else:
            # Likely OOD sample: pull negative prototype toward this visual feature
            v_bar = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
            loss = (1.0 - (v_bar @ F.normalize(self.neg_proto + 1e-6 * v_bar.T, dim=0)).mean())
        loss.backward()
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.params) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        with torch.no_grad():
            self.neg_proto.zero_()
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=1e-4)


class DOCOAdapter(DynamicOVAdapter):
    """DOCO (CVPR'26): Back-to-Source Open-Set Continual TTA via Domain Compensation."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 4e-4,
        num_views: int = 8,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.num_views = num_views
        self.params = self.backbone.set_visual_ln_trainable(True)
        # Domain compensation vector in visual embedding space (back-to-source shift)
        self.domain_comp = nn.Parameter(torch.zeros(1, backbone.embed_dim, device=self.device, dtype=torch.float32))
        self.optimizer = torch.optim.AdamW(self.params + [self.domain_comp], lr=self.lr, weight_decay=0.0)

    def _compensate(self, v: torch.Tensor) -> torch.Tensor:
        return F.normalize(v + self.domain_comp, dim=-1)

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
        v_c = self._compensate(v)
        sims = v_c @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        # Energy-like IV score combining max cosine similarity and negative normalized entropy
        iv_score = float((0.5 * (1.0 - norm_ent[0]) + 0.5 * sims[0].max()).item())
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
        feats_c = self._compensate(feats)
        sims = feats_c @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        # Open-set gating: only adapt semantic entropy on low-entropy (in-distribution) samples
        mean_ent = float(norm_ent.mean().item())
        if mean_ent > 0.72:
            # Discard rejected unknowns (characteristic of DOCO)
            return

        k_sel = max(1, self.num_views // 2)
        sel_idx = torch.topk(norm_ent, k=k_sel, largest=False).indices
        p_bar = probs[sel_idx].mean(dim=0).clamp(min=1e-7)
        loss_ent = -(p_bar * p_bar.log()).sum() / math.log(max(T_t.shape[1], 2))
        # Back-to-source regularization on domain compensation magnitude
        loss_reg = 0.05 * self.domain_comp.pow(2).sum()
        loss = loss_ent + loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params + [self.domain_comp], 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.params) + count_tensor_bytes(self.domain_comp) + _optimizer_state_bytes(self.optimizer)

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        with torch.no_grad():
            self.domain_comp.zero_()
        self.optimizer = torch.optim.AdamW(self.params + [self.domain_comp], lr=self.lr, weight_decay=0.0)


class TALORAdapter(DynamicOVAdapter):
    """TALOR (NeurIPS'26): Tail Cues, Principal Corrections (SVD principal/tail ridge rectification)."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        lr: float = 3e-4,
        principal_ratio: float = 0.5,
        ridge_lambda: float = 1.0,
        num_views: int = 8,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.lr = lr
        self.principal_ratio = principal_ratio
        self.ridge_lambda = ridge_lambda
        self.num_views = num_views
        self.params = self.backbone.set_visual_ln_trainable(True)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)

        self._U_prin: Optional[torch.Tensor] = None  # [D, r_p]
        self._U_tail: Optional[torch.Tensor] = None  # [D, r_t]
        # Running principal-coordinate ridge correction (domain mean shift in feature space)
        self._mean_shift = torch.zeros(backbone.embed_dim, device=self.device, dtype=torch.float32)
        self._n_seen = 0.0

    def on_vocab_change(self, active_vocab: List[str], template: str) -> torch.Tensor:
        T_t = super().on_vocab_change(active_vocab, template)  # [D, K] float32
        U, S, _ = torch.linalg.svd(T_t.float(), full_matrices=False)
        r_total = U.shape[1]
        r_p = max(1, int(round(r_total * self.principal_ratio)))
        self._U_prin = U[:, :r_p].detach().contiguous()
        self._U_tail = U[:, r_p:].detach().contiguous() if r_p < r_total else None
        return T_t

    def _rectify_principal(self, v: torch.Tensor) -> torch.Tensor:
        if self._U_prin is None or self._n_seen < 1.0:
            return v
        # Ridge-shrunk principal-coordinate correction
        alpha = self._n_seen / (self._n_seen + self.ridge_lambda * 10.0)
        shift_p = (self._mean_shift @ self._U_prin) @ self._U_prin.T
        return F.normalize(v - 0.3 * alpha * shift_p.unsqueeze(0), dim=-1)

    def _tail_ood_score(self, v: torch.Tensor, sims: torch.Tensor, norm_ent: torch.Tensor) -> float:
        # Tail cue: ratio of energy in principal subspace vs orthogonal/tail subspace
        if self._U_prin is not None:
            e_prin = float((v @ self._U_prin).pow(2).sum().item())
        else:
            e_prin = 0.5
        iv_score = 0.5 * float((1.0 - norm_ent[0]).item()) + 0.3 * float(sims[0].max().item()) + 0.2 * e_prin
        return iv_score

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
        v_rect = self._rectify_principal(v)
        sims = v_rect @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
        iv_score = self._tail_ood_score(v_rect, sims, norm_ent)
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
        feats_rect = self._rectify_principal(feats)
        sims = feats_rect @ T_t
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        # Tail-guided OOD gating
        iv_score = self._tail_ood_score(feats_rect[0:1].detach(), sims[0:1].detach(), norm_ent[0:1].detach())
        if norm_ent.mean().item() > 0.72:
            return

        # Update principal-coordinate residual shift estimate (v - t_pred)
        with torch.no_grad():
            pred_k = int(probs[0].argmax().item())
            resid = feats[0].detach() - T_t[:, pred_k]
            self._n_seen += 1.0
            eta = 1.0 / min(self._n_seen, 100.0)
            self._mean_shift = (1.0 - eta) * self._mean_shift + eta * resid

        k_sel = max(1, self.num_views // 2)
        sel_idx = torch.topk(norm_ent, k=k_sel, largest=False).indices
        p_bar = probs[sel_idx].mean(dim=0).clamp(min=1e-7)
        loss = -(p_bar * p_bar.log()).sum() / math.log(max(T_t.shape[1], 2))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.optimizer.step()

    def get_state_memory_bytes(self) -> int:
        return (
            count_tensor_bytes(self.params)
            + count_tensor_bytes(self._U_prin)
            + count_tensor_bytes(self._U_tail)
            + count_tensor_bytes(self._mean_shift)
            + _optimizer_state_bytes(self.optimizer)
        )

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        self._U_prin = None
        self._U_tail = None
        self._mean_shift.zero_()
        self._n_seen = 0.0
        self.optimizer = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)

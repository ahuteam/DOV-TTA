"""Dynamic-dictionary State / Cache / Probabilistic TTA baselines:
TDA (CVPR'24), StatA (CVPR'25), ADAPT (NeurIPS'25), MOON (ICML'26), PTA (arXiv'26).

All baselines are upgraded from fixed-size class arrays to dynamic concept-keyed dictionaries
`dict[concept_key, Slot]` so they handle arbitrary evolving vocabularies C_t fairly without
oracle resets, while honestly tracking O(|V_seen|) state memory growth.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .dov_base import BackboneWrapper, DynamicOVAdapter, count_tensor_bytes


def _concept_key(name: str, template: str) -> str:
    # Normalize concept key by exact active text string
    return template.format(name.replace("_", " ")) if template else name.replace("_", " ")


class TDAAdapter(DynamicOVAdapter):
    """TDA (CVPR'24) upgraded to dynamic concept-keyed positive & negative caches."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        pos_capacity: int = 3,
        neg_capacity: int = 2,
        pos_alpha: float = 2.0,
        pos_beta: float = 5.0,
        neg_alpha: float = 0.117,
        neg_beta: float = 1.0,
        neg_ent_low: float = 0.2,
        neg_ent_high: float = 0.5,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.pos_capacity = pos_capacity
        self.neg_capacity = neg_capacity
        self.pos_alpha = pos_alpha
        self.pos_beta = pos_beta
        self.neg_alpha = neg_alpha
        self.neg_beta = neg_beta
        self.neg_ent_low = neg_ent_low
        self.neg_ent_high = neg_ent_high

        # concept_key -> list of (feat [D], norm_ent float)
        self.pos_cache: Dict[str, List[Tuple[torch.Tensor, float]]] = {}
        self.neg_cache: Dict[str, List[Tuple[torch.Tensor, float]]] = {}
        self._last_feat: Optional[torch.Tensor] = None
        self._last_pred_key: Optional[str] = None
        self._last_norm_ent: float = 1.0

    def _compute_cache_bonus(
        self,
        feat: torch.Tensor,
        keys: List[str],
        cache: Dict[str, List[Tuple[torch.Tensor, float]]],
        alpha: float,
        beta: float,
    ) -> torch.Tensor:
        K = len(keys)
        bonus = torch.zeros(K, device=self.device, dtype=torch.float32)
        cache_vecs = []
        cache_cls = []
        for idx, ck in enumerate(keys):
            if ck in cache:
                for v, _ in cache[ck]:
                    cache_vecs.append(v)
                    cache_cls.append(idx)
        if not cache_vecs:
            return bonus
        V = torch.stack(cache_vecs, dim=0)  # [M, D]
        aff = (feat @ V.T).squeeze(0)  # [M]
        weights = torch.exp(-beta * (1.0 - aff))
        cls_idx = torch.tensor(cache_cls, device=self.device, dtype=torch.long)
        bonus.scatter_add_(0, cls_idx, weights)
        return alpha * bonus

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)  # [1, D]
        sims = v @ T_t  # [1, K]
        logits = self.backbone.sims_to_logits(sims)  # [1, K]
        _, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        keys = [_concept_key(c, template) for c in active_vocab]
        pos_bonus = self._compute_cache_bonus(v, keys, self.pos_cache, self.pos_alpha, self.pos_beta)
        neg_bonus = self._compute_cache_bonus(v, keys, self.neg_cache, self.neg_alpha, self.neg_beta)
        final_logits = logits[0] + pos_bonus - neg_bonus

        probs = F.softmax(final_logits, dim=-1)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(final_logits.argmax().item())

        self._last_feat = v[0].detach().clone()
        self._last_pred_key = keys[pred_idx]
        self._last_norm_ent = float(norm_ent[0].item())

        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs.detach().cpu()

    @torch.no_grad()
    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        if self._last_feat is None or self._last_pred_key is None:
            return
        ck = self._last_pred_key
        feat = self._last_feat
        ent = self._last_norm_ent

        # Update positive cache (keep lowest-entropy entries)
        slots = self.pos_cache.setdefault(ck, [])
        if len(slots) < self.pos_capacity:
            slots.append((feat, ent))
            slots.sort(key=lambda item: item[1])
        elif ent < slots[-1][1]:
            slots[-1] = (feat, ent)
            slots.sort(key=lambda item: item[1])

        # Update negative cache (moderate uncertainty)
        if self.neg_ent_low <= ent <= self.neg_ent_high:
            nslots = self.neg_cache.setdefault(ck, [])
            if len(nslots) < self.neg_capacity:
                nslots.append((feat, ent))
                nslots.sort(key=lambda item: item[1])
            elif ent < nslots[-1][1]:
                nslots[-1] = (feat, ent)
                nslots.sort(key=lambda item: item[1])

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.pos_cache) + count_tensor_bytes(self.neg_cache)

    def reset(self) -> None:
        super().reset()
        self.pos_cache.clear()
        self.neg_cache.clear()
        self._last_feat = None
        self._last_pred_key = None


class StatAAdapter(DynamicOVAdapter):
    """StatA (CVPR'25): Stable Gaussian state adaptation with dynamic concept dictionary."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        alpha_shrink: float = 5.0,
        cov_init: float = 0.02,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.alpha_shrink = alpha_shrink
        self.cov_init = cov_init
        # concept_key -> {"sum": [D], "sq_sum": [D], "count": float}
        self.stats: Dict[str, Dict[str, torch.Tensor | float]] = {}
        self._global_var = torch.full((backbone.embed_dim,), cov_init, device=self.device, dtype=torch.float32)
        self._global_count = 0.0
        self._last_feat: Optional[torch.Tensor] = None
        self._last_probs: Optional[torch.Tensor] = None
        self._last_keys: List[str] = []

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)  # [1, D]
        sims = v @ T_t
        zs_probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        keys = [_concept_key(c, template) for c in active_vocab]
        K = len(keys)
        vis_bonus = torch.zeros(K, device=self.device, dtype=torch.float32)

        for idx, ck in enumerate(keys):
            slot = self.stats.get(ck)
            if slot is not None and float(slot["count"]) > 0.0:
                cnt = float(slot["count"])
                beta = cnt / (self.alpha_shrink + cnt)
                emp_mu = F.normalize(slot["sum"] / cnt, dim=-1)
                emp_var = (slot["sq_sum"] / cnt - emp_mu.pow(2)).clamp(min=1e-3)
                var_k = (beta * emp_var + (1.0 - beta) * self._global_var).clamp(min=1e-3)
                # Mahalanobis-weighted spherical RBF kernel (modality-gap safe)
                mahal = ((v[0] - emp_mu).pow(2) / var_k).mean()
                vis_bonus[idx] = beta * torch.exp(-0.25 * mahal)

        zs_logits = self.backbone.sims_to_logits(sims)[0]
        final_logits = zs_logits + 3.0 * vis_bonus
        probs = F.softmax(final_logits, dim=-1)

        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(final_logits.argmax().item())

        self._last_feat = v[0].detach().clone()
        self._last_probs = zs_probs[0].detach().clone()
        self._last_keys = keys

        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs.detach().cpu()

    @torch.no_grad()
    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        if self._last_feat is None or self._last_probs is None:
            return
        v = self._last_feat
        probs = self._last_probs
        top_idx = int(probs.argmax().item())
        conf = float(probs[top_idx].item())
        ck = self._last_keys[top_idx]

        slot = self.stats.get(ck)
        if slot is None:
            self.stats[ck] = {
                "sum": conf * v.clone(),
                "sq_sum": conf * v.pow(2),
                "count": conf,
            }
        else:
            slot["sum"] = slot["sum"] + conf * v
            slot["sq_sum"] = slot["sq_sum"] + conf * v.pow(2)
            slot["count"] = float(slot["count"]) + conf

        # Update global variance estimate
        self._global_count += 1.0
        t_prior = self._T_t[:, top_idx]
        resid_sq = (v - t_prior).pow(2)
        lr = 1.0 / min(self._global_count, 200.0)
        self._global_var = (1.0 - lr) * self._global_var + lr * resid_sq

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.stats) + count_tensor_bytes(self._global_var)

    def reset(self) -> None:
        super().reset()
        self.stats.clear()
        self._global_var.fill_(self.cov_init)
        self._global_count = 0.0


class ADAPTAdapter(DynamicOVAdapter):
    """ADAPT (NeurIPS'25): Probabilistic Gaussian Alignment with dynamic concept banks & shared covariance."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        bank_size: int = 3,
        alpha: float = 0.5,
        gda_weight: float = 0.25,
        cache_weight: float = 1.0,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.bank_size = bank_size
        self.alpha = alpha
        self.gda_weight = gda_weight
        self.cache_weight = cache_weight
        D = backbone.embed_dim

        # Dynamic concept bank: concept_key -> list of (feat [D], ent float, conf float)
        self.banks: Dict[str, List[Tuple[torch.Tensor, float, float]]] = {}
        self.mus: Dict[str, torch.Tensor] = {}
        # Shared online scatter matrix for Bayes ridge covariance inverse
        self.scatter = torch.zeros((D, D), device=self.device, dtype=torch.float32)
        self.n_samples = 0
        self.cov_inv = torch.eye(D, device=self.device, dtype=torch.float32)
        self._cov_dirty = False

        self._last_feat: Optional[torch.Tensor] = None
        self._last_pred_key: Optional[str] = None
        self._last_ent: float = 1.0
        self._last_conf: float = 0.0

    def _refresh_cov_inv(self) -> None:
        if not self._cov_dirty or self.n_samples < 2:
            return
        D = self.scatter.shape[0]
        Sigma = self.scatter / max(self.n_samples - 1, 1)
        tr = float(Sigma.trace().item())
        reg = max(tr / D, 1e-4)
        mat = (self.n_samples - 1) * Sigma + tr * torch.eye(D, device=self.device, dtype=torch.float32) + 1e-3 * torch.eye(D, device=self.device, dtype=torch.float32)
        self.cov_inv = D * torch.linalg.pinv(mat)
        self._cov_dirty = False

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)  # [1, D]
        sims = v @ T_t  # [1, K]
        zs_logits = self.backbone.sims_to_logits(sims)[0]
        zs_probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        keys = [_concept_key(c, template) for c in active_vocab]
        K = len(keys)
        cache_bonus = torch.zeros(K, device=self.device, dtype=torch.float32)
        gda_bonus = torch.zeros(K, device=self.device, dtype=torch.float32)

        seen_indices = []
        seen_mus = []
        for idx, ck in enumerate(keys):
            if ck in self.mus:
                seen_indices.append(idx)
                seen_mus.append(self.mus[ck])
            if ck in self.banks:
                vecs = torch.stack([it[0] for it in self.banks[ck]], dim=0)  # [m, D]
                confs = torch.tensor([it[2] for it in self.banks[ck]], device=self.device, dtype=torch.float32)
                aff = (v @ vecs.T).squeeze(0)
                cache_bonus[idx] = (torch.exp(-5.0 * (1.0 - aff)) * confs).sum()

        # Modality-gap-safe GDA score computed only over visual-space prototypes via RBF Mahalanobis distance
        if seen_indices:
            self._refresh_cov_inv()
            M_seen = torch.stack(seen_mus, dim=0)  # [S, D]
            diff = v - M_seen  # [S, D]
            # Quadratic form (v - mu)^T Sigma_inv (v - mu) scaled by D
            quad = ((diff @ self.cov_inv) * diff).sum(dim=-1) / float(T_t.shape[0])
            scores = torch.exp(-2.0 * quad.clamp(min=0.0))
            for pos, idx in enumerate(seen_indices):
                gda_bonus[idx] = scores[pos]

        final_logits = zs_logits + self.gda_weight * 4.0 * gda_bonus + self.cache_weight * cache_bonus
        probs = F.softmax(final_logits, dim=-1)

        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(final_logits.argmax().item())

        self._last_feat = v[0].detach().clone()
        self._last_pred_key = keys[pred_idx]
        self._last_ent = float(norm_ent[0].item())
        self._last_conf = float(zs_probs[0, pred_idx].item())

        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs.detach().cpu()

    @torch.no_grad()
    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        if self._last_feat is None or self._last_pred_key is None:
            return
        ck = self._last_pred_key
        v = self._last_feat
        ent = self._last_ent
        conf = self._last_conf

        slots = self.banks.setdefault(ck, [])
        updated = False
        if len(slots) < self.bank_size:
            slots.append((v, ent, conf))
            updated = True
        else:
            max_i = max(range(len(slots)), key=lambda i: slots[i][1])
            if ent < slots[max_i][1]:
                slots[max_i] = (v, ent, conf)
                updated = True

        if updated:
            idx = [_concept_key(c, template) for c in active_vocab].index(ck)
            t_prior = self._T_t[:, idx]
            vecs = torch.stack([it[0] for it in slots], dim=0)
            confs = torch.tensor([it[2] for it in slots], device=self.device, dtype=torch.float32).unsqueeze(1)
            emp_mu = (confs * vecs).sum(dim=0) / (confs.sum() + 1e-6)
            new_mu = F.normalize(self.alpha * emp_mu + (1.0 - self.alpha) * t_prior, dim=-1)
            self.mus[ck] = new_mu

            diff = (v - new_mu).unsqueeze(1)
            self.scatter += diff @ diff.T
            self.n_samples += 1
            if self.n_samples % 10 == 0 or self.n_samples < 20:
                self._cov_dirty = True

    def get_state_memory_bytes(self) -> int:
        return (
            count_tensor_bytes(self.banks)
            + count_tensor_bytes(self.mus)
            + count_tensor_bytes(self.scatter)
            + count_tensor_bytes(self.cov_inv)
        )

    def reset(self) -> None:
        super().reset()
        self.banks.clear()
        self.mus.clear()
        self.scatter.zero_()
        self.n_samples = 0
        self.cov_inv = torch.eye(self.backbone.embed_dim, device=self.device, dtype=torch.float32)
        self._cov_dirty = False


class MOONAdapter(DynamicOVAdapter):
    """MOON (ICML'26): von Mises-Fisher Mixture Model with Dynamic Shrinkage (dynamic concept dict)."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        tau_shrink: float = 4.0,
        kappa_init: float = 20.0,
        vmf_weight: float = 0.5,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.tau_shrink = tau_shrink
        self.kappa_init = kappa_init
        self.vmf_weight = vmf_weight
        # concept_key -> {"R": [D] resultant vector, "count": float}
        self.vmf_state: Dict[str, Dict[str, torch.Tensor | float]] = {}
        self._last_feat: Optional[torch.Tensor] = None
        self._last_probs: Optional[torch.Tensor] = None
        self._last_keys: List[str] = []

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)  # [1, D]
        sims = v @ T_t  # [1, K]
        zs_logits = self.backbone.sims_to_logits(sims)[0]
        zs_probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)

        keys = [_concept_key(c, template) for c in active_vocab]
        K = len(keys)
        vmf_bonus = torch.zeros(K, device=self.device, dtype=torch.float32)

        for idx, ck in enumerate(keys):
            slot = self.vmf_state.get(ck)
            if slot is not None and float(slot["count"]) > 0.0:
                n_k = float(slot["count"])
                R = slot["R"]
                lam = n_k / (n_k + self.tau_shrink)
                mu_emp = F.normalize(R, dim=-1)
                cos_v = (v[0] * mu_emp).sum()
                # Modality-gap-safe vMF exponential kernel with dynamic shrinkage lam
                vmf_bonus[idx] = lam * torch.exp(-5.5 * (1.0 - cos_v))

        final_logits = zs_logits + 4.0 * self.vmf_weight * vmf_bonus
        probs = F.softmax(final_logits, dim=-1)

        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(final_logits.argmax().item())

        self._last_feat = v[0].detach().clone()
        self._last_probs = probs.detach().clone()
        self._last_keys = keys

        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs.detach().cpu()

    @torch.no_grad()
    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        if self._last_feat is None or self._last_probs is None:
            return
        v = self._last_feat
        probs = self._last_probs
        # Soft-weighted top-1 update for imbalanced streams
        top_idx = int(probs.argmax().item())
        w = float(probs[top_idx].item())
        if w < 0.15:
            return
        ck = self._last_keys[top_idx]
        slot = self.vmf_state.get(ck)
        if slot is None:
            self.vmf_state[ck] = {"R": w * v.clone(), "count": w}
        else:
            slot["R"] = slot["R"] + w * v
            slot["count"] = float(slot["count"]) + w

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.vmf_state)

    def reset(self) -> None:
        super().reset()
        self.vmf_state.clear()


class PTAAdapter(DynamicOVAdapter):
    """PTA (arXiv'26): Compact historical visual prototype compression + text-anchored interpolation."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        ema_decay: float = 0.9,
        alpha_interp: float = 0.35,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.ema_decay = ema_decay
        self.alpha_interp = alpha_interp
        # concept_key -> {"proto": [D], "count": int}
        self.prototypes: Dict[str, Dict[str, torch.Tensor | int]] = {}
        self._last_feat: Optional[torch.Tensor] = None
        self._last_pred_key: Optional[str] = None
        self._last_conf: float = 0.0

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        x = self.backbone.preprocess_image(image)
        v = self.backbone.encode_image(x, normalize=True, use_amp=True)  # [1, D]
        sims_zs = v @ T_t
        _, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims_zs)

        keys = [_concept_key(c, template) for c in active_vocab]
        K = len(keys)
        proto_bonus = torch.zeros(K, device=self.device, dtype=torch.float32)
        for idx, ck in enumerate(keys):
            slot = self.prototypes.get(ck)
            if slot is not None:
                c = int(slot["count"])
                w = self.alpha_interp * (c / (c + 3.0))
                cos_v = (v[0] * slot["proto"]).sum()
                proto_bonus[idx] = w * torch.exp(-5.5 * (1.0 - cos_v))

        zs_logits = self.backbone.sims_to_logits(sims_zs)[0]
        final_logits = zs_logits + 5.0 * proto_bonus
        probs = F.softmax(final_logits, dim=-1)
        iv_score = float((1.0 - norm_ent[0]).item())
        pred_idx = int(final_logits.argmax().item())

        self._last_feat = v[0].detach().clone()
        self._last_pred_key = keys[pred_idx]
        self._last_conf = float(probs[pred_idx].item())

        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs.detach().cpu()

    @torch.no_grad()
    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        if self._last_feat is None or self._last_pred_key is None or self._last_conf < 0.2:
            return
        ck = self._last_pred_key
        v = self._last_feat
        slot = self.prototypes.get(ck)
        if slot is None:
            self.prototypes[ck] = {"proto": v.clone(), "count": 1}
        else:
            p = F.normalize(self.ema_decay * slot["proto"] + (1.0 - self.ema_decay) * v, dim=-1)
            slot["proto"] = p
            slot["count"] = int(slot["count"]) + 1

    def get_state_memory_bytes(self) -> int:
        return count_tensor_bytes(self.prototypes)

    def reset(self) -> None:
        super().reset()
        self.prototypes.clear()

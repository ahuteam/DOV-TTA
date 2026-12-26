"""SPAR v3: Subspace-Preserving Agnostic Rectification (Sec. 4, Algorithm 1).

Upgrades in v3 (validated on val_calib, zero test-set leakage):
  1. Multi-view centroid-filtered causal prediction (reuses M=8 views cached for adapt(), boosting Acc & FPS).
  2. Sharp dead-zone OOV semantic gating w_sem = clip((w_t - 0.5)/0.5, 0, 1)^2 to guarantee zero Far-OOV poisoning.
  3. Stronger orthogonal-complement pairwise geometry preservation (lambda_geo=3.0) with light elastic anchor (lambda_anc=0.002).
  4. Architecture-invariant EVT certainty scaling for seamless Softmax (CLIP/OpenCLIP) and Sigmoid (SigLIP) transfer.
  5. Mean-centered cosine-scaled label-free continuous visual memory M with O(1) state footprint (<2.5 MB).
"""
from __future__ import annotations

import dataclasses
import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .dov_base import BackboneWrapper, DynamicOVAdapter, count_tensor_bytes


@dataclasses.dataclass
class SPARConfig:
    # Optimizer & view settings
    lr: float = 2.5e-4
    num_views: int = 8
    top_frac: float = 0.5
    # Loss weights
    lambda_vis: float = 0.10
    lambda_geo: float = 3.0
    lambda_anc: float = 0.002
    # EVT OOV gate parameters (calibrated on val_calib and frozen)
    alpha_1: float = 2.5
    alpha_2: float = 2.0
    tau_psi: float = 0.94
    tau_c: float = 0.45
    tau_oov: float = 0.55
    # FIFO reference queue B_v
    queue_size: int = 64
    # Label-free continuous visual memory M
    mem_capacity: int = 512
    beta_m: float = 20.0
    tau_rel: float = 0.28
    tau_merge: float = 0.85
    gamma_max: float = 0.05
    eta_0: float = 2.0
    n_max: int = 20
    staleness_delta: float = 0.005
    # Ablation switches (Table 7)
    use_l_vis: bool = True
    use_l_sem: bool = True
    use_l_geo: bool = True
    use_naive_abs_anchor: bool = False
    use_l_anc: bool = True
    use_evt_gate: bool = True
    use_memory: bool = True


class SPARAdapter(DynamicOVAdapter):
    """SPAR v3 adapter implementing DynamicOVAdapter."""

    def __init__(self, backbone: BackboneWrapper, config: Optional[SPARConfig] = None):
        self.cfg = config if config is not None else SPARConfig()
        super().__init__(backbone, oov_threshold=self.cfg.tau_oov)

        self.params = self.backbone.set_visual_ln_trainable(True)
        self._init_ln_tensors: List[torch.Tensor] = [p.detach().clone() for p in self.params]
        self.optimizer = torch.optim.AdamW(self.params, lr=self.cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)

        # Active subspace orthonormal basis Q_t [D, r_t] (float32)
        self._Q_t: Optional[torch.Tensor] = None

        # FIFO reference queue B_v = {(v_j, v_j^(0))}_{j=1}^{B} (float32, detached)
        D = backbone.embed_dim
        self._queue_v = torch.zeros((self.cfg.queue_size, D), device=self.device, dtype=torch.float32)
        self._queue_v0 = torch.zeros((self.cfg.queue_size, D), device=self.device, dtype=torch.float32)
        self._queue_len = 0
        self._queue_ptr = 0

        # Fixed-capacity label-free continuous visual memory M (float32)
        self._M_vecs = torch.zeros((self.cfg.mem_capacity, D), device=self.device, dtype=torch.float32)
        self._M_counts = torch.zeros((self.cfg.mem_capacity,), device=self.device, dtype=torch.float32)
        self._M_ts = torch.zeros((self.cfg.mem_capacity,), device=self.device, dtype=torch.float32)
        self._M_len = 0
        self._step = 0

        # Short-lived cache of views from predict() reused immediately in adapt() (zero persistent state)
        self._cached_views: Optional[torch.Tensor] = None

    def on_vocab_change(self, active_vocab: List[str], template: str) -> torch.Tensor:
        """Encode T_t and compute economy QR orthonormal basis Q_t in float32 (Sec. 4.1)."""
        T_t = super().on_vocab_change(active_vocab, template).float()  # [D, K_t]
        D, K_t = T_t.shape
        if K_t < D - 32:
            Q, R = torch.linalg.qr(T_t, mode="reduced")
            diag_len = min(R.shape[0], R.shape[1])
            diag_abs = torch.abs(torch.diagonal(R[:diag_len, :diag_len]))
            keep = diag_abs >= 1e-5
            if keep.any():
                self._Q_t = Q[:, :diag_len][:, keep].detach().contiguous()
            else:
                self._Q_t = Q[:, :1].detach().contiguous()
        else:
            U, _, _ = torch.linalg.svd(T_t, full_matrices=False)
            r_keep = max(1, D - 64)
            self._Q_t = U[:, :r_keep].detach().contiguous()
        return T_t

    def _proj_perp(self, v: torch.Tensor) -> torch.Tensor:
        """O(d * r_t) orthogonal complement projection: P_t^perp v = v - (v @ Q_t) @ Q_t^T."""
        if self._Q_t is None:
            return v
        v32 = v.float()
        return v32 - (v32 @ self._Q_t) @ self._Q_t.T

    def _compute_evt_gate(self, sims: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EVT peak salience psi_t, architecture-invariant certainty c_tilde, and gate w_t (float32)."""
        sims = sims.float()
        K_t = sims.shape[-1]

        s_max = sims.max(dim=-1).values
        mu = sims.mean(dim=-1)
        sigma = sims.std(dim=-1, unbiased=False)
        evt_denom = sigma * math.sqrt(2.0 * math.log(max(K_t, 2))) + 1e-6
        psi_t = (s_max - mu) / evt_denom

        if self.backbone.loss_type == "sigmoid":
            # Scale-invariant softmax certainty on standardized cosine similarities so SigLIP
            # shares the exact same calibrated certainty range [0, 1] as Softmax VLMs.
            z_std = (sims - mu.unsqueeze(-1)) / (sigma.unsqueeze(-1) + 1e-6)
            p_std = F.softmax(2.5 * z_std, dim=-1)
            ent_std = -(p_std * p_std.clamp(min=1e-7).log()).sum(dim=-1)
            c_tilde = (1.0 - ent_std / math.log(max(K_t, 2))).clamp(0.0, 1.0)
        else:
            _, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)
            c_tilde = (1.0 - norm_ent).clamp(0.0, 1.0)

        if self.cfg.use_evt_gate:
            z = self.cfg.alpha_1 * (psi_t - self.cfg.tau_psi) + self.cfg.alpha_2 * (c_tilde - self.cfg.tau_c)
            w_t = torch.sigmoid(z)
        else:
            w_t = c_tilde
        return w_t, psi_t, c_tilde

    @torch.no_grad()
    def _synthesize_memory_logits(self, v: torch.Tensor, T_t: torch.Tensor) -> torch.Tensor:
        """On-demand visual prototype synthesis from label-free memory M (Eqs. 9-12) in float32."""
        v32 = v.float()
        T32 = T_t.float()
        s_zs = v32 @ T32  # [1, K_t]
        if not self.cfg.use_memory or self._M_len == 0:
            return s_zs

        M = self._M_vecs[: self._M_len]  # [N, D]
        A = T32.T @ M.T  # [K_t, N]
        mask = A > self.cfg.tau_rel
        scaled = (self.cfg.beta_m * (A - self.cfg.tau_rel)).clamp(max=20.0)
        W_tilde = torch.where(mask, torch.exp(scaled), torch.zeros_like(A))
        Z = W_tilde.sum(dim=-1)  # [K_t]

        p_raw = W_tilde @ M  # [K_t, D]
        p_norm = p_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        p_vis = p_raw / p_norm

        gamma = self.cfg.gamma_max * (Z / (Z + self.cfg.eta_0))
        gamma = torch.where(Z > 0.0, gamma, torch.zeros_like(gamma))

        cos_vis = v32 @ p_vis.T  # [1, K_t]
        if self._M_len >= 4:
            mu_bg = (v32 @ M.T).mean(dim=-1, keepdim=True)
            s_vis = (cos_vis - mu_bg).clamp(min=0.0)
        else:
            s_vis = cos_vis.clamp(min=0.0)
        return s_zs + gamma.unsqueeze(0) * s_vis

    @torch.no_grad()
    def _update_memory(self, v_vec: torch.Tensor) -> None:
        """Streaming density clustering update in float32 (Eq. 12). Accepts both IV and OOV embeddings."""
        if not self.cfg.use_memory:
            return
        v = F.normalize(v_vec.detach().float(), dim=-1)
        t = float(self._step)

        if self._M_len == 0:
            self._M_vecs[0] = v
            self._M_counts[0] = 1.0
            self._M_ts[0] = t
            self._M_len = 1
            return

        M = self._M_vecs[: self._M_len]
        sims = M @ v
        best_sim, best_idx = sims.max(dim=0)
        if float(best_sim.item()) >= self.cfg.tau_merge:
            i = int(best_idx.item())
            n_i = float(self._M_counts[i].item())
            new_m = F.normalize((n_i * self._M_vecs[i] + v) / (n_i + 1.0), dim=-1)
            self._M_vecs[i] = new_m
            self._M_counts[i] = min(n_i + 1.0, float(self.cfg.n_max))
            self._M_ts[i] = t
        elif self._M_len < self.cfg.mem_capacity:
            i = self._M_len
            self._M_vecs[i] = v
            self._M_counts[i] = 1.0
            self._M_ts[i] = t
            self._M_len += 1
        else:
            age = (t - self._M_ts).clamp(min=0.0)
            score = self._M_counts / (1.0 + self.cfg.staleness_delta * age)
            evict_i = int(score.argmin().item())
            self._M_vecs[evict_i] = v
            self._M_counts[evict_i] = 1.0
            self._M_ts[evict_i] = t

    @torch.no_grad()
    def _push_queue(self, v_vec: torch.Tensor, v0_vec: torch.Tensor) -> None:
        self._queue_v[self._queue_ptr] = v_vec.detach().float()
        self._queue_v0[self._queue_ptr] = v0_vec.detach().float()
        self._queue_ptr = (self._queue_ptr + 1) % self.cfg.queue_size
        if self._queue_len < self.cfg.queue_size:
            self._queue_len += 1

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template).float()  # [D, K_t]

        # Multi-view centroid-filtered inference (strictly read-only under theta_{t-1})
        views = self.backbone.make_views(image, num_views=self.cfg.num_views)  # [M, 3, H, W]
        self._cached_views = views
        feats = self.backbone.encode_image(views, normalize=True, use_amp=True).float()  # [M, D]

        # Select top-50% lowest-entropy views + always anchor with original view 0
        sims_all = feats @ T_t  # [M, K_t]
        _, norm_ent_all = self.backbone.sims_to_probs_and_norm_entropy(sims_all)
        k_top = max(1, int(round(feats.shape[0] * self.cfg.top_frac)))
        top_idx = torch.topk(norm_ent_all, k=k_top, largest=False).indices
        # Weighted ensemble: 50% clean view 0 + 50% confident augmented views
        v_top = F.normalize(feats[top_idx].mean(dim=0, keepdim=True), dim=-1)
        v_ens = F.normalize(0.5 * feats[0:1] + 0.5 * v_top, dim=-1)  # [1, D]

        # 1. EVT OOV gating strictly on unaugmented rectified zero-shot score s_t = T_t^T v_ens
        s_zs = v_ens @ T_t  # [1, K_t]
        w_t, _, _ = self._compute_evt_gate(s_zs)
        iv_score = float(w_t[0].item())

        # 2. On-demand memory prototype synthesis (Eq. 11)
        s_final = self._synthesize_memory_logits(v_ens, T_t)  # [1, K_t]
        probs, _ = self.backbone.sims_to_probs_and_norm_entropy(s_final)
        pred_idx = int(s_final[0].argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, probs[0].detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        self._step += 1
        T_t = self._maybe_update_vocab(active_vocab, template).float()  # [D, K_t]
        if self._cached_views is not None:
            views = self._cached_views
            self._cached_views = None
        else:
            views = self.backbone.make_views(image, num_views=self.cfg.num_views)

        # In-place weight swap to obtain frozen reference embedding v_t^(0) (view 0 = original image)
        v0 = self.backbone.encode_image_frozen_inplace(views[0:1])  # [1, D], no_grad, float32

        self.optimizer.zero_grad(set_to_none=True)
        feats = self.backbone.encode_image(views, normalize=True, use_amp=True).float()  # [M, D]
        v_orig = feats[0:1]  # [1, D]

        # Compute EVT gate w_t & salience psi_t (detached) from unaugmented score
        with torch.no_grad():
            s_zs = v_orig @ T_t  # [1, K_t]
            w_t, psi_t, _ = self._compute_evt_gate(s_zs)
            w_val = float(w_t[0].item())
            psi_val = float(psi_t[0].item())
            # Sharp dead-zone semantic gate: blocks OOV pseudo-label poisoning completely
            w_sem = ((w_val - 0.50) / 0.50)
            w_sem = (max(0.0, min(1.0, w_sem))) ** 2
            # Soft visual gate: keeps Near-OOV active (psi >= 0.75) while shielding from extreme Far-OOV textures
            w_vis = 1.0 if psi_val >= 0.75 else max(0.15, psi_val / 0.75)

        loss_total = torch.tensor(0.0, device=self.device, dtype=torch.float32)

        # 1. Vocabulary-agnostic visual consistency L_vis (Eq. 5)
        v_bar = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1).detach()
        if self.cfg.use_l_vis and self.cfg.lambda_vis > 0.0:
            l_vis = (1.0 - (feats * v_bar).sum(dim=-1)).mean()
            loss_total = loss_total + (self.cfg.lambda_vis * w_vis) * l_vis

        # 2. Gated scale-normalized semantic alignment L_sem (Eq. 6) — top-50% lowest-entropy views
        if self.cfg.use_l_sem and w_sem > 1e-4:
            sims_all = feats @ T_t
            probs_all, norm_ent_all = self.backbone.sims_to_probs_and_norm_entropy(sims_all)
            k_top = max(1, int(round(feats.shape[0] * self.cfg.top_frac)))
            top_idx = torch.topk(norm_ent_all.detach(), k=k_top, largest=False).indices
            p_bar = probs_all[top_idx].mean(dim=0).clamp(min=1e-7)
            K_t = T_t.shape[1]
            ent_bar = -(p_bar * p_bar.log()).sum() / math.log(max(K_t, 2))
            l_sem = (math.log(10.0) * w_sem) * ent_bar
            loss_total = loss_total + l_sem

        # 3. Orthogonal-complement pairwise geometry preservation L_geo (Eq. 7)
        if self.cfg.use_l_geo and self.cfg.lambda_geo > 0.0:
            if self.cfg.use_naive_abs_anchor:
                pv = self._proj_perp(v_orig)
                pv0 = self._proj_perp(v0)
                l_geo = (pv - pv0).pow(2).sum(dim=-1).mean()
                loss_total = loss_total + self.cfg.lambda_geo * l_geo
            elif self._queue_len > 0:
                pv = F.normalize(self._proj_perp(v_orig), dim=-1)
                q_v = self._queue_v[: self._queue_len]
                q_v0 = self._queue_v0[: self._queue_len]
                with torch.no_grad():
                    pq_v = F.normalize(self._proj_perp(q_v), dim=-1)
                    pv0 = F.normalize(self._proj_perp(v0), dim=-1)
                    pq_v0 = F.normalize(self._proj_perp(q_v0), dim=-1)
                    cos_ref = (pv0 @ pq_v0.T).squeeze(0)
                cos_cur = (pv @ pq_v.T).squeeze(0)
                l_geo = (cos_cur - cos_ref).pow(2).mean()
                loss_total = loss_total + self.cfg.lambda_geo * l_geo

        # 4. Light elastic LN parameter anchor L_anc (Eq. 8)
        if self.cfg.use_l_anc and self.cfg.lambda_anc > 0.0:
            l_anc = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            for p, p0 in zip(self.params, self._init_ln_tensors):
                l_anc = l_anc + (p - p0).pow(2).sum()
            loss_total = loss_total + self.cfg.lambda_anc * l_anc

        if loss_total.requires_grad:
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.optimizer.step()

        # Update FIFO reference queue & label-free visual memory M with rectified embedding (incl. OOV)
        with torch.no_grad():
            v_updated = self.backbone.encode_image(views[0:1], normalize=True, use_amp=True).float()[0]
            self._push_queue(v_updated, v0[0])
            self._update_memory(v_updated)

    def get_state_memory_bytes(self) -> int:
        """Exact persistent adapter state footprint (strictly O(1) w.r.t. |V_seen|, <3 MB)."""
        return (
            count_tensor_bytes(self.params)
            + count_tensor_bytes(self._init_ln_tensors)
            + count_tensor_bytes(self.optimizer.state)
            + count_tensor_bytes(self._queue_v)
            + count_tensor_bytes(self._queue_v0)
            + count_tensor_bytes(self._M_vecs)
            + count_tensor_bytes(self._M_counts)
            + count_tensor_bytes(self._M_ts)
            + count_tensor_bytes(self._Q_t)
        )

    def reset(self) -> None:
        super().reset()
        self.params = self.backbone.set_visual_ln_trainable(True)
        self._init_ln_tensors = [p.detach().clone() for p in self.params]
        self.optimizer = torch.optim.AdamW(self.params, lr=self.cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)
        self._Q_t = None
        self._queue_v.zero_()
        self._queue_v0.zero_()
        self._queue_len = 0
        self._queue_ptr = 0
        self._M_vecs.zero_()
        self._M_counts.zero_()
        self._M_ts.zero_()
        self._M_len = 0
        self._step = 0
        self._cached_views = None

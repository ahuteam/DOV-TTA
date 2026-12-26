"""Stateless / Inference-Only TTA baselines: Frozen CLIP, ZERO (NeurIPS'24), Panda (AAAI'26)."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .dov_base import BackboneWrapper, DynamicOVAdapter


class FrozenCLIPAdapter(DynamicOVAdapter):
    """Zero-shot Frozen VLM lower bound."""

    def __init__(self, backbone: BackboneWrapper, oov_threshold: float = -1e9):
        super().__init__(backbone, oov_threshold=oov_threshold)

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
        return None


class ZEROAdapter(DynamicOVAdapter):
    """ZERO (NeurIPS'24): Zero-temperature multi-view confidence-filtered voting."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        num_views: int = 16,
        top_frac: float = 0.25,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.num_views = num_views
        self.top_frac = top_frac

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        views = self.backbone.make_views(image, num_views=self.num_views)  # [M, 3, H, W]
        feats = self.backbone.encode_image(views, normalize=True, use_amp=True)  # [M, D]
        sims = feats @ T_t  # [M, K]
        probs, norm_ent = self.backbone.sims_to_probs_and_norm_entropy(sims)  # [M, K], [M]

        k_sel = max(1, int(round(self.num_views * self.top_frac)))
        top_idx = torch.topk(norm_ent, k=k_sel, largest=False).indices
        sel_probs = probs[top_idx]  # [k_sel, K]

        # Zero-temperature vote (one-hot votes averaged across confident views) + tie-break via mean prob
        votes = F.one_hot(sel_probs.argmax(dim=-1), num_classes=T_t.shape[1]).float().mean(dim=0)
        mean_probs = sel_probs.mean(dim=0)
        combined = votes + 0.01 * mean_probs
        combined = combined / (combined.sum() + 1e-8)

        iv_score = float((1.0 - norm_ent[top_idx].mean()).item())
        pred_idx = int(combined.argmax().item())
        if iv_score < self.oov_threshold:
            pred_idx = -1
        return pred_idx, iv_score, mean_probs.detach().cpu()

    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        return None


class PandaAdapter(DynamicOVAdapter):
    """Panda (AAAI'26): Test-Time Adaptation with Negative Data Augmentation (Patch-Shuffling Debiasing)."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        num_neg: int = 8,
        grid_size: int = 4,
        alpha: float = 0.25,
        oov_threshold: float = -1e9,
    ):
        super().__init__(backbone, oov_threshold=oov_threshold)
        self.num_neg = num_neg
        self.grid_size = grid_size
        self.alpha = alpha

    @staticmethod
    def _patch_shuffle(x: torch.Tensor, grid_size: int, num_neg: int) -> torch.Tensor:
        """Create num_neg patch-shuffled negative augmentations from x of shape [1, C, H, W]."""
        _, C, H, W = x.shape
        ph, pw = H // grid_size, W // grid_size
        # Crop to exact multiple if needed
        x_crop = x[:, :, : ph * grid_size, : pw * grid_size]
        # [1, C, G, ph, G, pw] -> [G*G, C, ph, pw]
        patches = (
            x_crop.view(1, C, grid_size, ph, grid_size, pw)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(grid_size * grid_size, C, ph, pw)
        )
        n_patches = grid_size * grid_size
        negs = []
        for _ in range(num_neg):
            perm = torch.randperm(n_patches, device=x.device)
            shuf = (
                patches[perm]
                .view(grid_size, grid_size, C, ph, pw)
                .permute(2, 0, 3, 1, 4)
                .reshape(1, C, ph * grid_size, pw * grid_size)
            )
            if shuf.shape[-2] != H or shuf.shape[-1] != W:
                shuf = F.interpolate(shuf, size=(H, W), mode="bilinear", align_corners=False)
            negs.append(shuf)
        return torch.cat(negs, dim=0)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        T_t = self._maybe_update_vocab(active_vocab, template)  # [D, K]
        x = self.backbone.preprocess_image(image)  # [1, 3, H, W]
        x_neg = self._patch_shuffle(x, self.grid_size, self.num_neg)  # [N_neg, 3, H, W]
        batch = torch.cat([x, x_neg], dim=0)
        feats = self.backbone.encode_image(batch, normalize=True, use_amp=True)  # [1+N_neg, D]
        v_pos = feats[0:1]
        v_neg = F.normalize(feats[1:].mean(dim=0, keepdim=True), dim=-1)
        # Debias visual feature by subtracting patch-shuffled domain/texture bias
        v_debias = F.normalize(v_pos - self.alpha * v_neg, dim=-1)

        sims = v_debias @ T_t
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
        return None

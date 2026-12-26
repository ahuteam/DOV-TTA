"""Unified DynamicOVAdapter interface and OpenCLIP/SigLIP multi-backbone wrapper."""
from __future__ import annotations

import abc
import math
import os
from typing import Dict, List, Optional, Tuple

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from PIL import Image


def load_backbone_config(backbone_key: str, cfg_path: Optional[str] = None) -> dict:
    if cfg_path is None:
        cfg_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "backbones.yaml",
        )
    with open(cfg_path, "r") as f:
        data = yaml.safe_load(f)
    if backbone_key not in data["backbones"]:
        raise ValueError(f"Unknown backbone '{backbone_key}'. Available: {list(data['backbones'].keys())}")
    return data["backbones"][backbone_key]


class BackboneWrapper(nn.Module):
    """Unified wrapper over OpenAI CLIP, OpenCLIP, and SigLIP via open_clip."""

    def __init__(self, backbone_key: str = "clip_vit_b16", device: str = "cuda"):
        super().__init__()
        self.backbone_key = backbone_key
        self.cfg = load_backbone_config(backbone_key)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.loss_type = self.cfg["loss_type"]  # "softmax" or "sigmoid"
        self.embed_dim = int(self.cfg["embed_dim"])

        model_name = self.cfg["model_name"]
        pretrained = self.cfg.get("pretrained", None)
        if pretrained:
            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        else:
            model, _, preprocess = open_clip.create_model_and_transforms(model_name)

        self.model = model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.preprocess = preprocess

        # Determine image size & normalization from preprocess
        self.image_size = 224
        self.mean = (0.48145466, 0.4578275, 0.40821073)
        self.std = (0.26862954, 0.26130258, 0.27577711)
        if hasattr(preprocess, "transforms"):
            for tr in preprocess.transforms:
                if isinstance(tr, T.Normalize):
                    self.mean = tuple(tr.mean)
                    self.std = tuple(tr.std)
                elif isinstance(tr, T.CenterCrop):
                    sz = tr.size
                    self.image_size = sz[0] if isinstance(sz, (tuple, list)) else int(sz)

        self.aug_transform = T.Compose([
            T.RandomResizedCrop(self.image_size, scale=(0.65, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=self.mean, std=self.std),
        ])

        # Cache initial visual LayerNorm state (<0.5 MB) for in-place swapping / reset
        self._init_visual_ln_state: Dict[str, torch.Tensor] = self.clone_visual_ln_state()
        # Cache text embeddings by (template, tuple(vocab))
        self._text_cache: Dict[Tuple[str, Tuple[str, ...]], torch.Tensor] = {}

    def get_logit_scale_and_bias(self) -> Tuple[float, float]:
        scale = float(self.model.logit_scale.exp().item()) if hasattr(self.model, "logit_scale") else 100.0
        bias = float(self.model.logit_bias.item()) if hasattr(self.model, "logit_bias") and self.model.logit_bias is not None else 0.0
        return scale, bias

    def preprocess_image(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            if image.ndim == 3:
                return image.unsqueeze(0).to(self.device)
            return image.to(self.device)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.preprocess(image).unsqueeze(0).to(self.device)

    def make_views(self, image: Image.Image | torch.Tensor, num_views: int = 8) -> torch.Tensor:
        """Create M views: view 0 is deterministic clean preprocess, views 1..M-1 are mild crops/flips."""
        if isinstance(image, torch.Tensor):
            base = image.unsqueeze(0) if image.ndim == 3 else image
            base = base.to(self.device)
            if num_views <= 1:
                return base
            views = [base]
            for _ in range(num_views - 1):
                # Mild tensor-level flip + random crop resize
                v = base.clone()
                if torch.rand(1).item() < 0.5:
                    v = torch.flip(v, dims=[-1])
                h, w = v.shape[-2], v.shape[-1]
                ch = int(h * (0.8 + 0.2 * torch.rand(1).item()))
                cw = int(w * (0.8 + 0.2 * torch.rand(1).item()))
                top = torch.randint(0, max(1, h - ch + 1), (1,)).item()
                left = torch.randint(0, max(1, w - cw + 1), (1,)).item()
                v = F.interpolate(v[:, :, top:top + ch, left:left + cw], size=(h, w), mode="bilinear", align_corners=False)
                views.append(v)
            return torch.cat(views, dim=0)

        if image.mode != "RGB":
            image = image.convert("RGB")
        views = [self.preprocess(image)]
        for _ in range(max(0, num_views - 1)):
            views.append(self.aug_transform(image))
        return torch.stack(views, dim=0).to(self.device)

    def encode_image(self, images: torch.Tensor, normalize: bool = True, use_amp: bool = True) -> torch.Tensor:
        if use_amp and self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feats = self.model.encode_image(images)
        else:
            feats = self.model.encode_image(images)
        feats = feats.float()
        if normalize:
            feats = F.normalize(feats, dim=-1)
        return feats

    @torch.no_grad()
    def encode_text(self, vocab: List[str], template: str = "a photo of a {}.") -> torch.Tensor:
        """Return unit-normalized float32 text prototypes T of shape [D, K]."""
        key = (template, tuple(vocab))
        if key in self._text_cache:
            return self._text_cache[key]

        if template:
            prompts = [template.format(c.replace("_", " ")) for c in vocab]
        else:
            prompts = [c.replace("_", " ") for c in vocab]

        tokens = self.tokenizer(prompts).to(self.device)
        # Chunk text encoding if vocab is very large (e.g., 5,000)
        chunks = []
        chunk_size = 256
        for i in range(0, len(prompts), chunk_size):
            tok_chunk = tokens[i:i + chunk_size]
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    tf = self.model.encode_text(tok_chunk)
            else:
                tf = self.model.encode_text(tok_chunk)
            tf = F.normalize(tf.float(), dim=-1)
            chunks.append(tf)
        text_feats = torch.cat(chunks, dim=0).T.contiguous()  # [D, K], float32
        if len(self._text_cache) > 64:
            self._text_cache.clear()
        self._text_cache[key] = text_feats
        return text_feats

    def sims_to_logits(self, sims: torch.Tensor) -> torch.Tensor:
        scale, bias = self.get_logit_scale_and_bias()
        if self.loss_type == "sigmoid":
            return sims * scale + bias
        return sims * scale

    def sims_to_probs_and_norm_entropy(self, sims: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (probs [B, K], normalized_entropy [B]) in float32 for both Softmax and Sigmoid VLMs."""
        sims = sims.float()
        K = sims.shape[-1]
        logits = self.sims_to_logits(sims)
        if self.loss_type == "sigmoid":
            q = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
            h_bin = -(q * torch.log(q) + (1.0 - q) * torch.log(1.0 - q))
            norm_ent = h_bin.mean(dim=-1) / math.log(2.0)
            probs = q / (q.sum(dim=-1, keepdim=True) + 1e-8)
            return probs, norm_ent
        else:
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            ent = -(probs * log_probs).sum(dim=-1)
            norm_ent = ent / math.log(max(K, 2))
            return probs, norm_ent

    def get_visual_ln_params(self) -> List[nn.Parameter]:
        params = []
        for _, m in self.model.visual.named_modules():
            if isinstance(m, nn.LayerNorm):
                for name, p in m.named_parameters(recurse=False):
                    if name in ("weight", "bias"):
                        params.append(p)
        return params

    def set_visual_ln_trainable(self, trainable: bool = True) -> List[nn.Parameter]:
        self.model.requires_grad_(False)
        params = self.get_visual_ln_params()
        for p in params:
            p.requires_grad_(trainable)
        return params

    def clone_visual_ln_state(self) -> Dict[str, torch.Tensor]:
        state = {}
        for name, m in self.model.visual.named_modules():
            if isinstance(m, nn.LayerNorm):
                for pname, p in m.named_parameters(recurse=False):
                    if pname in ("weight", "bias"):
                        state[f"{name}.{pname}"] = p.detach().clone()
        return state

    @torch.no_grad()
    def load_visual_ln_state(self, state: Dict[str, torch.Tensor]) -> None:
        for name, m in self.model.visual.named_modules():
            if isinstance(m, nn.LayerNorm):
                for pname, p in m.named_parameters(recurse=False):
                    key = f"{name}.{pname}"
                    if key in state:
                        p.copy_(state[key])

    @torch.no_grad()
    def reset_visual_ln(self) -> None:
        self.load_visual_ln_state(self._init_visual_ln_state)

    @torch.no_grad()
    def encode_image_frozen_inplace(self, images: torch.Tensor) -> torch.Tensor:
        """Temporarily swap visual LN to initial weights in-place, run no_grad forward, swap back."""
        cur_state = self.clone_visual_ln_state()
        self.load_visual_ln_state(self._init_visual_ln_state)
        try:
            feats = self.encode_image(images, normalize=True, use_amp=True)
        finally:
            self.load_visual_ln_state(cur_state)
        return feats


def count_tensor_bytes(obj) -> int:
    """Recursively count unique tensor storage bytes inside a Python object (adapter state)."""
    seen = set()
    total = 0

    def _walk(x):
        nonlocal total
        if isinstance(x, torch.Tensor):
            ptr = x.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += x.numel() * x.element_size()
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                _walk(v)

    _walk(obj)
    return total


class DynamicOVAdapter(abc.ABC):
    """Strict causal predict-then-adapt interface for all DOV-TTA methods."""

    def __init__(self, backbone: BackboneWrapper, oov_threshold: float = -1e9):
        self.backbone = backbone
        self.device = backbone.device
        self.oov_threshold = oov_threshold
        self._prev_vocab_key: Optional[Tuple[str, Tuple[str, ...]]] = None
        self._active_vocab: List[str] = []
        self._active_template: str = "a photo of a {}."
        self._T_t: Optional[torch.Tensor] = None  # [D, K_t]

    def _maybe_update_vocab(self, active_vocab: List[str], template: str) -> torch.Tensor:
        key = (template, tuple(active_vocab))
        if key != self._prev_vocab_key or self._T_t is None:
            self._prev_vocab_key = key
            self._active_vocab = list(active_vocab)
            self._active_template = template
            self._T_t = self.on_vocab_change(active_vocab, template)
        return self._T_t

    def on_vocab_change(self, active_vocab: List[str], template: str) -> torch.Tensor:
        """Encode new active vocabulary into unit-normalized text prototypes [D, K_t]."""
        return self.backbone.encode_text(active_vocab, template)

    @abc.abstractmethod
    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> Tuple[int, float, torch.Tensor]:
        """Read-only causal prediction.

        Returns:
            pred_idx: int in [0, K_t - 1], or -1 if rejected as OOV.
            iv_score: float continuous in-vocabulary confidence score (higher = more likely IV).
            probs: torch.Tensor of shape [K_t] on CPU (float32).
        """

    @abc.abstractmethod
    def adapt(
        self,
        image: Image.Image | torch.Tensor,
        active_vocab: List[str],
        template: str = "a photo of a {}.",
    ) -> None:
        """Online adaptation step called strictly AFTER predict(). Must NOT receive ground truth or boundary signals."""

    @torch.no_grad()
    def evaluate_probe(self, probe_loader, probe_text_feats: torch.Tensor) -> float:
        """Zero-side-effect evaluation of zero-shot accuracy on held-out OV-Probe."""
        correct = 0
        total = 0
        T_probe = probe_text_feats.to(self.device).float()  # [D, K_probe]
        was_training = self.backbone.model.training
        self.backbone.model.eval()
        try:
            for images, targets in probe_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                feats = self.backbone.encode_image(images, normalize=True, use_amp=True)
                sims = feats @ T_probe
                preds = sims.argmax(dim=-1)
                correct += int((preds == targets).sum().item())
                total += int(targets.numel())
        finally:
            if was_training:
                self.backbone.model.train()
        return 100.0 * correct / max(total, 1)

    def get_state_memory_bytes(self) -> int:
        """Return exact byte footprint of adapter-specific persistent state (excluding frozen backbone weights)."""
        return 0

    def reset(self) -> None:
        """Reset adapter state and visual LayerNorm to initial frozen state."""
        self.backbone.reset_visual_ln()
        self._prev_vocab_key = None
        self._T_t = None

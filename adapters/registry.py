"""Adapter factory registry for all 16 baselines + Frozen CLIP + SPAR."""
from __future__ import annotations

from typing import Optional

from .dov_base import BackboneWrapper, DynamicOVAdapter
from .inference_only import FrozenCLIPAdapter, PandaAdapter, ZEROAdapter
from .openset_ood import CLIPTTAAdapter, DOCOAdapter, TALORAdapter, TTLAdapter
from .param_subspace import BATCLIPAdapter, BITTAAdapter, GOLDAdapter, TENTAdapter, TPTAdapter
from .spar import SPARAdapter, SPARConfig
from .state_cache import ADAPTAdapter, MOONAdapter, PTAAdapter, StatAAdapter, TDAAdapter


ALL_METHODS = [
    "frozen",
    "zero",
    "panda",
    "tpt",
    "tent",
    "batclip",
    "bitta",
    "gold",
    "tda",
    "stata",
    "adapt",
    "moon",
    "pta",
    "cliptta",
    "ttl",
    "doco",
    "talor",
    "spar",
]


def build_adapter(
    method: str,
    backbone: BackboneWrapper,
    oov_threshold: float = -1e9,
    spar_config: Optional[SPARConfig] = None,
    **kwargs,
) -> DynamicOVAdapter:
    m = method.lower()
    if m == "frozen":
        return FrozenCLIPAdapter(backbone, oov_threshold=oov_threshold)
    if m == "zero":
        return ZEROAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "panda":
        return PandaAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "tpt":
        return TPTAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "tent":
        return TENTAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "batclip":
        return BATCLIPAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "bitta":
        return BITTAAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "gold":
        return GOLDAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "tda":
        return TDAAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "stata":
        return StatAAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "adapt":
        return ADAPTAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "moon":
        return MOONAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "pta":
        return PTAAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "cliptta":
        return CLIPTTAAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "ttl":
        return TTLAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "doco":
        return DOCOAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "talor":
        return TALORAdapter(backbone, oov_threshold=oov_threshold, **kwargs)
    if m == "spar":
        cfg = spar_config if spar_config is not None else SPARConfig(**kwargs)
        adapter = SPARAdapter(backbone, config=cfg)
        adapter.oov_threshold = oov_threshold
        return adapter
    raise ValueError(f"Unknown method '{method}'. Available: {ALL_METHODS}")

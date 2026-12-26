"""Gate 3 Unit Tests: SPAR gradient isolation, O(1) state memory vs linear caches,
EVT OOV gating & memory activation, zero-side-effect probe evaluation, and multi-backbone sanity.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapters.dov_base import BackboneWrapper
from adapters.spar import SPARAdapter, SPARConfig
from adapters.state_cache import ADAPTAdapter, MOONAdapter, TDAAdapter


def _rand_pil(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8))


@pytest.fixture(scope="module")
def clip_b16():
    return BackboneWrapper("clip_vit_b16", device="cuda")


def test_1_only_visual_ln_has_gradients(clip_b16):
    clip_b16.reset_visual_ln()
    cfg = SPARConfig(num_views=4)
    spar = SPARAdapter(clip_b16, config=cfg)
    vocab = ["goldfish", "sports car", "coffee mug", "sunflower"]
    img = _rand_pil(1)

    # Clear all grads
    for p in clip_b16.model.parameters():
        p.grad = None

    spar.predict(img, vocab)
    spar.adapt(img, vocab)

    visual_ln_ids = {id(p) for p in clip_b16.get_visual_ln_params()}
    has_nonzero_ln = False
    for name, p in clip_b16.model.named_parameters():
        if id(p) in visual_ln_ids:
            assert p.requires_grad, f"Visual LN param {name} must require grad"
            if p.grad is not None and p.grad.abs().sum().item() > 0:
                has_nonzero_ln = True
        else:
            assert not p.requires_grad, f"Non-LN param {name} must be frozen"
            assert p.grad is None, f"Non-LN param {name} must have grad=None"
    assert has_nonzero_ln, "At least one visual LayerNorm parameter must receive non-zero gradients"


def test_2_constant_memory_5000_concepts_vs_linear_caches(clip_b16):
    clip_b16.reset_visual_ln()
    spar = SPARAdapter(clip_b16, config=SPARConfig(num_views=2))
    tda = TDAAdapter(clip_b16)
    moon = MOONAdapter(clip_b16)

    # Simulate feeding 5,000 distinct concepts into memory/caches directly
    D = clip_b16.embed_dim
    torch.manual_seed(0)
    for i in range(5000):
        v = torch.randn(D, device=clip_b16.device, dtype=torch.float32)
        v = v / v.norm()
        spar._step += 1
        spar._update_memory(v)

        ck = f"a photo of a synthetic_concept_{i}."
        tda.pos_cache[ck] = [(v.clone(), 0.1)]
        moon.vmf_state[ck] = {"R": v.clone(), "count": 1.0}

    spar_mb = spar.get_state_memory_bytes() / (1024 ** 2)
    tda_mb = tda.get_state_memory_bytes() / (1024 ** 2)
    moon_mb = moon.get_state_memory_bytes() / (1024 ** 2)

    assert spar_mb < 3.0, f"SPAR state memory must remain < 3.0 MB at 5k concepts, got {spar_mb:.3f} MB"
    assert tda_mb > 9.0, f"TDA dynamic cache must grow linearly with 5k concepts, got {tda_mb:.3f} MB"
    assert moon_mb > 9.0, f"MOON dynamic vMF dict must grow linearly with 5k concepts, got {moon_mb:.3f} MB"


def test_3_evt_oov_gate_and_first_step_memory_activation(clip_b16):
    clip_b16.reset_visual_ln()
    cfg = SPARConfig(num_views=2, tau_rel=0.05, use_memory=True)
    spar = SPARAdapter(clip_b16, config=cfg)
    vocab = ["goldfish", "sports car", "coffee mug", "sunflower", "volcano", "penguin"]
    T_t = spar._maybe_update_vocab(vocab, "a photo of a {}.")

    # Construct an IV similarity vector (strong peak on class 0) vs OOV similarity vector (flat background)
    s_iv = torch.tensor([[0.34, 0.18, 0.17, 0.16, 0.19, 0.18]], device=clip_b16.device)
    s_oov = torch.tensor([[0.19, 0.18, 0.17, 0.16, 0.185, 0.175]], device=clip_b16.device)
    w_iv, _, _ = spar._compute_evt_gate(s_iv)
    w_oov, _, _ = spar._compute_evt_gate(s_oov)
    assert float(w_iv[0]) > float(w_oov[0]) + 0.15, f"IV gate ({w_iv[0]:.3f}) must exceed OOV gate ({w_oov[0]:.3f})"

    # Test first-step activation: store a visual vector aligned with an OOV concept ("zebra"),
    # then immediately query a new vocab containing "zebra" and verify non-zero memory boost
    T_zebra = clip_b16.encode_text(["zebra"], "a photo of a {}.")[:, 0]
    spar._step += 1
    spar._update_memory(T_zebra)

    new_vocab = vocab + ["zebra"]
    T_new = spar._maybe_update_vocab(new_vocab, "a photo of a {}.")
    s_zs = T_zebra.unsqueeze(0) @ T_new
    s_fused = spar._synthesize_memory_logits(T_zebra.unsqueeze(0), T_new)
    delta_zebra = float((s_fused[0, -1] - s_zs[0, -1]).item())
    assert delta_zebra > 0.01, f"Newly activated concept must get immediate non-zero memory boost, got {delta_zebra}"


def test_4_and_5_probe_zero_side_effects_and_no_nan(clip_b16):
    clip_b16.reset_visual_ln()
    spar = SPARAdapter(clip_b16, config=SPARConfig(num_views=4))
    vocab = ["goldfish", "sports car", "coffee mug", "sunflower"]
    img = _rand_pil(7)

    pred, score, probs = spar.predict(img, vocab)
    assert not torch.isnan(probs).any() and not torch.isinf(probs).any()
    assert not np.isnan(score)
    spar.adapt(img, vocab)

    # Snapshot LN state, queue, and memory before evaluate_probe
    ln_before = {k: v.clone() for k, v in clip_b16.clone_visual_ln_state().items()}
    qv_before = spar._queue_v.clone()
    qv0_before = spar._queue_v0.clone()
    m_before = spar._M_vecs.clone()
    mc_before = spar._M_counts.clone()

    dummy_x = torch.randn(4, 3, 224, 224)
    dummy_y = torch.tensor([0, 1, 2, 3])
    probe_loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=2)
    probe_T = clip_b16.encode_text(vocab, "a photo of a {}.")
    acc = spar.evaluate_probe(probe_loader, probe_T)
    assert 0.0 <= acc <= 100.0

    # Bit-for-bit equality check
    ln_after = clip_b16.clone_visual_ln_state()
    for k in ln_before:
        assert torch.equal(ln_before[k], ln_after[k]), f"evaluate_probe mutated LN param {k}!"
    assert torch.equal(qv_before, spar._queue_v)
    assert torch.equal(qv0_before, spar._queue_v0)
    assert torch.equal(m_before, spar._M_vecs)
    assert torch.equal(mc_before, spar._M_counts)

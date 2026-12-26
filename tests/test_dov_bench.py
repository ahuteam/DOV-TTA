"""Gate 2 Unit Tests: DOV-Bench four-track streams, zero-leakage splits, determinism, and Near-OOV activation."""
from __future__ import annotations

import os
import sys
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dov_bench.loaders import SampleRecord
from dov_bench.splits_builder import build_wordnet_4slices, build_lexical_prompts, build_breeds_hierarchy
from dov_bench.streams import (
    build_ov_probe,
    build_track1_stream,
    build_track2_stream,
    build_track3_granularity_stream,
    build_track3_lexical_stream,
    build_track4_stream,
)


def _dummy_img(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def _make_synthetic_dataset(classnames, per_class=6, domain="clean"):
    recs = []
    idx = 0
    for lbl, cname in enumerate(classnames):
        for _ in range(per_class):
            recs.append(
                SampleRecord(
                    image=_dummy_img(idx),
                    label=lbl,
                    class_name=cname,
                    domain=domain,
                    concept_id=cname.lower().replace("_", " "),
                )
            )
            idx += 1
    return recs


SAMPLE_CLASSES = [
    "goldfish", "tiger shark", "bald eagle", "tree frog", "loggerhead turtle",
    "sports car", "airliner", "steam locomotive", "acoustic guitar", "binoculars",
    "coffee mug", "backpack", "umbrella", "wooden spoon", "table lamp",
    "strawberry", "broccoli", "mushroom", "sunflower", "volcano",
]


def test_track1_zero_slice_leakage_and_determinism():
    recs = _make_synthetic_dataset(SAMPLE_CLASSES, per_class=4)
    s1 = build_track1_stream(SAMPLE_CLASSES, recs, seed=42, num_slices=4)
    s2 = build_track1_stream(SAMPLE_CLASSES, recs, seed=42, num_slices=4)

    assert len(s1) == len(s2) and len(s1) > 0
    # Determinism check
    for a, b in zip(s1, s2):
        assert a["active_vocab"] == b["active_vocab"]
        assert a["gt_idx"] == b["gt_idx"]
        assert a["meta"]["concept_id"] == b["meta"]["concept_id"]

    # Zero leakage between slices
    ep_vocabs = {}
    for item in s1:
        ep = item["meta"]["episode_id"]
        ep_vocabs[ep] = set(item["active_vocab"])
    eps = sorted(ep_vocabs.keys())
    assert len(eps) >= 2
    for i in range(len(eps)):
        for j in range(i + 1, len(eps)):
            assert ep_vocabs[eps[i]].isdisjoint(ep_vocabs[eps[j]]), "Slice vocabularies must be disjoint!"


def test_ov_probe_zero_overlap():
    caltech = _make_synthetic_dataset(["accordion", "anchor", "goldfish", "camera", "chandelier", "cougar", "cup"], per_class=6)
    sun = _make_synthetic_dataset(["abbey", "airport", "sports car", "alley", "amphitheater"], per_class=6)
    exclude = {c.lower() for c in SAMPLE_CLASSES}
    loader, chosen = build_ov_probe(caltech, sun, exclude_concepts=exclude, preprocess=lambda im: np.asarray(im), num_classes=10, per_class=4, seed=0)
    assert len(chosen) > 0
    assert set(chosen).isdisjoint(exclude), "OV-Probe must have zero overlap with main test classes!"


def test_track2_dynamic_vocab_and_revisit():
    dom_recs = {
        "clipart": _make_synthetic_dataset(SAMPLE_CLASSES, per_class=5, domain="clipart"),
        "sketch": _make_synthetic_dataset(SAMPLE_CLASSES, per_class=5, domain="sketch"),
        "painting": _make_synthetic_dataset(SAMPLE_CLASSES, per_class=5, domain="painting"),
        "real": _make_synthetic_dataset(SAMPLE_CLASSES, per_class=5, domain="real"),
    }
    stream = build_track2_stream(dom_recs, overlap_rho=0.3, num_episodes=10, samples_per_episode=30, seed=1)
    assert len(stream) == 300
    for s in stream:
        assert 0 <= s["gt_idx"] < len(s["active_vocab"])
        assert not s["is_oov"]


def test_track3_granularity_and_lexical():
    recs = _make_synthetic_dataset(SAMPLE_CLASSES, per_class=5)
    c2f_map = {
        "animals": [0, 1, 2, 3, 4],
        "machines": [5, 6, 7, 8, 9],
        "objects": [10, 11, 12, 13, 14],
        "nature": [15, 16, 17, 18, 19],
    }
    s_c2f = build_track3_granularity_stream(SAMPLE_CLASSES, recs, c2f_map, direction="c2f", max_samples=80, seed=0)
    assert len(s_c2f[0]["active_vocab"]) == 4
    assert len(s_c2f[-1]["active_vocab"]) == 20

    s_f2c = build_track3_granularity_stream(SAMPLE_CLASSES, recs, c2f_map, direction="f2c", max_samples=80, seed=0)
    assert len(s_f2c[0]["active_vocab"]) == 20
    assert len(s_f2c[-1]["active_vocab"]) == 4

    s_lex = build_track3_lexical_stream(SAMPLE_CLASSES, recs, mode="synonym", max_samples=60, seed=0)
    assert s_lex[0]["active_vocab"] != s_lex[-1]["active_vocab"]
    assert s_lex[0]["prompt_template"] == ""


def test_track4_near_oov_activation_and_far_oov():
    recs = _make_synthetic_dataset(SAMPLE_CLASSES, per_class=10)
    s_near = build_track4_stream(SAMPLE_CLASSES, recs, oov_type="near", oov_ratio=0.3, max_samples=120, seed=0)
    mid = len(s_near) // 2
    first_half_oov = [x for x in s_near[:mid] if x["is_oov"]]
    second_half_act = [x for x in s_near[mid:] if x["meta"]["is_activated_oov"]]

    assert len(first_half_oov) > 0, "First half must contain Near-OOV samples"
    assert all(x["gt_idx"] == -1 for x in first_half_oov)
    assert len(second_half_act) > 0, "Second half must activate former Near-OOV concepts"
    assert all((not x["is_oov"]) and (0 <= x["gt_idx"] < len(x["active_vocab"])) for x in second_half_act)

    # Activated concepts must be absent from first-half vocab and present in second-half vocab
    v1 = set(s_near[0]["active_vocab"])
    v2 = set(s_near[-1]["active_vocab"])
    for x in second_half_act:
        act_name = x["active_vocab"][x["gt_idx"]]
        assert act_name not in v1
        assert act_name in v2

    # Far-OOV check
    far = _make_synthetic_dataset(["striped", "dotted", "banded", "braided"], per_class=10, domain="dtd")
    s_far = build_track4_stream(SAMPLE_CLASSES, recs, far_oov_records=far, oov_type="far", oov_ratio=0.25, corruption="fog", max_samples=80, seed=0)
    n_oov = sum(1 for x in s_far if x["is_oov"])
    assert 15 <= n_oov <= 25

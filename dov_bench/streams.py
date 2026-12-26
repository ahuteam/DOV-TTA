"""DOV-Bench deterministic 4-track causal stream generator (Sec. 2.1-2.2).

Every yielded sample obeys the strict causal contract:
  {
    "image": PIL.Image,
    "active_vocab": list[str],
    "prompt_template": str,
    "gt_idx": int,             # [0, K_t-1] or -1 if is_oov
    "is_oov": bool,
    "meta": {
        "concept_id": str,
        "is_new_class": bool,
        "is_revisit": bool,
        "is_activated_oov": bool,
        "episode_id": int,
        "domain_name": str,
        "coarse_id": int,
    }
  }
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .corruptions import apply_corruption
from .loaders import SampleRecord
from .splits_builder import build_breeds_hierarchy, build_lexical_prompts, build_wordnet_4slices


class ProbeImageDataset(Dataset):
    def __init__(self, records: List[SampleRecord], label_map: Dict[str, int], preprocess):
        self.records = records
        self.label_map = label_map
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img = rec.image.convert("RGB")
        return self.preprocess(img), self.label_map[rec.concept_id]


def build_ov_probe(
    caltech_records: List[SampleRecord],
    sun_records: Optional[List[SampleRecord]],
    exclude_concepts: set[str],
    preprocess,
    num_classes: int = 100,
    per_class: int = 20,
    seed: int = 0,
    batch_size: int = 64,
) -> Tuple[DataLoader, List[str]]:
    """Construct fixed OV-Probe (up to 100 clean classes x 20 images) strictly disjoint from exclude_concepts."""
    by_concept: Dict[str, List[SampleRecord]] = {}
    for rec in caltech_records:
        cid = rec.concept_id.strip().lower()
        if cid not in exclude_concepts and cid not in ("background_google", "background google"):
            by_concept.setdefault(cid, []).append(rec)
    if sun_records:
        for rec in sun_records:
            cid = rec.concept_id.strip().lower()
            if cid not in exclude_concepts and cid not in by_concept:
                by_concept.setdefault(cid, []).append(rec)

    eligible = sorted([cid for cid, recs in by_concept.items() if len(recs) >= 5])
    rng = random.Random(seed)
    rng.shuffle(eligible)
    chosen = sorted(eligible[:num_classes])

    probe_records: List[SampleRecord] = []
    label_map = {cid: i for i, cid in enumerate(chosen)}
    for cid in chosen:
        recs = list(by_concept[cid])
        rng.shuffle(recs)
        probe_records.extend(recs[:per_class])

    ds = ProbeImageDataset(probe_records, label_map, preprocess)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return loader, chosen


def _dirichlet_order(records: List[SampleRecord], alpha: float, seed: int) -> List[SampleRecord]:
    """Reorder records into a bursty non-i.i.d. stream via Dirichlet(alpha) block allocation."""
    rng = np.random.default_rng(seed)
    by_cls: Dict[int, List[SampleRecord]] = {}
    for r in records:
        by_cls.setdefault(r.label, []).append(r)
    for lst in by_cls.values():
        rng.shuffle(lst)

    classes = sorted(by_cls.keys())
    n_blocks = max(4, min(20, len(records) // 30))
    out: List[SampleRecord] = []
    # Allocate each class's samples across blocks via Dirichlet(alpha)
    blocks: List[List[SampleRecord]] = [[] for _ in range(n_blocks)]
    for c in classes:
        items = by_cls[c]
        props = rng.dirichlet(np.full(n_blocks, alpha))
        counts = rng.multinomial(len(items), props)
        pos = 0
        for b_idx, cnt in enumerate(counts):
            if cnt > 0:
                blocks[b_idx].extend(items[pos : pos + cnt])
                pos += cnt
    for blk in blocks:
        rng.shuffle(blk)
        out.extend(blk)
    return out


def build_track1_stream(
    classnames: List[str],
    records: List[SampleRecord],
    seed: int = 0,
    num_slices: int = 4,
    max_per_slice: Optional[int] = None,
    stream_order: str = "iid",
    dirichlet_alpha: float = 0.1,
    corruption: str = "clean",
) -> List[Dict[str, Any]]:
    """Track 1: 4 disjoint WordNet slices (or 2-slice 50/50 Base->Novel for fine-grained)."""
    rng = random.Random(seed)
    if num_slices == 4:
        slices = build_wordnet_4slices(classnames)
    else:
        all_idx = list(range(len(classnames)))
        rng.shuffle(all_idx)
        mid = len(all_idx) // 2
        slices = [sorted(all_idx[:mid]), sorted(all_idx[mid:])]

    by_lbl: Dict[int, List[SampleRecord]] = {}
    for r in records:
        by_lbl.setdefault(r.label, []).append(r)

    stream: List[Dict[str, Any]] = []
    seen_concepts: set[str] = set()
    for ep_id, sl_indices in enumerate(slices):
        sl_indices = [i for i in sl_indices if i in by_lbl]
        if not sl_indices:
            continue
        active_vocab = [classnames[i] for i in sl_indices]
        lbl_to_pos = {lbl: pos for pos, lbl in enumerate(sl_indices)}

        ep_recs: List[SampleRecord] = []
        for lbl in sl_indices:
            ep_recs.extend(by_lbl[lbl])

        if stream_order == "dirichlet":
            ep_recs = _dirichlet_order(ep_recs, alpha=dirichlet_alpha, seed=seed * 100 + ep_id)
        else:
            rng.shuffle(ep_recs)

        if max_per_slice is not None:
            ep_recs = ep_recs[:max_per_slice]

        for idx_in_ep, r in enumerate(ep_recs):
            img = apply_corruption(r.image, corruption, severity=5, seed=seed * 10000 + len(stream)) if corruption != "clean" else r.image
            is_new = ep_id >= 1  # Slices 2..4 (or Novel-Stream) measure FWT_ov
            seen_concepts.add(r.concept_id)
            stream.append({
                "image": img,
                "active_vocab": active_vocab,
                "prompt_template": "a photo of a {}.",
                "gt_idx": lbl_to_pos[r.label],
                "is_oov": False,
                "meta": {
                    "concept_id": r.concept_id,
                    "is_new_class": is_new,
                    "is_revisit": False,
                    "is_activated_oov": False,
                    "episode_id": ep_id,
                    "domain_name": r.domain if corruption == "clean" else corruption,
                    "coarse_id": ep_id,
                },
            })
    return stream


def build_track2_stream(
    domain_records: Dict[str, List[SampleRecord]],
    overlap_rho: float = 0.3,
    num_episodes: int = 12,
    samples_per_episode: int = 120,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Track 2: Dynamic streaming vocabulary with variable K_t in [10, 100], controlled overlap rho,
    and cross-domain concept revisitation (is_revisit=True) after >= 3 episodes absent.
    """
    rng = random.Random(seed)
    domains = sorted(domain_records.keys())
    # Index by (domain, concept_id)
    by_dom_cls: Dict[str, Dict[str, List[SampleRecord]]] = {}
    concept_counts: Dict[str, int] = {}
    for d, recs in domain_records.items():
        dmap: Dict[str, List[SampleRecord]] = {}
        for r in recs:
            dmap.setdefault(r.concept_id, []).append(r)
        by_dom_cls[d] = dmap
        for cid in dmap:
            concept_counts[cid] = concept_counts.get(cid, 0) + 1

    # Prefer concepts present across multiple domains for cross-domain revisitation
    shared_concepts = sorted([c for c, cnt in concept_counts.items() if cnt >= min(2, len(domains))])
    all_concepts = sorted(concept_counts.keys())
    if len(shared_concepts) < 20:
        shared_concepts = all_concepts

    stream: List[Dict[str, Any]] = []
    prev_vocab: List[str] = []
    # Track last episode and domain where each concept appeared
    first_seen_domain: Dict[str, str] = {}
    last_seen_ep: Dict[str, int] = {}

    for ep_id in range(num_episodes):
        dom = domains[ep_id % len(domains)]
        avail = sorted(by_dom_cls[dom].keys())
        K_t = min(len(avail), rng.randint(15, min(80, max(15, len(avail)))))

        chosen: List[str] = []
        # 1. Enforce revisit concepts: concepts seen in a DIFFERENT domain >= 3 episodes ago
        revisit_cands = [
            c for c in avail
            if c in first_seen_domain
            and first_seen_domain[c] != dom
            and (ep_id - last_seen_ep.get(c, ep_id)) >= 3
            and c not in prev_vocab
        ]
        rng.shuffle(revisit_cands)

        # 2. Enforce overlap rho with prev_vocab
        n_keep = int(round(K_t * overlap_rho)) if prev_vocab else 0
        keep_cands = [c for c in prev_vocab if c in by_dom_cls[dom]]
        rng.shuffle(keep_cands)
        chosen.extend(keep_cands[:n_keep])

        # Add revisit concepts up to 35% of remaining slots
        rem = K_t - len(chosen)
        n_rev = min(len(revisit_cands), max(0, int(rem * 0.4)))
        chosen.extend(revisit_cands[:n_rev])

        # Fill remaining from fresh/other available concepts
        chosen_set = set(chosen)
        rest = [c for c in avail if c not in chosen_set and c not in prev_vocab]
        rng.shuffle(rest)
        chosen.extend(rest[: max(0, K_t - len(chosen))])
        if len(chosen) < K_t:
            extra = [c for c in avail if c not in set(chosen)]
            rng.shuffle(extra)
            chosen.extend(extra[: K_t - len(chosen)])

        active_vocab = sorted(chosen)
        vocab_map = {c: i for i, c in enumerate(active_vocab)}

        # Sample images for this episode
        pool: List[SampleRecord] = []
        for c in active_vocab:
            recs = list(by_dom_cls[dom][c])
            rng.shuffle(recs)
            pool.extend(recs[: max(2, samples_per_episode // max(len(active_vocab), 1) + 1)])
        rng.shuffle(pool)
        pool = pool[:samples_per_episode]

        for r in pool:
            cid = r.concept_id
            is_rev = (cid in first_seen_domain) and (first_seen_domain[cid] != dom) and ((ep_id - last_seen_ep.get(cid, ep_id)) >= 3)
            is_new = cid not in first_seen_domain
            stream.append({
                "image": r.image,
                "active_vocab": active_vocab,
                "prompt_template": "a photo of a {}.",
                "gt_idx": vocab_map[cid],
                "is_oov": False,
                "meta": {
                    "concept_id": cid,
                    "is_new_class": is_new,
                    "is_revisit": is_rev,
                    "is_activated_oov": False,
                    "episode_id": ep_id,
                    "domain_name": dom,
                    "coarse_id": 0,
                },
            })

        for c in active_vocab:
            if c not in first_seen_domain:
                first_seen_domain[c] = dom
            last_seen_ep[c] = ep_id
        prev_vocab = active_vocab

    return stream


def build_track3_granularity_stream(
    classnames: List[str],
    records: List[SampleRecord],
    coarse_to_fine: Dict[str, List[int]],
    direction: str = "c2f",
    max_samples: int = 2000,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Track 3 Granularity: Bidirectional Coarse->Fine (c2f) or Fine->Coarse (f2c) stream."""
    rng = random.Random(seed)
    coarse_names = sorted(coarse_to_fine.keys())
    fine_to_coarse_idx: Dict[int, int] = {}
    valid_fine: List[int] = []
    for c_idx, cname in enumerate(coarse_names):
        for f_idx in coarse_to_fine[cname]:
            if f_idx not in fine_to_coarse_idx:
                fine_to_coarse_idx[f_idx] = c_idx
                valid_fine.append(f_idx)

    valid_fine = sorted(valid_fine)
    fine_vocab = [classnames[i] for i in valid_fine]
    fine_lbl_to_pos = {lbl: pos for pos, lbl in enumerate(valid_fine)}

    filtered = [r for r in records if r.label in fine_to_coarse_idx]
    rng.shuffle(filtered)
    filtered = filtered[:max_samples]
    mid = len(filtered) // 2

    stream: List[Dict[str, Any]] = []
    for idx, r in enumerate(filtered):
        in_first_half = idx < mid
        use_coarse = in_first_half if direction == "c2f" else (not in_first_half)
        c_idx = fine_to_coarse_idx[r.label]
        if use_coarse:
            active_vocab = coarse_names
            gt_idx = c_idx
        else:
            active_vocab = fine_vocab
            gt_idx = fine_lbl_to_pos[r.label]

        stream.append({
            "image": r.image,
            "active_vocab": active_vocab,
            "prompt_template": "a photo of a {}.",
            "gt_idx": gt_idx,
            "is_oov": False,
            "meta": {
                "concept_id": r.concept_id,
                "is_new_class": not in_first_half,
                "is_revisit": False,
                "is_activated_oov": False,
                "episode_id": 0 if in_first_half else 1,
                "domain_name": r.domain,
                "coarse_id": c_idx,
            },
        })
    return stream


def build_track3_lexical_stream(
    classnames: List[str],
    records: List[SampleRecord],
    mode: str = "synonym",
    max_samples: int = 1500,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Track 3 Lexical Drift: Standard phrasing in first 50%, then switched to Synonym or Attribute."""
    rng = random.Random(seed)
    lex_map = build_lexical_prompts(classnames)
    std_vocab = [lex_map[c]["standard"] for c in classnames]
    alt_vocab = [lex_map[c][mode] for c in classnames]

    recs = list(records)
    rng.shuffle(recs)
    recs = recs[:max_samples]
    mid = len(recs) // 2

    stream: List[Dict[str, Any]] = []
    for idx, r in enumerate(recs):
        use_alt = idx >= mid
        stream.append({
            "image": r.image,
            "active_vocab": alt_vocab if use_alt else std_vocab,
            "prompt_template": "",  # Direct full prompt string
            "gt_idx": r.label,
            "is_oov": False,
            "meta": {
                "concept_id": r.concept_id,
                "is_new_class": use_alt,
                "is_revisit": False,
                "is_activated_oov": False,
                "episode_id": 1 if use_alt else 0,
                "domain_name": r.domain,
                "coarse_id": 0,
            },
        })
    return stream


def build_track4_stream(
    classnames: List[str],
    iv_records: List[SampleRecord],
    far_oov_records: Optional[List[SampleRecord]] = None,
    oov_type: str = "near",
    oov_ratio: float = 0.2,
    corruption: str = "clean",
    max_samples: int = 2000,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Track 4: Dynamic OOV & Concept Activation.
    - Near-OOV: 25% of classes held out in first half (t < T/2) as OOV, then formally activated
      into C_t in second half (t >= T/2) with is_activated_oov=True!
    - Far-OOV: Cross-dataset distractors (DTD/Places365) with matching visual corruption (DOCO protocol).
    """
    rng = random.Random(seed)
    all_lbls = sorted(set(r.label for r in iv_records))
    rng.shuffle(all_lbls)

    if oov_type == "near":
        n_hold = max(2, int(len(all_lbls) * 0.25))
        held_lbls = set(all_lbls[:n_hold])
        base_lbls = sorted(all_lbls[n_hold:])
        full_lbls = sorted(all_lbls)

        base_recs = [r for r in iv_records if r.label in set(base_lbls)]
        held_recs = [r for r in iv_records if r.label in held_lbls]
        rng.shuffle(base_recs)
        rng.shuffle(held_recs)

        half_n = max_samples // 2
        n_oov_h1 = int(round(half_n * oov_ratio))
        n_iv_h1 = half_n - n_oov_h1

        # First half: base_lbls are IV, held_lbls are Near-OOV
        h1_iv = base_recs[:n_iv_h1]
        h1_oov = held_recs[:n_oov_h1]
        h1_mix = [(r, False) for r in h1_iv] + [(r, True) for r in h1_oov]
        rng.shuffle(h1_mix)

        # Second half: held_lbls are ACTIVATED into C_t!
        h2_base = base_recs[n_iv_h1 : n_iv_h1 + (half_n - min(len(held_recs) - n_oov_h1, half_n // 2))]
        h2_act = held_recs[n_oov_h1 : n_oov_h1 + (half_n - len(h2_base))]
        h2_mix = [(r, False) for r in h2_base] + [(r, True) for r in h2_act]  # bool = is_activated
        rng.shuffle(h2_mix)

        base_vocab = [classnames[i] for i in base_lbls]
        base_map = {lbl: pos for pos, lbl in enumerate(base_lbls)}
        full_vocab = [classnames[i] for i in full_lbls]
        full_map = {lbl: pos for pos, lbl in enumerate(full_lbls)}

        stream: List[Dict[str, Any]] = []
        for r, is_oov in h1_mix:
            img = apply_corruption(r.image, corruption, severity=5, seed=seed * 10000 + len(stream)) if corruption != "clean" else r.image
            stream.append({
                "image": img,
                "active_vocab": base_vocab,
                "prompt_template": "a photo of a {}.",
                "gt_idx": -1 if is_oov else base_map[r.label],
                "is_oov": is_oov,
                "meta": {
                    "concept_id": r.concept_id,
                    "is_new_class": False,
                    "is_revisit": False,
                    "is_activated_oov": False,
                    "episode_id": 0,
                    "domain_name": corruption,
                    "coarse_id": 0,
                },
            })
        for r, is_act in h2_mix:
            img = apply_corruption(r.image, corruption, severity=5, seed=seed * 10000 + len(stream)) if corruption != "clean" else r.image
            stream.append({
                "image": img,
                "active_vocab": full_vocab,
                "prompt_template": "a photo of a {}.",
                "gt_idx": full_map[r.label],
                "is_oov": False,
                "meta": {
                    "concept_id": r.concept_id,
                    "is_new_class": is_act,
                    "is_revisit": False,
                    "is_activated_oov": is_act,
                    "episode_id": 1,
                    "domain_name": corruption,
                    "coarse_id": 0,
                },
            })
        return stream

    else:
        # Far-OOV: mix DTD/Places365 with matching corruption
        assert far_oov_records is not None and len(far_oov_records) > 0, "Far-OOV requires far_oov_records"
        iv_pool = list(iv_records)
        far_pool = list(far_oov_records)
        rng.shuffle(iv_pool)
        rng.shuffle(far_pool)

        n_oov = int(round(max_samples * oov_ratio))
        n_iv = max_samples - n_oov
        mix = [(r, False) for r in iv_pool[:n_iv]] + [(r, True) for r in far_pool[:n_oov]]
        rng.shuffle(mix)

        full_lbls = sorted(all_lbls)
        full_vocab = [classnames[i] for i in full_lbls]
        full_map = {lbl: pos for pos, lbl in enumerate(full_lbls)}

        stream = []
        for r, is_oov in mix:
            # Apply matching corruption to Far-OOV (DOCO protocol) and IV if needed
            img = apply_corruption(r.image, corruption, severity=5, seed=seed * 10000 + len(stream)) if corruption != "clean" else r.image
            stream.append({
                "image": img,
                "active_vocab": full_vocab,
                "prompt_template": "a photo of a {}.",
                "gt_idx": -1 if is_oov else full_map[r.label],
                "is_oov": is_oov,
                "meta": {
                    "concept_id": r.concept_id,
                    "is_new_class": False,
                    "is_revisit": False,
                    "is_activated_oov": False,
                    "episode_id": 0,
                    "domain_name": corruption,
                    "coarse_id": 0,
                },
            })
        return stream


def build_val_calib_stream(
    classnames: List[str],
    records: List[SampleRecord],
    max_samples: int = 1600,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Zero-leakage disjoint validation stream on ImageNet-V2 with held-out corruptions
    (Shot Noise & Motion Blur, Severity 5), combining vocab switch + 20% Near-OOV + activation.
    """
    # Split into Shot Noise (first half) and Motion Blur (second half) with Near-OOV & activation
    base_stream = build_track4_stream(
        classnames=classnames,
        iv_records=records,
        oov_type="near",
        oov_ratio=0.20,
        corruption="clean",
        max_samples=max_samples,
        seed=seed,
    )
    mid = len(base_stream) // 2
    for idx, sample in enumerate(base_stream):
        corr = "shot_noise" if idx < mid else "motion_blur"
        sample["image"] = apply_corruption(sample["image"], corr, severity=5, seed=seed * 10000 + idx)
        sample["meta"]["domain_name"] = corr
    return base_stream

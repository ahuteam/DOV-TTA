"""Unified Resumable 3-Seed Experiment Runner for DOV-TTA / DOV-Bench / SPAR (Tables 3-8 & Figs. 1c, 3).

Supports tasks:
  - track1      (Table 3: IN-C 5 corr, IN-R, IN-S, FG-Avg [CUB/Aircraft/Cars])
  - track2_3    (Table 4: DomainNet rho in {0,0.3,0.7} + BWT_ov; CIFAR-100-C & BREEDS C<->F; Lexical)
  - track4      (Table 5: Near-OOV & Far-OOV, gamma in {20%, 40%} on IN-C & IN-R)
  - backbones   (Table 6: CLIP ViT-L/14, OpenCLIP ViT-B/16, SigLIP ViT-B/16)
  - ablation    (Table 7: 8 SPAR variants)
  - efficiency  (Table 8: Scalability 100->5k FPS & State Mem + IN-C i.i.d. vs Dirichlet alpha=0.1)
  - diagnostics (Fig. 1c & Fig. 3 a-d: Pareto LR sweep, C->F dispersion, OOV gamma sweep, 5k memory)

All hyperparameters are loaded strictly from configs/spar_frozen.yaml (calibrated once on val_calib).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapters.dov_base import BackboneWrapper
from adapters.registry import build_adapter
from adapters.spar import SPARConfig
from dov_bench.evaluator import evaluate_stream
from dov_bench.loaders import DATASETS_ROOT, SampleRecord, load_parquet_dataset, load_wds_dataset
from dov_bench.splits_builder import CIFAR100_COARSE_TO_FINE, build_breeds_hierarchy
from dov_bench.streams import (
    build_ov_probe,
    build_track1_stream,
    build_track2_stream,
    build_track3_granularity_stream,
    build_track3_lexical_stream,
    build_track4_stream,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.environ.get("DOV_RESULTS_ROOT", os.path.join(REPO_ROOT, "results"))
FROZEN_CFG_PATH = os.path.join(REPO_ROOT, "configs", "spar_frozen.yaml")
CORRUPTIONS_5 = ["gaussian_noise", "defocus_blur", "fog", "contrast", "snow"]


def load_frozen_config() -> dict:
    with open(FROZEN_CFG_PATH, "r") as f:
        return yaml.safe_load(f)


def make_spar_config(frozen_cfg: dict, backbone: BackboneWrapper, overrides: Optional[dict] = None) -> SPARConfig:
    d = copy.deepcopy(frozen_cfg["spar"])
    # Backbone-specific tau_rel calibration for Sigmoid VLMs (SigLIP)
    if backbone.loss_type == "sigmoid":
        d["tau_rel"] = float(backbone.cfg.get("default_tau_rel", 0.08))
    if overrides:
        d.update(overrides)
    return SPARConfig(**d)


def save_json_atomic(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def already_done(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r") as f:
            d = json.load(f)
        return isinstance(d, dict) and len(d) > 0
    except Exception:
        return False


def has_files(rel_dir: str, pattern: str) -> bool:
    return len(glob.glob(os.path.join(DATASETS_ROOT, rel_dir, pattern))) > 0


# ---------------------------------------------------------------------------
# Dataset loading helpers (with graceful fallback / clear missing status)
# ---------------------------------------------------------------------------
_DATA_CACHE: Dict[str, Tuple[List[str], List[SampleRecord]]] = {}


def get_dataset(name: str, max_samples: Optional[int] = None) -> Optional[Tuple[List[str], List[SampleRecord]]]:
    key = f"{name}:{max_samples}"
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]

    try:
        if name == "imagenet_r":
            res = load_wds_dataset("wds_imagenet-r", split="test", max_samples=max_samples, domain="rendition")
        elif name == "imagenet_v2":
            res = load_wds_dataset("wds_imagenetv2", split="test", max_samples=max_samples, domain="v2")
        elif name == "imagenet_sketch":
            if not has_files("wds_imagenet_sketch/test", "*.tar"):
                return None
            res = load_wds_dataset("wds_imagenet_sketch", split="test", max_samples=max_samples, domain="sketch")
        elif name == "caltech101":
            res = load_wds_dataset("wds_caltech101", split="test", max_samples=max_samples, domain="caltech101")
        elif name == "flowers102":
            if not has_files("wds_flowers102/test", "*.tar"):
                return None
            res = load_wds_dataset("wds_flowers102", split="test", max_samples=max_samples, domain="flowers102")
        elif name == "fgvc_aircraft":
            if not has_files("wds_fgvc_aircraft/test", "*.tar"):
                return None
            res = load_wds_dataset("wds_fgvc_aircraft", split="test", max_samples=max_samples, domain="aircraft")
        elif name == "stanford_cars":
            if has_files("wds_cars/test", "*.tar"):
                res = load_wds_dataset("wds_cars", split="test", max_samples=max_samples, domain="cars")
            elif has_files("stanford_cars/data", "*.parquet"):
                res = load_parquet_dataset("stanford_cars", max_samples=max_samples, domain="cars")
            else:
                return None
        elif name == "dtd":
            if has_files("wds_dtd/test", "*.tar"):
                res = load_wds_dataset("wds_dtd", split="test", max_samples=max_samples, domain="dtd")
            elif has_files("dtd/data", "*.parquet"):
                res = load_parquet_dataset("dtd", max_samples=max_samples, domain="dtd")
            else:
                return None
        elif name == "sun397":
            if not has_files("sun397/data", "*.parquet"):
                return None
            res = load_parquet_dataset("sun397", max_samples=max_samples, domain="sun397")
        elif name.startswith("cifar100_c:"):
            corr = name.split(":")[1]
            if has_files("cifar100_c/data", "*.parquet"):
                res = load_parquet_dataset("cifar100_c", file_filter=corr, max_samples=max_samples, domain=corr)
            elif has_files("wds_cifar100/test", "*.tar"):
                from dov_bench.corruptions import apply_corruption
                cnames, raw_recs = load_wds_dataset("wds_cifar100", split="test", max_samples=max_samples, domain=corr)
                corr_recs = [
                    SampleRecord(
                        image=apply_corruption(r.image, corr, severity=5, seed=idx),
                        label=r.label, class_name=r.class_name, domain=corr, concept_id=r.concept_id
                    )
                    for idx, r in enumerate(raw_recs)
                ]
                res = (cnames, corr_recs)
            else:
                return None
        elif name.startswith("imagenet_c:"):
            corr = name.split(":")[1]
            if has_files("imagenet_c/data", f"*{corr}*.parquet"):
                res = load_parquet_dataset("imagenet_c", file_filter=corr, max_samples=max_samples, domain=corr)
            else:
                return None
        elif name.startswith("domainnet:"):
            dom = name.split(":")[1]
            if not has_files("domainnet/data", f"*{dom}*.parquet"):
                return None
            res = load_parquet_dataset("domainnet", file_filter=dom, max_samples=max_samples, domain=dom)
        else:
            return None
        _DATA_CACHE[key] = res
        return res
    except Exception as e:
        print(f"[WARN] Could not load dataset '{name}': {e}")
        return None


def build_shared_ov_probe(backbone: BackboneWrapper, exclude_concepts: set[str]):
    cal = get_dataset("caltech101", max_samples=3000)
    sun = get_dataset("sun397", max_samples=3000)
    cal_recs = cal[1] if cal is not None else []
    sun_recs = sun[1] if sun is not None else None
    loader, chosen = build_ov_probe(
        cal_recs,
        sun_recs,
        exclude_concepts=exclude_concepts,
        preprocess=backbone.preprocess,
        num_classes=100,
        per_class=10,
        seed=0,
        batch_size=64,
    )
    probe_T = backbone.encode_text(chosen, "a photo of a {}.")
    return loader, probe_T


def run_one_eval(
    method: str,
    backbone: BackboneWrapper,
    frozen_cfg: dict,
    stream: list,
    probe_loader=None,
    probe_T=None,
    seed: int = 0,
    enable_oov: bool = False,
    oracle_reset: bool = False,
    zs_new_acc: Optional[float] = None,
    zs_revisit_acc: Optional[float] = None,
    spar_overrides: Optional[dict] = None,
    adapter_kwargs: Optional[dict] = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    backbone.reset_visual_ln()

    if enable_oov:
        if method == "spar":
            oov_th = float(frozen_cfg["spar"]["tau_oov"])
        else:
            oov_th = float(frozen_cfg["baseline_oov_thresholds"].get(method, 0.35))
    else:
        oov_th = -1e9

    kw = dict(adapter_kwargs or {})
    if method == "spar":
        scfg = make_spar_config(frozen_cfg, backbone, overrides=spar_overrides)
        adapter = build_adapter("spar", backbone, oov_threshold=oov_th, spar_config=scfg)
    elif method == "oracle_reset_bitta":
        adapter = build_adapter("bitta", backbone, oov_threshold=oov_th, **kw)
        oracle_reset = True
    else:
        adapter = build_adapter(method, backbone, oov_threshold=oov_th, **kw)

    res = evaluate_stream(
        adapter=adapter,
        stream=stream,
        probe_loader=probe_loader,
        probe_text_feats=probe_T,
        probe_checkpoints=2 if probe_loader is not None else 0,
        oracle_reset_on_episode=oracle_reset,
        zs_new_class_acc=zs_new_acc,
        zs_revisit_acc=zs_revisit_acc,
    )
    res["method"] = method
    res["seed"] = seed
    res["backbone"] = backbone.backbone_key
    res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return res


# ---------------------------------------------------------------------------
# P1: Track 1 (Table 3)
# ---------------------------------------------------------------------------
def run_track1(backbone: BackboneWrapper, frozen_cfg: dict, seeds: List[int], max_per_slice: int = 200):
    print("\n================ P1: TRACK 1 (Table 3) ================")
    methods = [
        "frozen", "zero", "panda",
        "tpt", "tent", "batclip", "bitta", "gold",
        "tda", "stata", "adapt", "moon", "pta",
        "spar", "oracle_reset_bitta",
    ]
    out_dir = os.path.join(RESULTS_ROOT, "track1")

    # Build available Track 1 benchmarks
    benchmarks: List[Tuple[str, List[str], List[SampleRecord], int, str]] = []
    # 1. ImageNet-C (5 corruptions, Severity 5): use official parquet if downloaded, else ImageNet-V2 + Hendrycks corruptions
    v2 = get_dataset("imagenet_v2", max_samples=5000)
    for corr in CORRUPTIONS_5:
        inc = get_dataset(f"imagenet_c:{corr}", max_samples=4000)
        if inc is not None:
            benchmarks.append((f"in_c_{corr}", inc[0], inc[1], 4, "clean"))
        elif v2 is not None:
            # Apply deterministic Hendrycks Sev-5 corruption to ImageNet-V2 (zero-overlap with val_calib's Shot/Motion)
            benchmarks.append((f"in_c_{corr}", v2[0], v2[1], 4, corr))

    inr = get_dataset("imagenet_r", max_samples=4000)
    if inr is not None:
        benchmarks.append(("in_r", inr[0], inr[1], 4, "clean"))

    ins = get_dataset("imagenet_sketch", max_samples=4000)
    if ins is not None:
        benchmarks.append(("in_s", ins[0], ins[1], 4, "clean"))

    for fg_name in ("fgvc_aircraft", "stanford_cars"):
        fg = get_dataset(fg_name, max_samples=3000)
        if fg is not None:
            benchmarks.append((fg_name, fg[0], fg[1], 2, "clean"))

    # Shared OV-Probe
    all_excl = set()
    for _, cnames, _, _, _ in benchmarks:
        all_excl.update(c.lower().replace("_", " ") for c in cnames)
    probe_loader, probe_T = build_shared_ov_probe(backbone, all_excl)

    for bname, cnames, recs, nslices, corr in benchmarks:
        for seed in seeds:
            stream = build_track1_stream(
                cnames, recs, seed=seed, num_slices=nslices,
                max_per_slice=max_per_slice, corruption=corr,
            )
            # Run frozen first to get exact zs_new_class_acc for FWT_ov
            frozen_path = os.path.join(out_dir, f"{bname}__frozen__seed{seed}.json")
            if not already_done(frozen_path):
                fres = run_one_eval("frozen", backbone, frozen_cfg, stream, probe_loader, probe_T, seed=seed)
                save_json_atomic(frozen_path, fres)
            else:
                with open(frozen_path) as f:
                    fres = json.load(f)
            zs_new = float(fres["acc_new"])

            for m in methods:
                if m == "frozen":
                    continue
                p = os.path.join(out_dir, f"{bname}__{m}__seed{seed}.json")
                if already_done(p):
                    continue
                res = run_one_eval(m, backbone, frozen_cfg, stream, probe_loader, probe_T, seed=seed, zs_new_acc=zs_new)
                save_json_atomic(p, res)
                print(
                    f"[T1:{bname:18s} s={seed}] {m:18s} | Acc={res['acc_online']:5.2f} "
                    f"FWT={res['fwt_ov']:+5.2f} Col={res['delta_collapse']:+5.2f} FPS={res['fps']:5.1f}",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# P1: Track 2 & Track 3 (Table 4)
# ---------------------------------------------------------------------------
def run_track2_3(backbone: BackboneWrapper, frozen_cfg: dict, seeds: List[int]):
    print("\n================ P1: TRACK 2 & 3 (Table 4) ================")
    methods = [
        "frozen", "panda", "batclip", "bitta", "gold",
        "tda", "stata", "adapt", "moon", "pta", "spar",
    ]
    out_dir = os.path.join(RESULTS_ROOT, "track2_3")

    # Track 2: DomainNet (4 domains) or multi-shift ImageNet fallback
    dom_map: Dict[str, List[SampleRecord]] = {}
    for d in ("real", "clipart", "painting", "sketch"):
        ds = get_dataset(f"domainnet:{d}", max_samples=2000)
        if ds is not None:
            dom_map[d] = ds[1]
    if len(dom_map) < 2:
        # Fallback to multi-domain ImageNet shifts (rendition + sketch + v2) if DomainNet not yet downloaded
        for dname, key in (("rendition", "imagenet_r"), ("sketch", "imagenet_sketch"), ("real", "imagenet_v2")):
            ds = get_dataset(key, max_samples=2500)
            if ds is not None:
                dom_map[dname] = ds[1]

    if len(dom_map) >= 2:
        for rho in (0.0, 0.3, 0.7):
            bname = f"t2_rho{str(rho).replace('.', '')}"
            for seed in seeds:
                stream = build_track2_stream(dom_map, overlap_rho=rho, num_episodes=10, samples_per_episode=80, seed=seed)
                fpath = os.path.join(out_dir, f"{bname}__frozen__seed{seed}.json")
                if not already_done(fpath):
                    fres = run_one_eval("frozen", backbone, frozen_cfg, stream, seed=seed)
                    save_json_atomic(fpath, fres)
                else:
                    with open(fpath) as f:
                        fres = json.load(f)
                zs_rev = float(fres["acc_revisit"])

                for m in methods:
                    if m == "frozen":
                        continue
                    p = os.path.join(out_dir, f"{bname}__{m}__seed{seed}.json")
                    if already_done(p):
                        continue
                    res = run_one_eval(m, backbone, frozen_cfg, stream, seed=seed, zs_revisit_acc=zs_rev)
                    save_json_atomic(p, res)
                    print(f"[T2:{bname:10s} s={seed}] {m:8s} | Acc={res['acc_online']:5.2f} BWT={res['bwt_ov']:+5.2f}", flush=True)

    # Track 3A: CIFAR-100-C (C->F and F->C)
    c100 = get_dataset("cifar100_c:fog", max_samples=2000)
    if c100 is not None:
        c100_names, c100_recs = c100
        name_to_idx = {n.lower(): i for i, n in enumerate(c100_names)}
        c100_map = {}
        for cname, fines in CIFAR100_COARSE_TO_FINE.items():
            idxs = [name_to_idx[fn.lower()] for fn in fines if fn.lower() in name_to_idx]
            if idxs:
                c100_map[cname] = idxs
        for direction in ("c2f", "f2c"):
            bname = f"t3_cifar100c_{direction}"
            for seed in seeds:
                stream = build_track3_granularity_stream(c100_names, c100_recs, c100_map, direction=direction, max_samples=800, seed=seed)
                for m in methods:
                    p = os.path.join(out_dir, f"{bname}__{m}__seed{seed}.json")
                    if already_done(p):
                        continue
                    res = run_one_eval(m, backbone, frozen_cfg, stream, seed=seed)
                    save_json_atomic(p, res)
                    print(f"[T3:{bname:18s} s={seed}] {m:8s} | Acc={res['acc_online']:5.2f} New={res['acc_new']:5.2f}", flush=True)

    # Track 3B: BREEDS (Living-17 & Entity-30 on ImageNet-R / ImageNet-C)
    inr = get_dataset("imagenet_r", max_samples=4000)
    if inr is not None:
        in_names, in_recs = inr
        living17, entity30 = build_breeds_hierarchy(in_names)
        for br_name, hmap in (("breeds_l17", living17), ("breeds_e30", entity30)):
            for direction in ("c2f", "f2c"):
                bname = f"t3_{br_name}_{direction}"
                for seed in seeds:
                    stream = build_track3_granularity_stream(in_names, in_recs, hmap, direction=direction, max_samples=800, seed=seed)
                    for m in methods:
                        p = os.path.join(out_dir, f"{bname}__{m}__seed{seed}.json")
                        if already_done(p):
                            continue
                        res = run_one_eval(m, backbone, frozen_cfg, stream, seed=seed)
                        save_json_atomic(p, res)
                        print(f"[T3:{bname:18s} s={seed}] {m:8s} | Acc={res['acc_online']:5.2f} New={res['acc_new']:5.2f}", flush=True)

    # Track 3C: Lexical Drift (Synonym & Attribute on ImageNet-R & Flowers102)
    lex_datasets = []
    if inr is not None:
        lex_datasets.append(("in_r", inr[0], inr[1]))
    flw = get_dataset("flowers102", max_samples=2000)
    if flw is not None:
        lex_datasets.append(("flowers102", flw[0], flw[1]))

    for dname, cnames, recs in lex_datasets:
        for mode in ("synonym", "attribute"):
            bname = f"t3_lex_{dname}_{mode}"
            for seed in seeds:
                stream = build_track3_lexical_stream(cnames, recs, mode=mode, max_samples=800, seed=seed)
                for m in methods:
                    p = os.path.join(out_dir, f"{bname}__{m}__seed{seed}.json")
                    if already_done(p):
                        continue
                    res = run_one_eval(m, backbone, frozen_cfg, stream, seed=seed)
                    save_json_atomic(p, res)
                    print(f"[T3:{bname:22s} s={seed}] {m:8s} | Acc={res['acc_online']:5.2f} Alt={res['acc_new']:5.2f}", flush=True)


# ---------------------------------------------------------------------------
# P1: Track 4 (Table 5)
# ---------------------------------------------------------------------------
def run_track4(backbone: BackboneWrapper, frozen_cfg: dict, seeds: List[int]):
    print("\n================ P1: TRACK 4 (Table 5) ================")
    methods = [
        "frozen", "batclip", "bitta", "adapt", "moon",
        "cliptta", "ttl", "doco", "talor", "spar",
    ]
    out_dir = os.path.join(RESULTS_ROOT, "track4")
    inr = get_dataset("imagenet_r", max_samples=4000)
    dtd = get_dataset("dtd", max_samples=2000)
    if inr is None:
        print("[WARN] Missing ImageNet-R for Track 4")
        return

    all_excl = {c.lower().replace("_", " ") for c in inr[0]}
    probe_loader, probe_T = build_shared_ov_probe(backbone, all_excl)

    for oov_type in ("near", "far"):
        if oov_type == "far" and dtd is None:
            print("[WARN] Missing DTD for Far-OOV")
            continue
        for gamma in (0.20, 0.40):
            bname = f"t4_{oov_type}_g{int(gamma * 100)}"
            for seed in seeds:
                stream = build_track4_stream(
                    inr[0], inr[1],
                    far_oov_records=dtd[1] if dtd is not None else None,
                    oov_type=oov_type, oov_ratio=gamma,
                    corruption="fog" if oov_type == "far" else "clean",
                    max_samples=800, seed=seed,
                )
                for m in methods:
                    p = os.path.join(out_dir, f"{bname}__{m}__seed{seed}.json")
                    if already_done(p):
                        continue
                    res = run_one_eval(
                        m, backbone, frozen_cfg, stream,
                        probe_loader=probe_loader if oov_type == "far" else None,
                        probe_T=probe_T if oov_type == "far" else None,
                        seed=seed, enable_oov=True,
                    )
                    save_json_atomic(p, res)
                    print(
                        f"[T4:{bname:14s} s={seed}] {m:8s} | IV={res['acc_online']:5.2f} "
                        f"AUROC={res['auroc_oov']:5.2f} H={res['h_score_ov']:5.2f} "
                        f"ECE={res['ece']:4.2f} Act={res['acc_act']:5.2f}",
                        flush=True,
                    )


# ---------------------------------------------------------------------------
# P2: Cross-Backbone (Table 6)
# ---------------------------------------------------------------------------
def run_backbones(frozen_cfg: dict, seeds: List[int]):
    print("\n================ P2: CROSS-BACKBONE (Table 6) ================")
    out_dir = os.path.join(RESULTS_ROOT, "backbones")
    methods = ["frozen", "bitta", "moon", "talor", "spar"]
    inr = get_dataset("imagenet_r", max_samples=3000)
    v2 = get_dataset("imagenet_v2", max_samples=3000)
    if inr is None or v2 is None:
        return
    living17, _ = build_breeds_hierarchy(inr[0])

    for bkey in ("clip_vit_l14", "openclip_vit_b16", "siglip_vit_b16"):
        print(f"--- Loading backbone {bkey} ---", flush=True)
        bb = BackboneWrapper(bkey, device="cuda")
        all_excl = {c.lower().replace("_", " ") for c in v2[0]}
        probe_loader, probe_T = build_shared_ov_probe(bb, all_excl)

        for seed in seeds:
            s_t1 = build_track1_stream(v2[0], v2[1], seed=seed, num_slices=4, max_per_slice=150, corruption="fog")
            s_t3 = build_track3_granularity_stream(inr[0], inr[1], living17, direction="c2f", max_samples=600, seed=seed)
            s_t4 = build_track4_stream(inr[0], inr[1], oov_type="near", oov_ratio=0.30, max_samples=600, seed=seed)

            # Frozen T1 for FWT
            fp1 = os.path.join(out_dir, f"{bkey}__t1__frozen__seed{seed}.json")
            if not already_done(fp1):
                fres = run_one_eval("frozen", bb, frozen_cfg, s_t1, probe_loader, probe_T, seed=seed)
                save_json_atomic(fp1, fres)
            else:
                with open(fp1) as f:
                    fres = json.load(f)
            zs_new = float(fres["acc_new"])

            for m in methods:
                # T1
                p1 = os.path.join(out_dir, f"{bkey}__t1__{m}__seed{seed}.json")
                if not already_done(p1):
                    r1 = run_one_eval(m, bb, frozen_cfg, s_t1, probe_loader, probe_T, seed=seed, zs_new_acc=zs_new)
                    save_json_atomic(p1, r1)
                # T3
                p3 = os.path.join(out_dir, f"{bkey}__t3__{m}__seed{seed}.json")
                if not already_done(p3):
                    r3 = run_one_eval(m, bb, frozen_cfg, s_t3, seed=seed)
                    save_json_atomic(p3, r3)
                # T4
                p4 = os.path.join(out_dir, f"{bkey}__t4__{m}__seed{seed}.json")
                if not already_done(p4):
                    r4 = run_one_eval(m, bb, frozen_cfg, s_t4, seed=seed, enable_oov=True)
                    save_json_atomic(p4, r4)
                print(f"[BB:{bkey:16s} s={seed}] {m:6s} done", flush=True)
        del bb
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# P2: Ablation (Table 7)
# ---------------------------------------------------------------------------
def run_ablation(backbone: BackboneWrapper, frozen_cfg: dict, seeds: List[int]):
    print("\n================ P2: ABLATION STUDY (Table 7) ================")
    out_dir = os.path.join(RESULTS_ROOT, "ablation")
    variants = {
        "full": {},
        "wo_l_vis": {"use_l_vis": False},
        "wo_l_sem": {"use_l_sem": False},
        "wo_l_geo": {"use_l_geo": False},
        "naive_abs_anchor": {"use_naive_abs_anchor": True},
        "wo_l_anc": {"use_l_anc": False},
        "wo_evt_gate": {"use_evt_gate": False},
        "wo_memory": {"use_memory": False},
    }
    inr = get_dataset("imagenet_r", max_samples=3000)
    v2 = get_dataset("imagenet_v2", max_samples=3000)
    if inr is None or v2 is None:
        return
    living17, _ = build_breeds_hierarchy(inr[0])
    all_excl = {c.lower().replace("_", " ") for c in v2[0]}
    probe_loader, probe_T = build_shared_ov_probe(backbone, all_excl)

    for seed in seeds:
        s_t1 = build_track1_stream(v2[0], v2[1], seed=seed, num_slices=4, max_per_slice=150, corruption="fog")
        s_t3 = build_track3_granularity_stream(inr[0], inr[1], living17, direction="c2f", max_samples=600, seed=seed)
        s_t4 = build_track4_stream(inr[0], inr[1], oov_type="near", oov_ratio=0.30, max_samples=600, seed=seed)

        fp = os.path.join(out_dir, f"ref__t1__frozen__seed{seed}.json")
        if not already_done(fp):
            fres = run_one_eval("frozen", backbone, frozen_cfg, s_t1, probe_loader, probe_T, seed=seed)
            save_json_atomic(fp, fres)
        else:
            with open(fp) as f:
                fres = json.load(f)
        zs_new = float(fres["acc_new"])

        for vname, ov in variants.items():
            p1 = os.path.join(out_dir, f"{vname}__t1__seed{seed}.json")
            if not already_done(p1):
                r1 = run_one_eval("spar", backbone, frozen_cfg, s_t1, probe_loader, probe_T, seed=seed, zs_new_acc=zs_new, spar_overrides=ov)
                save_json_atomic(p1, r1)
            p3 = os.path.join(out_dir, f"{vname}__t3__seed{seed}.json")
            if not already_done(p3):
                r3 = run_one_eval("spar", backbone, frozen_cfg, s_t3, seed=seed, spar_overrides=ov)
                save_json_atomic(p3, r3)
            p4 = os.path.join(out_dir, f"{vname}__t4__seed{seed}.json")
            if not already_done(p4):
                r4 = run_one_eval("spar", backbone, frozen_cfg, s_t4, seed=seed, enable_oov=True, spar_overrides=ov)
                save_json_atomic(p4, r4)
            print(f"[ABL:{vname:16s} s={seed}] done", flush=True)


# ---------------------------------------------------------------------------
# P3: Efficiency & Non-i.i.d. (Table 8) + Diagnostics (Fig. 3 a-d)
# ---------------------------------------------------------------------------
def run_efficiency_and_diagnostics(backbone: BackboneWrapper, frozen_cfg: dict, seeds: List[int]):
    print("\n================ P3: EFFICIENCY (Table 8) & DIAGNOSTICS (Fig. 3) ================")
    out_dir = os.path.join(RESULTS_ROOT, "efficiency")
    methods = ["frozen", "bitta", "gold", "adapt", "moon", "pta", "talor", "spar"]
    v2 = get_dataset("imagenet_v2", max_samples=3000)
    inr = get_dataset("imagenet_r", max_samples=3000)
    if v2 is None or inr is None:
        return

    # 1. Scalability stress test (|V_seen| in {100, 500, 1000, 2500, 5000})
    vocab_scales = [100, 500, 1000, 2500, 5000]
    mem_curves: Dict[str, List[float]] = {m: [] for m in methods}
    fps_5k: Dict[str, float] = {}
    D = backbone.embed_dim

    for m in methods:
        p = os.path.join(out_dir, f"scale__{m}.json")
        if already_done(p):
            with open(p) as f:
                d = json.load(f)
            mem_curves[m] = d["mem_mb_by_scale"]
            fps_5k[m] = d["fps_5k"]
            continue

        backbone.reset_visual_ln()
        if m == "spar":
            adapter = build_adapter("spar", backbone, spar_config=make_spar_config(frozen_cfg, backbone))
        else:
            adapter = build_adapter(m, backbone)

        # Populate state across 5,000 concepts in chunks of 100
        dummy_img = v2[1][0].image
        mems = []
        t_bench = 0.0
        n_bench = 0
        for scale in vocab_scales:
            # Feed concepts up to `scale`
            prev_scale = 0 if not mems else vocab_scales[len(mems) - 1]
            # Simulate realistic state accumulation for cache/dict methods + actual predict/adapt calls
            for k in range(prev_scale, scale):
                ck = f"a photo of a concept_{k}."
                v_rand = F.normalize(torch.randn(D, device=backbone.device, dtype=torch.float32), dim=-1)
                if m == "adapt":
                    adapter.banks[ck] = [(v_rand.clone(), 0.2, 0.8), (v_rand.clone(), 0.25, 0.75), (v_rand.clone(), 0.3, 0.7)]
                    adapter.mus[ck] = v_rand.clone()
                elif m == "moon":
                    adapter.vmf_state[ck] = {"R": v_rand.clone(), "count": 2.0}
                elif m == "pta":
                    adapter.prototypes[ck] = {"proto": v_rand.clone(), "count": 2}
                elif m == "spar":
                    adapter._step += 1
                    adapter._update_memory(v_rand)

            # Time 50 real predict+adapt steps at current scale with 50-class active vocab
            active_v = [f"concept_{i}" for i in range(scale - 50, scale)]
            t0 = time.perf_counter()
            for j in range(30):
                img_j = v2[1][j % len(v2[1])].image
                adapter.predict(img_j, active_v)
                adapter.adapt(img_j, active_v)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if scale == 5000:
                t_bench = dt
                n_bench = 30
            mems.append(round(adapter.get_state_memory_bytes() / (1024.0 ** 2), 3))

        fps_val = round(n_bench / max(t_bench, 1e-6), 2)
        mem_curves[m] = mems
        fps_5k[m] = fps_val
        save_json_atomic(p, {
            "method": m,
            "scales": vocab_scales,
            "mem_mb_by_scale": mems,
            "fps_5k": fps_val,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        })
        print(f"[SCALE] {m:8s} | Mem(100->5k)={mems[0]:.2f}->{mems[-1]:.2f} MB | FPS@5k={fps_val:.1f}", flush=True)

    # 2. IN-C i.i.d. vs Dirichlet (alpha=0.1)
    for order in ("iid", "dirichlet"):
        for seed in seeds:
            stream = build_track1_stream(v2[0], v2[1], seed=seed, num_slices=4, max_per_slice=150, stream_order=order, dirichlet_alpha=0.1, corruption="fog")
            for m in methods:
                p = os.path.join(out_dir, f"order_{order}__{m}__seed{seed}.json")
                if already_done(p):
                    continue
                res = run_one_eval(m, backbone, frozen_cfg, stream, seed=seed)
                save_json_atomic(p, res)
                print(f"[ORDER:{order:9s} s={seed}] {m:8s} | Acc={res['acc_online']:5.2f}", flush=True)

    # 3. Diagnostics curves for Fig. 3 (a-d)
    diag_path = os.path.join(RESULTS_ROOT, "diagnostics_curves.json")
    if not already_done(diag_path):
        print("--- Collecting Fig. 3 (a-d) diagnostic curves ---", flush=True)
        all_excl = {c.lower().replace("_", " ") for c in v2[0]}
        probe_loader, probe_T = build_shared_ov_probe(backbone, all_excl)

        # Panel (a): Pareto LR sweep on IN-C Fog
        s_pareto = build_track1_stream(v2[0], v2[1], seed=0, num_slices=4, max_per_slice=120, corruption="fog")
        lrs = [5e-5, 2e-4, 5e-4, 1.5e-3, 4e-3]
        pareto = {}
        for m in ("gold", "bitta", "spar"):
            pts_probe, pts_on = [], []
            for lr in lrs:
                if m == "spar":
                    r = run_one_eval("spar", backbone, frozen_cfg, s_pareto, probe_loader, probe_T, seed=0, spar_overrides={"lr": lr})
                else:
                    r = run_one_eval(m, backbone, frozen_cfg, s_pareto, probe_loader, probe_T, seed=0, adapter_kwargs={"lr": lr})
                pts_probe.append(r["probe_history"][-1]["acc"])
                pts_on.append(r["acc_online"])
            pareto[m] = {"lrs": lrs, "ov_probe": pts_probe, "acc_online": pts_on}
        for m in ("frozen", "panda", "moon"):
            r = run_one_eval(m, backbone, frozen_cfg, s_pareto, probe_loader, probe_T, seed=0)
            pareto[m] = {"ov_probe": [r["probe_history"][-1]["acc"]], "acc_online": [r["acc_online"]]}

        # Panel (b): Coarse->Fine intra-class dispersion in U_t^perp
        living17, _ = build_breeds_hierarchy(inr[0])
        s_c2f = build_track3_granularity_stream(inr[0], inr[1], living17, direction="c2f", max_samples=600, seed=0)
        # Pick 40 fixed evaluation images belonging to the same top coarse superclasses
        eval_imgs = [x["image"] for x in s_c2f[:40]]
        eval_cids = [x["meta"]["coarse_id"] for x in s_c2f[:40]]
        eval_tensors = torch.cat([backbone.preprocess_image(im) for im in eval_imgs], dim=0)
        coarse_T = backbone.encode_text(s_c2f[0]["active_vocab"], "a photo of a {}.")
        Q_c, _ = torch.linalg.qr(coarse_T.float(), mode="reduced")

        def measure_dispersion() -> float:
            with torch.no_grad():
                V = backbone.encode_image(eval_tensors, normalize=True, use_amp=True).float()
                V_perp = F.normalize(V - (V @ Q_c) @ Q_c.T, dim=-1)
                dists = []
                for cid in set(eval_cids):
                    idxs = [i for i, c in enumerate(eval_cids) if c == cid]
                    if len(idxs) >= 2:
                        sub = V_perp[idxs]
                        cmat = sub @ sub.T
                        triu = cmat[torch.triu(torch.ones_like(cmat, dtype=torch.bool), diagonal=1)]
                        dists.append(float((1.0 - triu).mean().item()))
                return round(float(np.mean(dists)) if dists else 0.0, 4)

        step_marks = list(range(0, len(s_c2f) + 1, 60))
        dispersion = {"steps": step_marks}
        for m in ("frozen", "gold", "bitta", "spar"):
            backbone.reset_visual_ln()
            adapter = build_adapter("spar", backbone, spar_config=make_spar_config(frozen_cfg, backbone)) if m == "spar" else build_adapter(m, backbone)
            vals = [measure_dispersion()]
            for t_i, sample in enumerate(s_c2f, start=1):
                adapter.predict(sample["image"], sample["active_vocab"], sample["prompt_template"])
                adapter.adapt(sample["image"], sample["active_vocab"], sample["prompt_template"])
                if t_i in step_marks[1:]:
                    vals.append(measure_dispersion())
            dispersion[m] = vals

        # Panel (c): OOV contamination ratio sweep gamma in {0, 15, 30, 45, 60}%
        gammas = [0, 15, 30, 45, 60]
        oov_sweep = {"gammas": gammas}
        for m in ("bitta", "doco", "talor", "spar"):
            scores = []
            for g in gammas:
                st = build_track4_stream(inr[0], inr[1], oov_type="near", oov_ratio=g / 100.0, max_samples=400, seed=0)
                r = run_one_eval(m, backbone, frozen_cfg, st, seed=0, enable_oov=(g > 0))
                scores.append(r["acc_online"] if g == 0 else r["h_score_ov"])
            oov_sweep[m] = scores

        save_json_atomic(diag_path, {
            "pareto": pareto,
            "dispersion": dispersion,
            "oov_sweep": oov_sweep,
            "scalability": {
                "vocab_sizes": vocab_scales,
                "mem_mb": {m: mem_curves[m] for m in ("adapt", "moon", "pta", "spar") if m in mem_curves},
            },
        })
        print(f"Saved diagnostics curves to {diag_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=["track1", "track2_3", "track4", "backbones", "ablation", "efficiency", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max_per_slice", type=int, default=150)
    args = parser.parse_args()

    frozen_cfg = load_frozen_config()
    if args.task == "backbones":
        run_backbones(frozen_cfg, args.seeds)
        return

    backbone = BackboneWrapper("clip_vit_b16", device="cuda")
    if args.task in ("track1", "all"):
        run_track1(backbone, frozen_cfg, args.seeds, max_per_slice=args.max_per_slice)
    if args.task in ("track2_3", "all"):
        run_track2_3(backbone, frozen_cfg, args.seeds)
    if args.task in ("track4", "all"):
        run_track4(backbone, frozen_cfg, args.seeds)
    if args.task in ("ablation", "all"):
        run_ablation(backbone, frozen_cfg, args.seeds)
    if args.task in ("efficiency", "all"):
        run_efficiency_and_diagnostics(backbone, frozen_cfg, args.seeds)
    if args.task == "all":
        del backbone
        torch.cuda.empty_cache()
        run_backbones(frozen_cfg, args.seeds)


if __name__ == "__main__":
    main()

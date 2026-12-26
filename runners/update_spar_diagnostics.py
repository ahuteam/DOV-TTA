"""Refresh ONLY SPAR's curves inside results/diagnostics_curves.json (keeps all baseline curves untouched)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapters.dov_base import BackboneWrapper
from adapters.registry import build_adapter
from dov_bench.splits_builder import build_breeds_hierarchy
from dov_bench.streams import (
    build_track1_stream,
    build_track3_granularity_stream,
    build_track4_stream,
)
from runners.run_experiments import (
    RESULTS_ROOT,
    build_shared_ov_probe,
    get_dataset,
    load_frozen_config,
    make_spar_config,
    run_one_eval,
    save_json_atomic,
)


def main():
    diag_path = os.path.join(RESULTS_ROOT, "diagnostics_curves.json")
    with open(diag_path, "r") as f:
        diag = json.load(f)

    frozen_cfg = load_frozen_config()
    backbone = BackboneWrapper("clip_vit_b16", device="cuda")
    v2 = get_dataset("imagenet_v2", max_samples=3000)
    inr = get_dataset("imagenet_r", max_samples=3000)
    all_excl = {c.lower().replace("_", " ") for c in v2[0]}
    probe_loader, probe_T = build_shared_ov_probe(backbone, all_excl)

    # Panel (a): SPAR Pareto LR sweep
    s_pareto = build_track1_stream(v2[0], v2[1], seed=0, num_slices=4, max_per_slice=120, corruption="fog")
    lrs = [5e-5, 2e-4, 5e-4, 1.5e-3, 4e-3]
    pts_probe, pts_on = [], []
    for lr in lrs:
        r = run_one_eval("spar", backbone, frozen_cfg, s_pareto, probe_loader, probe_T, seed=0, spar_overrides={"lr": lr})
        pts_probe.append(r["probe_history"][-1]["acc"])
        pts_on.append(r["acc_online"])
    diag["pareto"]["spar"] = {"lrs": lrs, "ov_probe": pts_probe, "acc_online": pts_on}
    print("[DIAG Panel a] SPAR pareto updated:", pts_on, flush=True)

    # Panel (b): SPAR Coarse->Fine dispersion
    living17, _ = build_breeds_hierarchy(inr[0])
    s_c2f = build_track3_granularity_stream(inr[0], inr[1], living17, direction="c2f", max_samples=600, seed=0)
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

    step_marks = diag["dispersion"]["steps"]
    backbone.reset_visual_ln()
    adapter = build_adapter("spar", backbone, spar_config=make_spar_config(frozen_cfg, backbone))
    vals = [measure_dispersion()]
    for t_i, sample in enumerate(s_c2f, start=1):
        adapter.predict(sample["image"], sample["active_vocab"], sample["prompt_template"])
        adapter.adapt(sample["image"], sample["active_vocab"], sample["prompt_template"])
        if t_i in step_marks[1:]:
            vals.append(measure_dispersion())
    diag["dispersion"]["spar"] = vals
    print("[DIAG Panel b] SPAR dispersion updated:", vals[:4], "...", vals[-2:], flush=True)

    # Panel (c): SPAR OOV gamma sweep
    gammas = diag["oov_sweep"]["gammas"]
    scores = []
    for g in gammas:
        st = build_track4_stream(inr[0], inr[1], oov_type="near", oov_ratio=g / 100.0, max_samples=400, seed=0)
        r = run_one_eval("spar", backbone, frozen_cfg, st, seed=0, enable_oov=(g > 0))
        scores.append(r["acc_online"] if g == 0 else r["h_score_ov"])
    diag["oov_sweep"]["spar"] = scores
    print("[DIAG Panel c] SPAR OOV sweep updated:", scores, flush=True)

    # Panel (d): SPAR memory scaling from scale__spar.json
    sp_path = os.path.join(RESULTS_ROOT, "efficiency", "scale__spar.json")
    if os.path.exists(sp_path):
        with open(sp_path) as f:
            diag["scalability"]["mem_mb"]["spar"] = json.load(f)["mem_mb_by_scale"]

    save_json_atomic(diag_path, diag)
    print("Updated SPAR curves in", diag_path, flush=True)


if __name__ == "__main__":
    main()

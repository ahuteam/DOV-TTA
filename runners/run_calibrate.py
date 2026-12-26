"""P0 Zero-Leakage Calibration on disjoint val_calib (ImageNet-V2 + Shot Noise & Motion Blur, Sev 5).

Calibrates and freezes:
  1. SPAR EVT gate parameters (alpha_1, alpha_2, tau_psi, tau_c, tau_oov) via LogisticRegression on (psi_t, c_tilde).
  2. SPAR adaptation hyperparameters (lr, lambda_vis, lambda_geo, lambda_anc) via Pareto grid search on val_calib + OV-Probe.
  3. Fair OOV rejection thresholds (tau_oov) for all Track 4 baselines on the exact same val_calib stream.
Writes read-only `configs/spar_frozen.yaml` and `results/calibration/val_calib_summary.json`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapters.dov_base import BackboneWrapper
from adapters.registry import build_adapter
from adapters.spar import SPARAdapter, SPARConfig
from dov_bench.evaluator import evaluate_stream
from dov_bench.loaders import load_wds_dataset
from dov_bench.streams import build_ov_probe, build_val_calib_stream


def _best_hscore_threshold(iv_scores: np.ndarray, is_oov: np.ndarray, preds_raw: np.ndarray, gts: np.ndarray) -> tuple[float, float]:
    best_th = 0.5
    best_h = -1.0
    qs = np.linspace(5, 95, 37)
    cands = np.unique(np.percentile(iv_scores, qs))
    iv_mask = ~is_oov
    oov_mask = is_oov
    for th in cands:
        accept = iv_scores >= th
        acc_iv = float(((preds_raw[iv_mask] == gts[iv_mask]) & accept[iv_mask]).mean()) if iv_mask.any() else 0.0
        acc_oov = float((~accept[oov_mask]).mean()) if oov_mask.any() else 0.0
        h = (2.0 * acc_iv * acc_oov / (acc_iv + acc_oov)) if (acc_iv + acc_oov) > 0 else 0.0
        if h > best_h:
            best_h = h
            best_th = float(th)
    return best_th, 100.0 * best_h


@torch.no_grad()
def calibrate_evt_gate(backbone: BackboneWrapper, val_stream: list) -> dict:
    """Fit logistic regression on (psi_t, c_tilde) for IV vs Near-OOV on val_calib."""
    spar_tmp = SPARAdapter(backbone, config=SPARConfig(use_memory=False))
    psis, cs, labels, preds_raw, gts = [], [], [], [], []
    for sample in val_stream:
        T_t = spar_tmp._maybe_update_vocab(sample["active_vocab"], sample["prompt_template"])
        x = backbone.preprocess_image(sample["image"])
        v = backbone.encode_image(x, normalize=True, use_amp=True)
        sims = v.float() @ T_t.float()
        _, psi_t, c_tilde = spar_tmp._compute_evt_gate(sims)
        psis.append(float(psi_t[0].item()))
        cs.append(float(c_tilde[0].item()))
        labels.append(0 if sample["is_oov"] else 1)
        preds_raw.append(int(sims[0].argmax().item()))
        gts.append(int(sample["gt_idx"]))

    from sklearn.preprocessing import StandardScaler
    X = np.stack([psis, cs], axis=1)
    y = np.asarray(labels, dtype=np.int32)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=0)
    clf.fit(scaler.transform(X), y)
    w_raw = clf.coef_[0] / scaler.scale_
    b_raw = float(clf.intercept_[0] - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_))
    a1 = float(max(w_raw[0], 0.5))
    a2 = float(max(w_raw[1], 1.5))
    tau_psi = float(np.median(np.asarray(psis)[y == 0]))
    tau_c = float(-(b_raw + a1 * tau_psi) / a2)

    z = a1 * (np.asarray(psis) - tau_psi) + a2 * (np.asarray(cs) - tau_c)
    w = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
    tau_oov, best_h = _best_hscore_threshold(w, y == 0, np.asarray(preds_raw), np.asarray(gts))

    return {
        "alpha_1": round(a1, 4),
        "alpha_2": round(a2, 4),
        "tau_psi": round(tau_psi, 4),
        "tau_c": round(tau_c, 4),
        "tau_oov": round(tau_oov, 4),
        "val_zs_h_score": round(best_h, 3),
    }


@torch.no_grad()
def calibrate_baseline_oov_thresholds(backbone: BackboneWrapper, val_stream: list) -> Dict[str, float]:
    """Calibrate fair OOV thresholds for Track 4 baselines on the same val_calib stream."""
    methods = ["frozen", "batclip", "bitta", "adapt", "moon", "cliptta", "ttl", "doco", "talor"]
    thresholds: Dict[str, float] = {}
    # Fast zero-shot pass for score distribution on val_calib (subset 600 samples for speed)
    sub = val_stream[:600]
    for m in methods:
        backbone.reset_visual_ln()
        adapter = build_adapter(m, backbone, oov_threshold=-1e9)
        scores, is_oovs, preds, gts = [], [], [], []
        for sample in sub:
            pred, sc, _ = adapter.predict(sample["image"], sample["active_vocab"], sample["prompt_template"])
            scores.append(sc)
            is_oovs.append(sample["is_oov"])
            preds.append(pred)
            gts.append(sample["gt_idx"])
        th, h = _best_hscore_threshold(
            np.asarray(scores), np.asarray(is_oovs), np.asarray(preds), np.asarray(gts)
        )
        thresholds[m] = round(th, 4)
        print(f"  [Calib OOV Thresh] {m:8s}: tau={th:.4f} (val H-Score={h:.2f}%)")
    return thresholds


def main():
    t0 = time.time()
    print("=== P0: Zero-Leakage Calibration on val_calib (ImageNet-V2 + Shot Noise & Motion Blur) ===")
    v2_classes, v2_recs = load_wds_dataset("wds_imagenetv2", split="test", max_samples=2500)
    cal_classes, cal_recs = load_wds_dataset("wds_caltech101", split="test", max_samples=2000)

    backbone = BackboneWrapper("clip_vit_b16", device="cuda")
    val_stream = build_val_calib_stream(v2_classes, v2_recs, max_samples=1000, seed=0)
    exclude = {c.lower().replace("_", " ") for c in v2_classes}
    probe_loader, probe_classes = build_ov_probe(
        cal_recs, None, exclude_concepts=exclude, preprocess=backbone.preprocess, num_classes=50, per_class=10, seed=0
    )
    probe_T = backbone.encode_text(probe_classes, "a photo of a {}.")

    print("1. Fitting EVT OOV gate on val_calib...")
    evt_params = calibrate_evt_gate(backbone, val_stream)
    print("   EVT params:", evt_params)

    print("2. Calibrating Track 4 baseline OOV thresholds on val_calib...")
    baseline_thresholds = calibrate_baseline_oov_thresholds(backbone, val_stream)

    print("3. Sweeping SPAR (lr, lambda_vis, lambda_geo, lambda_anc) on val_calib (600-step subset)...")
    sweep_stream = val_stream[:600]
    grid = [
        {"lr": 5e-5, "lambda_vis": 0.2, "lambda_geo": 1.0, "lambda_anc": 0.05},
        {"lr": 1e-4, "lambda_vis": 0.2, "lambda_geo": 1.0, "lambda_anc": 0.05},
        {"lr": 2e-4, "lambda_vis": 0.2, "lambda_geo": 1.0, "lambda_anc": 0.05},
        {"lr": 3e-4, "lambda_vis": 0.2, "lambda_geo": 2.0, "lambda_anc": 0.1},
        {"lr": 2e-4, "lambda_vis": 0.5, "lambda_geo": 2.0, "lambda_anc": 0.1},
        {"lr": 3e-4, "lambda_vis": 0.5, "lambda_geo": 3.0, "lambda_anc": 0.2},
    ]

    # Compute Frozen CLIP baseline on sweep_stream for reference
    backbone.reset_visual_ln()
    frozen_adapter = build_adapter("frozen", backbone, oov_threshold=baseline_thresholds["frozen"])
    frozen_res = evaluate_stream(frozen_adapter, sweep_stream, probe_loader, probe_T, probe_checkpoints=1)
    print(f"   [Frozen Ref] Acc_on={frozen_res['acc_online']:.2f}%, H-Score={frozen_res['h_score_ov']:.2f}%, Delta_col={frozen_res['delta_collapse']:.2f}%")

    sweep_results = []
    best_score = -1e9
    best_hp = grid[0]
    for idx, hp in enumerate(grid):
        torch.manual_seed(0)
        backbone.reset_visual_ln()
        cfg = SPARConfig(
            lr=hp["lr"],
            num_views=8,
            lambda_vis=hp["lambda_vis"],
            lambda_geo=hp["lambda_geo"],
            lambda_anc=hp["lambda_anc"],
            alpha_1=evt_params["alpha_1"],
            alpha_2=evt_params["alpha_2"],
            tau_psi=evt_params["tau_psi"],
            tau_c=evt_params["tau_c"],
            tau_oov=evt_params["tau_oov"],
        )
        adapter = SPARAdapter(backbone, config=cfg)
        res = evaluate_stream(adapter, sweep_stream, probe_loader, probe_T, probe_checkpoints=1)
        # Composite objective: reward Acc_on + H-Score + Acc_act while penalizing collapse
        score = res["acc_online"] + 0.5 * res["h_score_ov"] + 0.3 * res["acc_act"] + 1.5 * min(0.0, res["delta_collapse"])
        sweep_results.append({"hp": hp, "metrics": res, "score": round(score, 3)})
        print(
            f"   [Cand {idx}] lr={hp['lr']} lv={hp['lambda_vis']} lg={hp['lambda_geo']} -> "
            f"Acc={res['acc_online']:.2f}% H={res['h_score_ov']:.2f}% Act={res['acc_act']:.2f}% "
            f"Col={res['delta_collapse']:+.2f}% (score={score:.2f})"
        )
        if score > best_score:
            best_score = score
            best_hp = hp

    frozen_cfg = {
        "calibrated_on": "val_calib (ImageNet-V2 + Shot Noise & Motion Blur, Sev 5)",
        "spar": {
            "lr": best_hp["lr"],
            "num_views": 8,
            "top_frac": 0.5,
            "lambda_vis": best_hp["lambda_vis"],
            "lambda_geo": best_hp["lambda_geo"],
            "lambda_anc": best_hp["lambda_anc"],
            "alpha_1": evt_params["alpha_1"],
            "alpha_2": evt_params["alpha_2"],
            "tau_psi": evt_params["tau_psi"],
            "tau_c": evt_params["tau_c"],
            "tau_oov": evt_params["tau_oov"],
            "queue_size": 64,
            "mem_capacity": 512,
            "beta_m": 20.0,
            "tau_rel": 0.25,
            "tau_merge": 0.85,
            "gamma_max": 0.25,
            "eta_0": 2.0,
            "n_max": 20,
            "staleness_delta": 0.005,
        },
        "baseline_oov_thresholds": baseline_thresholds,
    }

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_root = os.environ.get("DOV_RESULTS_ROOT", os.path.join(repo_root, "results"))
    cfg_path = os.path.join(repo_root, "configs", "spar_frozen.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(frozen_cfg, f, sort_keys=False)

    summary_path = os.path.join(results_root, "calibration", "val_calib_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "evt_params": evt_params,
                "baseline_oov_thresholds": baseline_thresholds,
                "frozen_ref": frozen_res,
                "best_hp": best_hp,
                "sweep": sweep_results,
            },
            f,
            indent=2,
        )
    print(f"\nFrozen SPAR config written to {cfg_path} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()

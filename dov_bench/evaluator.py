"""Five-dimensional DOV-Bench evaluator (Sec. 3.3 & Stage 2.3).

Computes:
  1. Acc_online: causal top-1 accuracy over all in-vocabulary samples (OOV rejection counts as wrong for IV).
  2. FWT_ov: Acc_adapted(C_new) - Acc_ZS(C_new) on newly appearing disjoint concepts.
  3. Delta_collapse: Acc_probe(T) - Acc_probe(0) on held-out OV-Probe; plus BWT_ov on Track 2 revisits.
  4. Dynamic OOV: AUROC_oov, FPR@95, H-Score_ov, Acc_act (post-activation accuracy on former Near-OOV).
  5. Calibration & Scalability: ECE (15 equal-width bins on IV samples), FPS, State_Mem_MB.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def compute_ece(probs_list: List[np.ndarray], labels_list: List[int], n_bins: int = 15) -> float:
    if not probs_list:
        return 0.0
    # Support dynamic vocabulary sizes K_t where each probs vector may have different length
    confs = np.array([float(np.max(p)) for p in probs_list], dtype=np.float32)
    preds = np.array([int(np.argmax(p)) for p in probs_list], dtype=np.int64)
    labels = np.asarray(labels_list, dtype=np.int64)
    accs = (preds == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return 100.0 * ece


def compute_auroc_and_fpr95(iv_scores: List[float], is_oov_flags: List[bool]) -> tuple[float, float]:
    if not iv_scores or not any(is_oov_flags) or all(is_oov_flags):
        return 0.0, 0.0
    # Positive class = IV (1), Negative class = OOV (0)
    y_true = np.array([0 if oov else 1 for oov in is_oov_flags], dtype=np.int32)
    scores = np.array(iv_scores, dtype=np.float64)
    auroc = 100.0 * float(roc_auc_score(y_true, scores))

    # FPR@95TPR (fraction of OOV misclassified as IV when 95% of IV are accepted)
    iv_s = scores[y_true == 1]
    oov_s = scores[y_true == 0]
    thresh = np.percentile(iv_s, 5.0)
    fpr95 = 100.0 * float((oov_s >= thresh).mean())
    return auroc, fpr95


def evaluate_stream(
    adapter,
    stream: List[Dict[str, Any]],
    probe_loader=None,
    probe_text_feats: Optional[torch.Tensor] = None,
    probe_checkpoints: int = 4,
    oracle_reset_on_episode: bool = False,
    zs_new_class_acc: Optional[float] = None,
    zs_revisit_acc: Optional[float] = None,
) -> Dict[str, Any]:
    """Run strict causal predict-then-adapt evaluation over a DOV-Bench stream."""
    T_total = len(stream)
    probe_history: List[Dict[str, float]] = []

    if probe_loader is not None and probe_text_feats is not None:
        acc_p0 = adapter.evaluate_probe(probe_loader, probe_text_feats)
        probe_history.append({"step": 0, "acc": round(acc_p0, 3)})
    else:
        acc_p0 = None

    ckpt_steps = set()
    if probe_loader is not None and probe_text_feats is not None and probe_checkpoints > 0 and T_total > 0:
        for i in range(1, probe_checkpoints + 1):
            ckpt_steps.add(max(1, int(round(T_total * i / probe_checkpoints))))

    iv_correct = 0
    iv_total = 0
    oov_correct = 0
    oov_total = 0
    new_correct = 0
    new_total = 0
    revisit_correct = 0
    revisit_total = 0
    act_correct = 0
    act_total = 0

    iv_probs_list: List[np.ndarray] = []
    iv_labels_list: List[int] = []
    all_iv_scores: List[float] = []
    all_is_oov: List[bool] = []

    prev_episode = None
    total_infer_adapt_time = 0.0

    for step_idx, sample in enumerate(stream, start=1):
        img = sample["image"]
        vocab = sample["active_vocab"]
        template = sample.get("prompt_template", "a photo of a {}.")
        gt_idx = int(sample["gt_idx"])
        is_oov = bool(sample["is_oov"])
        meta = sample.get("meta", {})

        if oracle_reset_on_episode:
            ep = meta.get("episode_id", 0)
            if prev_episode is not None and ep != prev_episode:
                adapter.reset()
            prev_episode = ep

        t0 = time.perf_counter()
        pred_idx, iv_score, probs = adapter.predict(img, vocab, template=template)
        adapter.adapt(img, vocab, template=template)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_infer_adapt_time += time.perf_counter() - t0

        all_iv_scores.append(float(iv_score))
        all_is_oov.append(is_oov)

        if is_oov:
            oov_total += 1
            if pred_idx == -1:
                oov_correct += 1
        else:
            iv_total += 1
            hit = int(pred_idx == gt_idx)
            iv_correct += hit
            iv_probs_list.append(probs.numpy() if isinstance(probs, torch.Tensor) else np.asarray(probs))
            iv_labels_list.append(gt_idx)

            if meta.get("is_new_class", False):
                new_total += 1
                new_correct += hit
            if meta.get("is_revisit", False):
                revisit_total += 1
                revisit_correct += hit
            if meta.get("is_activated_oov", False):
                act_total += 1
                act_correct += hit

        if step_idx in ckpt_steps:
            acc_pt = adapter.evaluate_probe(probe_loader, probe_text_feats)
            probe_history.append({"step": step_idx, "acc": round(acc_pt, 3)})

    acc_online = 100.0 * iv_correct / max(iv_total, 1)
    acc_oov = 100.0 * oov_correct / max(oov_total, 1) if oov_total > 0 else 0.0
    h_score = (2.0 * acc_online * acc_oov / (acc_online + acc_oov)) if (oov_total > 0 and (acc_online + acc_oov) > 0) else 0.0
    auroc, fpr95 = compute_auroc_and_fpr95(all_iv_scores, all_is_oov)
    ece = compute_ece(iv_probs_list, iv_labels_list, n_bins=15)

    acc_new = 100.0 * new_correct / max(new_total, 1) if new_total > 0 else 0.0
    fwt_ov = (acc_new - zs_new_class_acc) if (new_total > 0 and zs_new_class_acc is not None) else 0.0

    acc_revisit = 100.0 * revisit_correct / max(revisit_total, 1) if revisit_total > 0 else 0.0
    bwt_ov = (acc_revisit - zs_revisit_acc) if (revisit_total > 0 and zs_revisit_acc is not None) else 0.0

    acc_act = 100.0 * act_correct / max(act_total, 1) if act_total > 0 else 0.0

    if acc_p0 is not None and probe_history:
        delta_collapse = probe_history[-1]["acc"] - acc_p0
    else:
        delta_collapse = 0.0

    fps = T_total / max(total_infer_adapt_time, 1e-6)
    state_mem_mb = adapter.get_state_memory_bytes() / (1024.0 ** 2)

    return {
        "acc_online": round(acc_online, 3),
        "acc_new": round(acc_new, 3),
        "fwt_ov": round(fwt_ov, 3),
        "delta_collapse": round(delta_collapse, 3),
        "acc_revisit": round(acc_revisit, 3),
        "bwt_ov": round(bwt_ov, 3),
        "acc_oov": round(acc_oov, 3),
        "auroc_oov": round(auroc, 3),
        "fpr95_oov": round(fpr95, 3),
        "h_score_ov": round(h_score, 3),
        "acc_act": round(acc_act, 3),
        "ece": round(ece, 3),
        "fps": round(fps, 2),
        "state_mem_mb": round(state_mem_mb, 4),
        "counts": {
            "total": T_total,
            "iv": iv_total,
            "oov": oov_total,
            "new": new_total,
            "revisit": revisit_total,
            "activated_oov": act_total,
        },
        "probe_history": probe_history,
    }

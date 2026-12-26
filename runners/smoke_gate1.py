"""Gate 1 Smoke Test: Evaluate Frozen CLIP, Panda, BITTA, MOON, DOCO (+ SPAR)
on a 1,000-image subset of ImageNet-R (standard closed-set 200-class online stream).
"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tarfile
import time

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapters.dov_base import BackboneWrapper
from adapters.registry import build_adapter


def load_imagenet_r_subset(root_dir: str, max_samples: int = 1000, seed: int = 0):
    with open(os.path.join(root_dir, "classnames.txt"), "r") as f:
        classnames = [line.strip() for line in f if line.strip()]

    tar_path = os.path.join(root_dir, "test", "0.tar")
    samples = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            key, ext = os.path.splitext(m.name)
            ext = ext.lower().lstrip(".")
            if ext in ("jpg", "jpeg", "png", "webp"):
                samples.setdefault(key, {})["img"] = tf.extractfile(m).read()
            elif ext == "cls":
                samples.setdefault(key, {})["cls"] = int(tf.extractfile(m).read().decode("utf-8").strip())

    pairs = [(v["img"], v["cls"]) for v in samples.values() if "img" in v and "cls" in v]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    pairs = pairs[:max_samples]
    decoded = []
    for img_bytes, cls_idx in pairs:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        decoded.append((img, cls_idx))
    return classnames, decoded


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root = os.environ.get("DOV_DATA_ROOT", os.path.join(repo_root, "data"))
    results_root = os.environ.get("DOV_RESULTS_ROOT", os.path.join(repo_root, "results"))
    root = os.path.join(data_root, "wds_imagenet-r")
    print("Loading 1,000 ImageNet-R samples from", root)
    classnames, samples = load_imagenet_r_subset(root, max_samples=1000, seed=0)
    print(f"Loaded {len(samples)} samples across {len(classnames)} classes.")

    backbone = BackboneWrapper("clip_vit_b16", device="cuda")
    methods = ["frozen", "panda", "bitta", "moon", "doco", "spar"]
    results = {}

    for m in methods:
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        backbone.reset_visual_ln()
        adapter = build_adapter(m, backbone)
        t0 = time.time()
        correct = 0
        for img, y in samples:
            pred, score, _ = adapter.predict(img, classnames, template="a photo of a {}.")
            if pred == y:
                correct += 1
            adapter.adapt(img, classnames, template="a photo of a {}.")
        elapsed = time.time() - t0
        acc = 100.0 * correct / len(samples)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        state_mb = adapter.get_state_memory_bytes() / (1024 ** 2)
        fps = len(samples) / elapsed
        results[m] = {
            "acc": round(acc, 2),
            "fps": round(fps, 2),
            "peak_gpu_mb": round(peak_mb, 1),
            "state_mem_mb": round(state_mb, 3),
            "elapsed_sec": round(elapsed, 2),
        }
        print(f"[{m:8s}] Acc: {acc:6.2f}% | FPS: {fps:6.1f} | Peak GPU: {peak_mb:6.1f} MB | State: {state_mb:.3f} MB | Time: {elapsed:.1f}s")

    out_path = os.path.join(results_root, "gate1_smoke.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved Gate 1 smoke test results to:", out_path)


if __name__ == "__main__":
    main()

"""Direct resumable dataset downloader for DOV-Bench (zero HF API dependency for WDS repos)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_ROOT = os.environ.get("DOV_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
MIRROR = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def clean_env():
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    env["HF_ENDPOINT"] = MIRROR
    env["HF_HUB_DISABLE_XET"] = "1"
    return env


def url_exists(url: str) -> bool:
    cmd = ["curl", "-fsSI", "--max-time", "10", url]
    res = subprocess.run(cmd, env=clean_env(), capture_output=True, text=True)
    return res.returncode == 0


def download_url(url: str, dst: str) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        cmd = [
            "curl", "-fsSL", "-C", "-",
            "--retry", "5", "--retry-delay", "3", "--retry-all-errors",
            "--connect-timeout", "20",
            url, "-o", dst,
        ]
        res = subprocess.run(cmd, env=clean_env(), capture_output=True, text=True)
        if res.returncode == 0:
            return dst
        # Exit 33 = range not supported (file already complete)
        if res.returncode == 33 and os.path.exists(dst) and os.path.getsize(dst) > 0:
            return dst
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed {url} after retries: {res.stderr.strip()}")


def download_wds_direct(repo_id: str, local_name: str, splits: tuple[str, ...] = ("test",), max_shards: int = 20):
    local_dir = os.path.join(DATASETS_ROOT, local_name)
    os.makedirs(local_dir, exist_ok=True)
    base = f"{MIRROR}/datasets/{repo_id}/resolve/main"
    # Always fetch classnames.txt
    download_url(f"{base}/classnames.txt", os.path.join(local_dir, "classnames.txt"))

    tasks = []
    for sp in splits:
        for i in range(max_shards):
            u = f"{base}/{sp}/{i}.tar"
            if url_exists(u):
                tasks.append((u, os.path.join(local_dir, sp, f"{i}.tar")))
            else:
                break
    print(f"[WDS] {repo_id} -> {local_dir} ({len(tasks)} shards)")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda kv: download_url(kv[0], kv[1]), tasks))
    print(f"[DONE] {local_name} ({len(tasks)} shards)")


def list_parquet_via_html(repo_id: str, subdir: str = "data") -> list[str]:
    """List parquet files from hf-mirror tree page HTML (avoids /api/ 429 rate limits)."""
    url = f"{MIRROR}/datasets/{repo_id}/tree/main/{subdir}"
    for attempt in range(3):
        res = subprocess.run(["curl", "-fsSL", "--max-time", "20", url], env=clean_env(), capture_output=True, text=True)
        if res.returncode == 0:
            # Match paths like /datasets/<repo>/blob/main/data/xxx.parquet
            pattern = re.compile(rf"/datasets/{re.escape(repo_id)}/blob/main/({re.escape(subdir)}/[^\"'\s]+\.parquet)")
            found = sorted(set(pattern.findall(res.stdout)))
            if found:
                return found
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not list parquet files for {repo_id}/{subdir}")


def download_parquet_direct(
    repo_id: str,
    local_name: str,
    subdir: str = "data",
    name_filter: list[str] | None = None,
    max_files: int | None = None,
):
    local_dir = os.path.join(DATASETS_ROOT, local_name)
    os.makedirs(local_dir, exist_ok=True)
    files = list_parquet_via_html(repo_id, subdir)
    if name_filter:
        files = [f for f in files if any(tok in os.path.basename(f).lower() for tok in name_filter)]
    if max_files is not None:
        files = files[:max_files]
    base = f"{MIRROR}/datasets/{repo_id}/resolve/main"
    tasks = [(f"{base}/{f}", os.path.join(local_dir, f)) for f in files]
    print(f"[PARQUET] {repo_id} -> {local_dir} ({len(tasks)} files)")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda kv: download_url(kv[0], kv[1]), tasks))
    print(f"[DONE] {local_name} ({len(tasks)} files)")


def main():
    wave = sys.argv[1] if len(sys.argv) > 1 else "wave1"
    if wave == "wave1":
        download_wds_direct("clip-benchmark/wds_imagenetv2", "wds_imagenetv2", splits=("test",))
        download_wds_direct("clip-benchmark/wds_vtab-caltech101", "wds_caltech101", splits=("test", "train"))
        download_wds_direct("clip-benchmark/wds_vtab-flowers", "wds_flowers102", splits=("test",))
        download_parquet_direct("tanganke/dtd", "dtd", subdir="data", name_filter=["test"])
        download_parquet_direct(
            "WNJXYK/TTA-CIFAR-100-C",
            "cifar100_c",
            subdir="data",
            name_filter=["gaussian_noise", "defocus_blur", "fog", "contrast", "snow"],
        )
    elif wave == "wave2":
        download_wds_direct("clip-benchmark/wds_fgvc_aircraft", "wds_fgvc_aircraft", splits=("test",))
        download_parquet_direct("tanganke/stanford_cars", "stanford_cars", subdir="data", name_filter=["test"])
        download_parquet_direct("tanganke/sun397", "sun397", subdir="data", name_filter=["test"], max_files=6)
        download_wds_direct("clip-benchmark/wds_imagenet_sketch", "wds_imagenet_sketch", splits=("test",), max_shards=8)
    elif wave == "wave3":
        download_parquet_direct(
            "WNJXYK/TTA-ImageNet-C",
            "imagenet_c",
            subdir="data",
            name_filter=["gaussian_noise", "defocus_blur", "fog", "contrast", "snow"],
            max_files=25,
        )
        download_parquet_direct(
            "wltjr1007/DomainNet",
            "domainnet",
            subdir="data",
            name_filter=["real", "clipart", "painting", "sketch"],
            max_files=16,
        )
    else:
        print("Usage: download_datasets.py [wave1|wave2|wave3]")


if __name__ == "__main__":
    main()

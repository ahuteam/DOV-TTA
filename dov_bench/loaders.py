"""Unified loaders for WebDataset (.tar) and HuggingFace Parquet datasets."""
from __future__ import annotations

import glob
import io
import os
import tarfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_ROOT = os.environ.get("DOV_DATA_ROOT", os.path.join(REPO_ROOT, "data"))


@dataclass
class SampleRecord:
    image: Image.Image
    label: int
    class_name: str
    domain: str = "default"
    concept_id: str = ""


def _decode_pil(raw) -> Image.Image:
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict) and "bytes" in raw:
        return Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
    if isinstance(raw, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise TypeError(f"Unsupported image payload type: {type(raw)}")


def load_wds_dataset(
    local_name: str,
    split: str = "test",
    max_samples: Optional[int] = None,
    domain: str = "default",
) -> Tuple[List[str], List[SampleRecord]]:
    """Load a clip-benchmark WebDataset directory (classnames.txt + split/*.tar)."""
    root = os.path.join(DATASETS_ROOT, local_name)
    cls_file = os.path.join(root, "classnames.txt")
    if not os.path.exists(cls_file):
        raise FileNotFoundError(f"Missing classnames.txt in {root}")
    with open(cls_file, "r") as f:
        classnames = [line.strip() for line in f if line.strip()]

    tars = sorted(glob.glob(os.path.join(root, split, "*.tar")))
    if not tars:
        raise FileNotFoundError(f"No .tar shards in {os.path.join(root, split)}")

    records: List[SampleRecord] = []
    for tar_path in tars:
        samples: Dict[str, dict] = {}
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
        for k in sorted(samples.keys()):
            v = samples[k]
            if "img" in v and "cls" in v:
                lbl = v["cls"]
                if 0 <= lbl < len(classnames):
                    cname = classnames[lbl]
                    records.append(
                        SampleRecord(
                            image=_decode_pil(v["img"]),
                            label=lbl,
                            class_name=cname,
                            domain=domain,
                            concept_id=cname.lower().replace("_", " "),
                        )
                    )
                    if max_samples is not None and len(records) >= max_samples:
                        return classnames, records
    return classnames, records


def load_parquet_dataset(
    local_name: str,
    file_filter: Optional[str] = None,
    classnames: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
    domain: str = "default",
) -> Tuple[List[str], List[SampleRecord]]:
    """Load a HuggingFace parquet dataset directory."""
    root = os.path.join(DATASETS_ROOT, local_name, "data")
    if not os.path.isdir(root):
        root = os.path.join(DATASETS_ROOT, local_name)
    files = sorted(glob.glob(os.path.join(root, "*.parquet")))
    if file_filter:
        files = [f for f in files if file_filter.lower() in os.path.basename(f).lower()]
    if not files:
        raise FileNotFoundError(f"No parquet files in {root} matching '{file_filter}'")

    # Try extracting ClassLabel names from HF schema metadata if classnames not provided
    inferred_names = classnames
    if inferred_names is None:
        pf0 = pq.ParquetFile(files[0])
        meta = pf0.schema_arrow.metadata or {}
        if b"huggingface" in meta:
            import json
            hf_meta = json.loads(meta[b"huggingface"].decode("utf-8"))
            feats = hf_meta.get("info", {}).get("features", {})
            for col in ("label", "fine_label", "class", "target"):
                if col in feats and isinstance(feats[col], dict) and "names" in feats[col]:
                    inferred_names = list(feats[col]["names"])
                    break

    records: List[SampleRecord] = []
    for fpath in files:
        table = pq.read_table(fpath)
        cols = table.column_names
        img_col = "image" if "image" in cols else ("img" if "img" in cols else cols[0])
        lbl_col = None
        for cand in ("label", "fine_label", "class", "target"):
            if cand in cols:
                lbl_col = cand
                break
        if lbl_col is None:
            raise ValueError(f"Could not find label column in {fpath}: {cols}")

        imgs = table[img_col].to_pylist()
        lbls = table[lbl_col].to_pylist()
        for raw_img, lbl in zip(imgs, lbls):
            lbl_int = int(lbl)
            cname = inferred_names[lbl_int] if (inferred_names and 0 <= lbl_int < len(inferred_names)) else str(lbl_int)
            records.append(
                SampleRecord(
                    image=_decode_pil(raw_img),
                    label=lbl_int,
                    class_name=cname,
                    domain=domain,
                    concept_id=cname.lower().replace("_", " "),
                )
            )
            if max_samples is not None and len(records) >= max_samples:
                if inferred_names is None:
                    max_l = max(r.label for r in records)
                    inferred_names = [f"class_{i}" for i in range(max_l + 1)]
                return inferred_names, records

    if inferred_names is None:
        max_l = max((r.label for r in records), default=-1)
        inferred_names = [f"class_{i}" for i in range(max_l + 1)]
    return inferred_names, records

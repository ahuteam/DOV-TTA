"""Hendrycks-style visual corruptions for val_calib (Shot Noise, Motion Blur)
and DOCO-style Far-OOV corruption injection (Gaussian Noise, Defocus Blur, Fog, Contrast, Snow).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, zoom


def _to_np_float(img: Image.Image) -> np.ndarray:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def _to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def gaussian_noise(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    c = [0.08, 0.12, 0.18, 0.26, 0.38][severity - 1]
    x = _to_np_float(img)
    r = rng if rng is not None else np.random.default_rng(0)
    return _to_pil(x + r.normal(0.0, c, size=x.shape).astype(np.float32))


def shot_noise(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    c = [60, 25, 12, 5, 3][severity - 1]
    x = np.clip(_to_np_float(img), 0.0, 1.0)
    r = rng if rng is not None else np.random.default_rng(0)
    return _to_pil(r.poisson(x * c) / float(c))


def defocus_blur(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    radius = [1.5, 2.2, 3.0, 4.0, 5.2][severity - 1]
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def motion_blur(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    k = [5, 8, 11, 15, 20][severity - 1]
    x = _to_np_float(img)
    # 1D diagonal motion blur kernel via separable shift-average
    out = np.zeros_like(x)
    half = k // 2
    for offset in range(-half, -half + k):
        shifted = np.roll(np.roll(x, offset, axis=0), offset, axis=1)
        out += shifted
    return _to_pil(out / float(k))


def fog(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    alpha = [0.25, 0.38, 0.50, 0.62, 0.72][severity - 1]
    x = _to_np_float(img)
    h, w, _ = x.shape
    r = rng if rng is not None else np.random.default_rng(0)
    low = r.uniform(0.6, 1.0, size=(8, 8)).astype(np.float32)
    fog_map = zoom(low, (h / 8.0, w / 8.0), order=1)[:h, :w]
    fog_map = gaussian_filter(fog_map, sigma=max(h, w) / 16.0)
    fog_map = fog_map[:, :, None]
    out = (1.0 - alpha) * x + alpha * fog_map
    return _to_pil(out)


def contrast(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    c = [0.4, 0.3, 0.2, 0.1, 0.05][severity - 1]
    x = _to_np_float(img)
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return _to_pil((x - means) * c + means)


def snow(img: Image.Image, severity: int = 5, rng: np.random.Generator | None = None) -> Image.Image:
    density = [0.05, 0.09, 0.14, 0.20, 0.28][severity - 1]
    x = _to_np_float(img)
    h, w, _ = x.shape
    r = rng if rng is not None else np.random.default_rng(0)
    flakes = (r.random((h, w)) < density).astype(np.float32)
    flakes = gaussian_filter(flakes, sigma=1.2)
    flakes = np.clip(flakes * 3.5, 0.0, 0.85)[:, :, None]
    out = x * (1.0 - 0.5 * flakes) + flakes
    return _to_pil(out)


CORRUPTIONS = {
    "clean": lambda img, severity=5, rng=None: img.convert("RGB"),
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "defocus_blur": defocus_blur,
    "motion_blur": motion_blur,
    "fog": fog,
    "contrast": contrast,
    "snow": snow,
}


def apply_corruption(img: Image.Image, name: str, severity: int = 5, seed: int = 0) -> Image.Image:
    if name not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption '{name}'. Available: {list(CORRUPTIONS.keys())}")
    rng = np.random.default_rng(seed)
    return CORRUPTIONS[name](img, severity=severity, rng=rng)

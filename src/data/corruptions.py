"""Deterministic pure NumPy/SciPy/OpenCV/Pillow implementation of all 15 ImageNet-C corruptions.

Avoids `wand` / `libmagickwand-dev` and deprecated Pillow/skimage issues on Kaggle,
requiring 0 GB extra disk space by generating corruptions deterministically on-the-fly.
"""

import io
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as scizoom
from torch.utils.data import Dataset

CORRUPTION_NAMES: Tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)


def _disk_kernel(radius: int, alias_blur: float = 0.1) -> np.ndarray:
    if radius <= 8:
        size = np.arange(-8, 8 + 1)
    else:
        size = np.arange(-radius, radius + 1)
    x, y = np.meshgrid(size, size)
    kernel = ((x ** 2 + y ** 2) <= radius ** 2).astype(np.float32)
    kernel /= max(kernel.sum(), 1e-8)
    kernel = cv2.GaussianBlur(kernel, ksize=(3, 3), sigmaX=alias_blur)
    kernel /= max(kernel.sum(), 1e-8)
    return kernel


def _motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(size) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = kernel.sum()
    return kernel / s if s > 0 else np.ones((k, k), dtype=np.float32) / (k * k)


def _plasma_fractal(h: int, w: int, rng: np.random.Generator, wibbledecay: float = 3.0) -> np.ndarray:
    """Multi-octave procedural fractal map in [0, 1] of shape (h, w)."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 1.0
    total_w = 0.0
    for octave in range(5):
        gh = max(2, h // (2 ** (4 - octave)))
        gw = max(2, w // (2 ** (4 - octave)))
        grid = rng.random((gh, gw)).astype(np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += weight * up
        total_w += weight
        weight /= wibbledecay
    acc /= max(total_w, 1e-8)
    acc = (acc - acc.min()) / max(acc.max() - acc.min(), 1e-8)
    return acc


def apply_corruption(
    image: np.ndarray,
    corruption_name: str,
    severity: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Apply one of the 15 ImageNet-C corruptions deterministically.

    Args:
        image: uint8 RGB numpy array of shape (H, W, 3).
        corruption_name: one of CORRUPTION_NAMES.
        severity: integer in [1, 5].
        seed: deterministic RNG seed.

    Returns:
        Corrupted uint8 RGB numpy array of shape (H, W, 3).
    """
    if severity < 1 or severity > 5:
        raise ValueError(f"Severity must be in 1..5, got {severity}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8 array, got shape {image.shape}")

    rng = np.random.default_rng(seed)
    h, w, _ = image.shape
    x = image.astype(np.float32) / 255.0
    s = severity - 1

    if corruption_name == "gaussian_noise":
        c = [0.08, 0.12, 0.18, 0.26, 0.38][s]
        out = np.clip(x + rng.normal(0.0, c, size=x.shape).astype(np.float32), 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "shot_noise":
        c = [60.0, 25.0, 12.0, 5.0, 3.0][s]
        out = np.clip(rng.poisson(np.clip(x, 0.0, 1.0) * c) / c, 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "impulse_noise":
        c = [0.03, 0.06, 0.09, 0.17, 0.27][s]
        out = x.copy()
        mask = rng.random((h, w))
        salt = mask < (c * 0.5)
        pepper = (mask >= (c * 0.5)) & (mask < c)
        out[salt] = 1.0
        out[pepper] = 0.0
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "defocus_blur":
        radius, alias_blur = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][s]
        kernel = _disk_kernel(radius=radius, alias_blur=alias_blur)
        channels = [cv2.filter2D(x[:, :, ch], -1, kernel) for ch in range(3)]
        out = np.clip(np.stack(channels, axis=-1), 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "glass_blur":
        sigma, max_delta, iterations = [(0.7, 1, 2), (0.9, 2, 1), (1.0, 2, 3), (1.1, 3, 2), (1.5, 4, 2)][s]
        blurred = np.stack([gaussian_filter(x[:, :, ch], sigma=sigma) for ch in range(3)], axis=-1)
        out = blurred.copy()
        for _ in range(iterations):
            dy = rng.integers(-max_delta, max_delta + 1, size=(h, w))
            dx = rng.integers(-max_delta, max_delta + 1, size=(h, w))
            yy = np.clip(np.arange(h)[:, None] + dy, 0, h - 1)
            xx = np.clip(np.arange(w)[None, :] + dx, 0, w - 1)
            out = out[yy, xx]
        out = np.stack([gaussian_filter(out[:, :, ch], sigma=sigma) for ch in range(3)], axis=-1)
        return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

    if corruption_name == "motion_blur":
        ksize = [7, 11, 15, 19, 25][s]
        angle = float(rng.uniform(-45.0, 45.0))
        kernel = _motion_kernel(ksize, angle)
        channels = [cv2.filter2D(x[:, :, ch], -1, kernel) for ch in range(3)]
        out = np.clip(np.stack(channels, axis=-1), 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "zoom_blur":
        zoom_factors = [
            np.arange(1.0, 1.11, 0.02),
            np.arange(1.0, 1.16, 0.02),
            np.arange(1.0, 1.21, 0.025),
            np.arange(1.0, 1.26, 0.025),
            np.arange(1.0, 1.31, 0.03),
        ][s]
        acc = x.copy()
        for zf in zoom_factors:
            zh = max(h, int(round(h * zf)))
            zw = max(w, int(round(w * zf)))
            zoomed = cv2.resize(x, (zw, zh), interpolation=cv2.INTER_LINEAR)
            y0 = (zh - h) // 2
            x0 = (zw - w) // 2
            acc += zoomed[y0 : y0 + h, x0 : x0 + w]
        out = np.clip(acc / (len(zoom_factors) + 1.0), 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "snow":
        mean_val, std_val, thresh, ksize, alpha_orig = [
            (0.1, 0.3, 0.55, 7, 0.8),
            (0.2, 0.3, 0.50, 9, 0.7),
            (0.55, 0.3, 0.52, 11, 0.65),
            (0.55, 0.3, 0.45, 13, 0.6),
            (0.55, 0.3, 0.40, 15, 0.55),
        ][s]
        snow_layer = rng.normal(mean_val, std_val, size=(h, w)).astype(np.float32)
        snow_layer = np.clip(snow_layer, 0.0, 1.0)
        snow_layer[snow_layer < thresh] = 0.0
        angle = float(rng.uniform(-135.0, -45.0))
        kernel = _motion_kernel(ksize, angle)
        snow_streaks = cv2.filter2D(snow_layer, -1, kernel)
        snow_streaks = np.clip(snow_streaks * 2.5, 0.0, 1.0)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        tint = np.maximum(x, gray[:, :, None] * 1.5 + 0.5)
        out = alpha_orig * x + (1.0 - alpha_orig) * tint + snow_streaks[:, :, None]
        return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

    if corruption_name == "frost":
        alpha_img, alpha_frost = [(1.0, 0.4), (0.8, 0.6), (0.7, 0.7), (0.65, 0.7), (0.6, 0.75)][s]
        crystal = _plasma_fractal(h, w, rng, wibbledecay=2.0)
        fine = rng.normal(0.5, 0.2, size=(h, w)).astype(np.float32)
        frost_map = np.clip(0.75 * crystal + 0.25 * fine, 0.0, 1.0)
        frost_rgb = np.stack(
            [frost_map * 0.88 + 0.10, frost_map * 0.94 + 0.06, np.clip(frost_map * 1.05 + 0.05, 0.0, 1.0)],
            axis=-1,
        )
        out = np.clip(alpha_img * x + alpha_frost * frost_rgb, 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "fog":
        fog_strength, decay = [(1.5, 2.0), (2.0, 2.0), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4)][s]
        max_val = max(float(x.max()), 1e-6)
        fog_map = _plasma_fractal(h, w, rng, wibbledecay=decay)
        out = x + fog_strength * fog_map[:, :, None]
        out = np.clip(out * max_val / (max_val + fog_strength), 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "brightness":
        c = [0.1, 0.2, 0.3, 0.4, 0.5][s]
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + c * 255.0, 0.0, 255.0)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if corruption_name == "contrast":
        c = [0.4, 0.3, 0.2, 0.1, 0.05][s]
        means = x.mean(axis=(0, 1), keepdims=True)
        out = np.clip((x - means) * c + means, 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if corruption_name == "elastic_transform":
        alpha, sigma = [(244 * 2, 244 * 0.7), (244 * 2, 244 * 0.08), (244 * 0.05, 244 * 0.01),
                        (244 * 0.07, 244 * 0.01), (244 * 0.12, 244 * 0.01)][s]
        scale = min(h, w) / 244.0
        dx = gaussian_filter(rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32), sigma * scale) * (alpha * scale)
        dy = gaussian_filter(rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32), sigma * scale) * (alpha * scale)
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        coords_y = np.clip(yy + dy, 0, h - 1)
        coords_x = np.clip(xx + dx, 0, w - 1)
        out = np.stack(
            [map_coordinates(x[:, :, ch], [coords_y, coords_x], order=1, mode="reflect") for ch in range(3)],
            axis=-1,
        )
        return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

    if corruption_name == "pixelate":
        c = [0.6, 0.5, 0.4, 0.3, 0.25][s]
        pil_img = Image.fromarray(image)
        small = pil_img.resize((max(1, int(w * c)), max(1, int(h * c))), resample=Image.BOX)
        restored = small.resize((w, h), resample=Image.NEAREST)
        return np.asarray(restored, dtype=np.uint8)

    if corruption_name == "jpeg_compression":
        quality = [25, 18, 15, 10, 7][s]
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

    raise ValueError(f"Unknown corruption_name '{corruption_name}'. Choose from {CORRUPTION_NAMES}")


class CorruptedDatasetWrapper(Dataset):
    """Wraps a raw-PIL dataset to apply deterministic ImageNet-C corruption before tensor normalization."""

    def __init__(
        self,
        base_dataset: Dataset,
        corruption_name: str,
        severity: int,
        pre_transform: Optional[Callable] = None,
        post_transform: Optional[Callable] = None,
        base_seed: int = 12345,
    ) -> None:
        self.base_dataset = base_dataset
        self.corruption_name = corruption_name
        self.severity = severity
        self.pre_transform = pre_transform
        self.post_transform = post_transform
        self.base_seed = base_seed

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        item = self.base_dataset[idx]
        img, target = item[0], item[1]
        if self.pre_transform is not None:
            img = self.pre_transform(img)
        arr = np.asarray(img, dtype=np.uint8)
        corrupted = apply_corruption(
            arr,
            corruption_name=self.corruption_name,
            severity=self.severity,
            seed=self.base_seed + idx * 31 + self.severity,
        )
        out_img = Image.fromarray(corrupted)
        if self.post_transform is not None:
            out_img = self.post_transform(out_img)
        return out_img, target

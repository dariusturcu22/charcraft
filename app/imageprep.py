"""Image loading, background removal and artwork quality checks."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 40_000_000

WORK_SIZE = 480          # longest side of the character after normalisation (px)
MAX_SIDE = 1400          # images are downscaled to this on load


class UnsuitableImage(ValueError):
    """Raised with a user-facing (English) message when an image can't be processed."""


@dataclass
class Prepared:
    rgb: np.ndarray          # HxWx3 uint8, background painted white
    mask: np.ndarray         # HxW uint8 (1 = character)
    cut_bottom: bool         # character was cropped by the bottom edge of the original
    bg_source: str           # "alpha" | "uniform"


def load_image(data: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode any PIL-readable image. Returns (rgb uint8, alpha uint8 or None)."""
    try:
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))      # cheap JPEG downscale while decoding
        im = ImageOps.exif_transpose(im)
        im.load()
        if max(im.size) > MAX_SIDE:                 # keep memory low on small servers
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    except Image.DecompressionBombError:
        raise UnsuitableImage("This image is way too large. Please upload something under 40 megapixels.")
    except Exception:
        raise UnsuitableImage("We couldn't read that file. Please upload a PNG, JPG, WEBP or similar image.")
    alpha = None
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = np.array(im.convert("RGBA"))
        a = rgba[..., 3]
        if (a < 250).mean() > 0.01:
            alpha = a
            # composite on white so transparent pixels never read as black
            f = a[..., None].astype(np.float32) / 255
            rgb = (rgba[..., :3] * f + 255 * (1 - f)).astype(np.uint8)
            return rgb, alpha
        return rgba[..., :3].copy(), None
    return np.array(im.convert("RGB")), None


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    flood = np.pad(mask.astype(np.uint8), 1).copy()
    cv2.floodFill(flood, None, (0, 0), 2)
    return (flood[1:-1, 1:-1] != 2).astype(np.uint8)


def _components(mask: np.ndarray):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return lab, areas


def _downscale(rgb: np.ndarray, alpha: np.ndarray | None, max_side: int = 1400):
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return rgb, alpha
    size = (max(1, round(w * s)), max(1, round(h * s)))
    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    if alpha is not None:
        alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    return rgb, alpha


def foreground_mask(rgb: np.ndarray, alpha: np.ndarray | None) -> tuple[np.ndarray, str]:
    """Separate the character from its background (transparent or plain-coloured)."""
    if alpha is not None:
        mask = (alpha >= 128).astype(np.uint8)
        source = "alpha"
    else:
        lab = _lab(rgb)
        h, w = mask_shape = rgb.shape[:2]
        b = max(2, round(0.004 * max(h, w)))
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        close = np.linalg.norm(border - bg, axis=1) < 10
        if close.mean() < 0.55:
            raise UnsuitableImage(
                "The background is too busy to remove automatically. Use an image with a plain "
                "(single-colour) or transparent background.")
        dist = np.linalg.norm(lab - bg, axis=2)
        cand = (dist < 14).astype(np.uint8)
        n, lbl = cv2.connectedComponents(cand, connectivity=4)
        edge_labels = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
        edge_labels = edge_labels[edge_labels != 0]
        bgmask = np.isin(lbl, edge_labels)
        mask = (~bgmask).astype(np.uint8)
        source = "uniform"
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if mask.sum() == 0:
        raise UnsuitableImage("We couldn't find a character in this image.")
    lab_, areas = _components(mask)
    keep = 1 + int(np.argmax(areas))
    main = (lab_ == keep).astype(np.uint8)
    others = np.sort(areas)[::-1][1:]
    if len(others) and others[0] > 0.25 * areas.max():
        raise UnsuitableImage(
            "This looks like more than one subject. Please upload one character per image.")
    return _fill_holes(main), source


def prepare_character(rgb: np.ndarray, alpha: np.ndarray | None, margin: float = 0.03) -> Prepared:
    """Remove the background, crop to the character and normalise its size to WORK_SIZE."""
    rgb, alpha = _downscale(rgb, alpha)
    mask, source = foreground_mask(rgb, alpha)
    H, W = mask.shape
    frac = mask.mean()
    if frac < 0.02:
        raise UnsuitableImage("The character is too small in this image. Crop closer and try again.")
    if frac > 0.97:
        raise UnsuitableImage(
            "We couldn't tell the character apart from the background. Use an image with a plain "
            "or transparent background.")
    ys, xs = np.where(mask)
    bottom_run = mask[-1].mean()
    cut_bottom = bottom_run > 0.08
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = rgb.copy()
    rgb[mask == 0] = 255
    side = max(y1 - y0, x1 - x0)
    pad = int(round(margin * side)) + 2
    crop_rgb = np.full((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad, 3), 255, np.uint8)
    crop_rgb[pad:pad + y1 - y0, pad:pad + x1 - x0] = rgb[y0:y1, x0:x1]
    crop_mask = np.zeros(crop_rgb.shape[:2], np.uint8)
    crop_mask[pad:pad + y1 - y0, pad:pad + x1 - x0] = mask[y0:y1, x0:x1]
    if cut_bottom:  # keep the cropped edge flush with the image border, like the original
        crop_rgb, crop_mask = crop_rgb[:-pad], crop_mask[:-pad]
    s = WORK_SIZE / side
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    size = (max(1, round(crop_rgb.shape[1] * s)), max(1, round(crop_rgb.shape[0] * s)))
    crop_rgb = cv2.resize(crop_rgb, size, interpolation=interp)
    crop_mask = (cv2.resize(crop_mask * 255, size, interpolation=cv2.INTER_LINEAR) >= 128).astype(np.uint8)
    crop_rgb[crop_mask == 0] = 255
    return Prepared(crop_rgb, _fill_holes(crop_mask), cut_bottom, source)


def line_art_mask(rgb: np.ndarray, kernel_px: int = 3, thresh: float = 40.0) -> np.ndarray:
    """Thin dark strokes (outlines) via a morphological black-hat on lightness."""
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kernel_px + 1, 2 * kernel_px + 1))
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k)
    return bh > thresh


def check_line_art(p: Prepared) -> dict:
    """Reject artwork without usable outlines (flat colour, painterly, photo-like or very messy)."""
    from skimage.morphology import skeletonize

    lines = line_art_mask(p.rgb) & (cv2.dilate(p.mask, np.ones((5, 5), np.uint8)) > 0)
    inner = cv2.erode(p.mask, np.ones((9, 9), np.uint8)) > 0
    fg = max(1, int(p.mask.sum()))
    density = float((lines & inner).sum()) / fg
    skel = skeletonize(lines & inner)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(skel.astype(np.uint8), 8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    total = max(1, int(sizes.sum()))
    coherence = float(sizes[sizes >= 25].sum()) / total   # share of skeleton in long strokes
    fragments = float((sizes < 8).sum()) / max(1.0, fg / 1000)  # tiny bits per 1000 fg px
    metrics = dict(line_density=round(density, 4), stroke_coherence=round(coherence, 3),
                   fragments_per_kpx=round(fragments, 2))
    if density < 0.012:
        raise UnsuitableImage(
            "This artwork doesn't have clear outlines (line art), so we can't make the face details. "
            "Try a drawing with visible dark outlines.")
    if coherence < 0.55 or fragments > 6 or density > 0.32:
        raise UnsuitableImage(
            "This artwork is too messy or detailed to turn into a cookie cutter. Try a cleaner "
            "drawing with clear, simple outlines.")
    return metrics

"""
Heuristic "AI Tell" rubric engine.

Scores a single image against a fixed aesthetic checklist that catches the
visual signatures of generic AI-generated/AI-assisted output: default
purple/blue accents, uncanny mirror symmetry, uniform equal-weight grids,
dead-center composition, and flat stock-photo contrast.

Everything here runs on Pillow + numpy only — no network call, no API key,
no model weights. It is a compositional/statistical proxy for the checklist,
not a forensic "is this AI" detector (that's a much harder, less reliable
problem — see README for why this MVP deliberately does not attempt it).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# Tailwind/shadcn default accent hues that show up constantly in
# AI-generated UI mockups and gradients. RGB, 0-255.
DEFAULT_ACCENT_COLORS = {
    "violet-500": (139, 92, 246),
    "indigo-500": (99, 102, 241),
    "blue-500": (59, 130, 246),
    "blue-600": (37, 99, 235),
    "purple-600": (147, 51, 234),
}
ACCENT_MATCH_DISTANCE = 40  # euclidean RGB distance considered "a match"

MAX_DIM = 400  # downscale for speed; heuristics don't need full-res


def _load_image(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((MAX_DIM, MAX_DIM))
    return img


def _check_default_accent(arr: np.ndarray) -> dict:
    """Flag if a large share of pixels sit near a known default UI accent."""
    pixels = arr.reshape(-1, 3).astype(np.float32)
    # Subsample for speed on larger thumbnails.
    if len(pixels) > 20000:
        idx = np.random.default_rng(0).choice(len(pixels), 20000, replace=False)
        pixels = pixels[idx]

    best_hit_fraction = 0.0
    best_name = None
    for name, rgb in DEFAULT_ACCENT_COLORS.items():
        dist = np.linalg.norm(pixels - np.array(rgb, dtype=np.float32), axis=1)
        fraction = float((dist < ACCENT_MATCH_DISTANCE).mean())
        if fraction > best_hit_fraction:
            best_hit_fraction = fraction
            best_name = name

    score = min(100, round(best_hit_fraction * 400))  # 25% coverage -> 100
    return {
        "id": "default_accent",
        "label": "Default Tailwind/shadcn accent color",
        "score": score,
        "triggered": score >= 35,
        "detail": (
            f"~{best_hit_fraction*100:.1f}% of sampled pixels match '{best_name}', "
            "a default AI-UI accent color."
            if best_name else "No default-accent color cluster detected."
        ),
        "fix": (
            "Cut the default palette. Keep deep neutrals everywhere and allow "
            "exactly one saturated, deliberately chosen accent color — not the "
            "hue every AI tool ships with out of the box."
        ),
    }


def _check_mirror_symmetry(arr: np.ndarray) -> dict:
    """Uncanny left-right symmetry is a common AI-face and AI-hero tell."""
    gray = arr.mean(axis=2)
    flipped = np.fliplr(gray)
    diff = np.abs(gray - flipped)
    # Normalize by the image's own contrast range (both diff and spread are
    # on the same 0-255 pixel-value scale) so this isn't fooled by
    # flat/blank images (which are "symmetric" trivially but for a
    # different reason, caught separately by the blandness check).
    spread = gray.std() + 1e-6
    normalized_diff = float(diff.mean() / spread)
    symmetry_score = max(0.0, 1.0 - normalized_diff)  # empirical scaling
    score = min(100, round(symmetry_score * 100))
    return {
        "id": "mirror_symmetry",
        "label": "Uncanny mirror symmetry",
        "score": score,
        "triggered": score >= 70,
        "detail": f"Left/right halves are {score}% similar after mirroring.",
        "fix": (
            "Break the mirror. Shift the subject off-center, use an "
            "unconventional angle or crop, and let one side carry more "
            "visual weight than the other — real photography is rarely "
            "this symmetric."
        ),
    }


def _check_grid_uniformity(arr: np.ndarray) -> dict:
    """Equal-weight NxN grid layouts (the 'uniform card grid' AI tell)."""
    n = 4
    h, w, _ = arr.shape
    ch, cw = h // n, w // n
    if ch == 0 or cw == 0:
        return {
            "id": "grid_uniformity",
            "label": "Uniform equal-weight grid",
            "score": 0,
            "triggered": False,
            "detail": "Image too small to evaluate grid structure.",
            "fix": "",
        }
    cell_means = np.array(
        [
            arr[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].mean(axis=(0, 1))
            for i in range(n)
            for j in range(n)
        ]
    )
    # Low variance across cells => visually equal-weight grid, no hierarchy.
    cell_variance = float(cell_means.var(axis=0).mean())
    uniformity = max(0.0, 1.0 - cell_variance / 900)  # empirical scaling
    score = min(100, round(uniformity * 100))
    return {
        "id": "grid_uniformity",
        "label": "Uniform equal-weight grid",
        "score": score,
        "triggered": score >= 65,
        "detail": f"A {n}x{n} scan shows {score}% cell-to-cell uniformity.",
        "fix": (
            "Break grid parity. Give one element a dramatically different "
            "size or weight than its neighbors so the eye has a clear place "
            "to land first, instead of every section reading as equal."
        ),
    }


def _check_center_composition(arr: np.ndarray) -> dict:
    """Dead-center focal point = the 'center hero, button below' AI default."""
    gray = arr.mean(axis=2)
    gy, gx = np.gradient(gray)
    energy = np.hypot(gx, gy)
    total = energy.sum()
    if total <= 0:
        return {
            "id": "center_composition",
            "label": "Dead-center composition",
            "score": 0,
            "triggered": False,
            "detail": "No detectable visual energy to score.",
            "fix": "",
        }
    h, w = energy.shape
    ys, xs = np.mgrid[0:h, 0:w]
    cy = float((energy * ys).sum() / total) / h  # 0-1
    cx = float((energy * xs).sum() / total) / w  # 0-1
    dist_from_center = np.hypot(cx - 0.5, cy - 0.5)  # 0 = dead center
    centeredness = max(0.0, 1.0 - dist_from_center * 2.5)
    score = min(100, round(centeredness * 100))
    return {
        "id": "center_composition",
        "label": "Dead-center composition",
        "score": score,
        "triggered": score >= 70,
        "detail": (
            f"Visual weight centers at ({cx*100:.0f}%, {cy*100:.0f}%) of the frame "
            f"— {score}% dead-center."
        ),
        "fix": (
            "Move the focal point off the centerline. Use rule-of-thirds or "
            "an intentionally asymmetric crop instead of centered text over "
            "a centered subject with a button underneath."
        ),
    }


def _check_blandness(arr: np.ndarray) -> dict:
    """Low contrast + low saturation variance = 'stock photo' blankness."""
    img = Image.fromarray(arr)
    hsv = np.array(img.convert("HSV"))
    saturation = hsv[:, :, 1].astype(np.float32)
    luminance = arr.mean(axis=2)

    sat_std = float(saturation.std())
    lum_std = float(luminance.std())
    # Both low => bland. Empirical scaling based on typical 0-255 spreads.
    blandness = max(0.0, 1.0 - ((sat_std + lum_std) / 2) / 70)
    score = min(100, round(blandness * 100))
    return {
        "id": "blandness",
        "label": "Stock-photo blankness",
        "score": score,
        "triggered": score >= 60,
        "detail": (
            f"Saturation spread {sat_std:.1f}, luminance spread {lum_std:.1f} "
            f"(both low = flat lighting, low tension)."
        ),
        "fix": (
            "Add real light. Give the shot a clear light source, direction, "
            "and shadow depth instead of even, shadowless studio-flat "
            "lighting — flatness reads as generic before anything else does."
        ),
    }


CHECKS = [
    _check_default_accent,
    _check_mirror_symmetry,
    _check_grid_uniformity,
    _check_center_composition,
    _check_blandness,
]


@dataclass
class Scorecard:
    overall_score: int
    verdict: str
    checks: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "overall_score": self.overall_score,
            "verdict": self.verdict,
            "checks": self.checks,
        }


def _verdict_for(score: int) -> str:
    if score >= 65:
        return "Reads as generic AI output"
    if score >= 35:
        return "Some AI tells present"
    return "Looks distinctly directed"


def score_image(image_bytes: bytes) -> Scorecard:
    """Run the full rubric against one image and return a Scorecard."""
    img = _load_image(image_bytes)
    arr = np.array(img)

    checks = [check(arr) for check in CHECKS]
    overall = round(sum(c["score"] for c in checks) / len(checks))

    return Scorecard(
        overall_score=overall,
        verdict=_verdict_for(overall),
        checks=checks,
    )

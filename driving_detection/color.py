"""Classical color recognition of a traffic light inside a detected box."""

import cv2
import numpy as np

from bdd_data import load_image
from evaluation import COLOR_CLASSES, match_boxes

UNKNOWN = COLOR_CLASSES.index("unknown")
# A lit lamp is both saturated and bright. Same thresholds as in model.ipynb.
S_MIN, V_MIN = 90, 140
# Hue ranges of red (wraps around), yellow and green.
HUE_RANGES = [((0, 10), (165, 179)), ((11, 32),), ((40, 100),)]

# Every crop is resized to this (width, height) before the histogram is computed.
PATCH_SIZE = (16, 32)
HIST_BINS = [12, 3, 3]


def crop_box(img, box):
    """Cut a box out of an image.

    Args:
        img: RGB image.
        box: Box (x1, y1, x2, y2).

    Returns:
        The crop, at least 1x1 pixel.
    """
    h, w = img.shape[:2]
    x1 = int(np.clip(np.floor(box[0]), 0, w - 1))
    y1 = int(np.clip(np.floor(box[1]), 0, h - 1))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 1, w))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 1, h))
    return img[y1:y2, x1:x2]


def lit_shares(crop):
    """Compute the share of lit pixels of every light color.

    Args:
        crop: RGB crop of a traffic light.

    Returns:
        An array (3,) with the shares of red, yellow and green pixels.
    """
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
    lit = (s >= S_MIN) & (v >= V_MIN)
    return np.array(
        [
            np.mean(lit & np.any([(h >= lo) & (h <= hi) for lo, hi in ranges], axis=0))
            for ranges in HUE_RANGES
        ]
    )


def hsv_rule(shares, min_share):
    """Choose the color with the most lit pixels.

    Args:
        shares: Array (N, 3) returned by lit_shares() for every crop.
        min_share: Below this share the color is "unknown".

    Returns:
        An array (N,) of COLOR_CLASSES ids.
    """
    shares = np.asarray(shares).reshape(-1, 3)
    best = shares.argmax(axis=1)
    top = shares.max(axis=1)
    return np.where((top >= min_share) & (top > 0), best, UNKNOWN)


def hist_features(crop):
    """Normalised 3D HSV histogram of the whole crop.

    Args:
        crop: RGB crop of a traffic light.

    Returns:
        A flat feature vector that sums to 1.
    """
    patch = cv2.resize(crop, PATCH_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, HIST_BINS, [0, 180, 0, 256, 0, 256])
    return (hist.ravel() / hist.sum()).astype(np.float32)


def gt_light_crops(samples, min_size=2):
    """Cut out all annotated traffic lights.

    Args:
        samples: Dict of samples.
        min_size: Smaller boxes (width or height in pixels) are skipped.

    Returns:
        A tuple (crops, colors). colors holds COLOR_CLASSES ids.
    """
    crops, colors = [], []
    for s in samples.values():
        img = None
        for box, label in zip(s["boxes"], s["labels"]):
            if label == 0 or min(box[2] - box[0], box[3] - box[1]) < min_size:
                continue
            img = load_image(s) if img is None else img
            crops.append(crop_box(img, box).copy())
            colors.append(label - 1)
    return crops, np.array(colors)


def matched_light_crops(preds, samples):
    """Cut out detected lights that match an annotated light (IoU >= 0.5).

    Args:
        preds: Dict mapping file name to a dict with "boxes" and "scores".
        samples: Dict of samples.

    Returns:
        A tuple (crops, colors). colors holds the true COLOR_CLASSES ids.
    """
    crops, colors = [], []
    for name, s in samples.items():
        p = preds[name]
        is_light = s["labels"] > 0
        matched = match_boxes(p["boxes"], p["scores"], s["boxes"][is_light])
        if not (matched >= 0).any():
            continue
        img = load_image(s)
        for box, j in zip(p["boxes"], matched):
            if j >= 0:
                crops.append(crop_box(img, box).copy())
                colors.append(s["labels"][is_light][j] - 1)
    return crops, np.array(colors)

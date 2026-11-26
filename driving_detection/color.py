"""Classical color recognition of a traffic light inside a detected box."""

import time

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from bdd_data import SEED, load_image
from evaluation import COLOR_CLASSES, match_boxes

UNKNOWN = COLOR_CLASSES.index("unknown")
# A lit lamp is both saturated and bright. Same thresholds as in model.ipynb.
S_MIN, V_MIN = 90, 140
# Hue ranges of red (wraps around), yellow and green.
HUE_RANGES = [((0, 10), (165, 179)), ((11, 32),), ((40, 100),)]

# Every crop is resized to this (width, height) before features are computed.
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


def _histogram(hsv):
    """Normalised 3D histogram of an HSV patch.

    Args:
        hsv: HSV image.

    Returns:
        A flat histogram with HIST_BINS bins that sums to 1.
    """
    hist = cv2.calcHist([hsv], [0, 1, 2], None, HIST_BINS, [0, 180, 0, 256, 0, 256])
    return hist.ravel() / hist.sum()


def hist_features(crop):
    """HSV histogram of the whole crop.

    Args:
        crop: RGB crop of a traffic light.

    Returns:
        A feature vector.
    """
    patch = cv2.resize(crop, PATCH_SIZE, interpolation=cv2.INTER_AREA)
    return _histogram(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)).astype(np.float32)


def parts_hog_features(crop):
    """HSV histograms of the top, middle and bottom part, plus HOG.

    Args:
        crop: RGB crop of a traffic light.

    Returns:
        A feature vector.
    """
    patch = cv2.resize(crop, PATCH_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    # The position of the lit lamp is a hint: red is on top, green at the bottom.
    parts = [_histogram(part) for part in np.array_split(hsv, 3, axis=0)]
    shape = hog(
        cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY),
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
    )
    return np.concatenate([*parts, shape]).astype(np.float32)


FEATURES = {"hist": hist_features, "parts+HOG": parts_hog_features}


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


def oversample(X, y, seed=SEED):
    """Repeat examples of rare classes until all classes are equally large.

    Args:
        X: Features (N, D).
        y: Class ids (N,).
        seed: Random seed.

    Returns:
        A tuple (X, y).
    """
    rng = np.random.default_rng(seed)
    largest = np.bincount(y).max()
    chosen = []
    for c in np.unique(y):
        ids = np.flatnonzero(y == c)
        chosen += [ids, rng.choice(ids, largest - len(ids))]
    chosen = np.concatenate(chosen)
    return X[chosen], y[chosen]


def candidate_models():
    """List the classifiers and parameters that are compared.

    Returns:
        A dict mapping method name to a list of (parameters, unfitted model).
    """
    return {
        "kNN": [
            (
                f"k={k}",
                make_pipeline(
                    StandardScaler(),
                    KNeighborsClassifier(n_neighbors=k, weights="distance"),
                ),
            )
            for k in (3, 5, 11, 21)
        ],
        "SVM linear": [
            (
                f"C={c}",
                make_pipeline(
                    StandardScaler(),
                    LinearSVC(C=c, class_weight="balanced", max_iter=20000),
                ),
            )
            for c in (0.0003, 0.001, 0.01, 0.1)
        ],
        "SVM RBF": [
            (
                f"C={c}",
                make_pipeline(StandardScaler(), SVC(C=c, class_weight="balanced")),
            )
            for c in (0.3, 1, 3, 10)
        ],
        "Random Forest": [
            (
                f"leaf={leaf}",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=leaf,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            )
            for leaf in (1, 3, 10)
        ],
    }


def color_scores(y_true, y_pred):
    """Compute color recognition metrics.

    Args:
        y_true: True COLOR_CLASSES ids.
        y_pred: Predicted COLOR_CLASSES ids.

    Returns:
        A dict with "accuracy", "macro_f1" and precision, recall of every color.
        Macro-F1 averages over the colors present in y_true.
    """
    labels = range(len(COLOR_CLASSES))
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    scores = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=np.unique(y_true),
            average="macro",
            zero_division=0,
        ),
    }
    for name, p, r in zip(COLOR_CLASSES, precision, recall):
        scores[f"prec_{name}"] = p
        scores[f"recall_{name}"] = r
    return scores


def classify(method, crops):
    """Predict the color of every crop.

    Args:
        method: Dict with "features" (function or None) and "predict" (function).
        crops: List of RGB crops.

    Returns:
        An array of COLOR_CLASSES ids.
    """
    if not crops:
        return np.zeros(0, int)
    features = np.stack([method["features"](c) for c in crops])
    return method["predict"](features)


def time_per_image(method, images, boxes):
    """Measure how long the color step takes on one image.

    Args:
        method: Dict accepted by classify().
        images: List of RGB images.
        boxes: List with the detected boxes of every image.

    Returns:
        Mean time in seconds.
    """
    t0 = time.perf_counter()
    for img, image_boxes in zip(images, boxes):
        classify(method, [crop_box(img, b) for b in image_boxes])
    return (time.perf_counter() - t0) / len(images)

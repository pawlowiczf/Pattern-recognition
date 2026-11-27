"""Detection and color metrics shared by the notebooks."""

import json
from pathlib import Path

import numpy as np

# Classes used to score detection (all light colors together).
DET_CLASSES = ["traffic_sign", "traffic_light"]
# Colors are scored separately, on localised lights.
COLOR_CLASSES = ["red", "yellow", "green", "unknown"]
# Maps CLASSES ids to DET_CLASSES ids.
DET_OF_CLASS = np.array([0, 1, 1, 1, 1])


def iou_matrix(a, b):
    """Compute the IoU of every pair of boxes.

    Args:
        a: Boxes (N, 4) in xyxy format.
        b: Boxes (M, 4) in xyxy format.

    Returns:
        An array (N, M) with IoU values.
    """
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(
        a[:, None, 0], b[None, :, 0]
    )
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(
        a[:, None, 1], b[None, :, 1]
    )
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_boxes(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5):
    """Match predictions to ground truth greedily, by descending score.

    Args:
        pred_boxes: Predicted boxes (N, 4).
        pred_scores: Scores (N,).
        gt_boxes: Ground-truth boxes (M, 4).
        iou_thr: Minimum IoU of a match.

    Returns:
        The matched ground-truth index of every prediction, -1 for a false positive.
    """
    matched = np.full(len(pred_boxes), -1)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return matched
    ious = iou_matrix(pred_boxes, gt_boxes)
    for i in np.argsort(-np.asarray(pred_scores), kind="stable"):
        j = ious[i].argmax()
        if ious[i, j] >= iou_thr:
            matched[i] = j
            # This ground-truth box is taken.
            ious[:, j] = -1
    return matched


def match_image(sample, pred, iou_thr=0.5):
    """Match the predictions of one image, separately for every detection class.

    Args:
        sample: A single sample dict.
        pred: Dict with "boxes", "scores" and "labels" (DET_CLASSES ids).
        iou_thr: Minimum IoU of a match.

    Returns:
        One dict per class with prediction indices "tp" and "fp", ground-truth
        indices "fn", and "gt_of_tp" (the ground truth matched by each tp).
    """
    gt_det = DET_OF_CLASS[sample["labels"]]
    out = []
    for d in range(len(DET_CLASSES)):
        pi = np.flatnonzero(pred["labels"] == d)
        gi = np.flatnonzero(gt_det == d)
        matched = match_boxes(
            pred["boxes"][pi], pred["scores"][pi], sample["boxes"][gi], iou_thr
        )
        hit = matched >= 0
        out.append(
            {
                "tp": pi[hit],
                "fp": pi[~hit],
                "gt_of_tp": gi[matched[hit]],
                "fn": np.setdiff1d(gi, gi[matched[hit]]),
            }
        )
    return out


def evaluate(preds, samples, iou_thr=0.5):
    """Compute detection metrics and the color confusion matrix.

    Args:
        preds: Dict mapping file name to a dict with "boxes", "scores",
            "labels" (DET_CLASSES ids) and "colors" (COLOR_CLASSES ids).
        samples: Dict of samples.
        iou_thr: Minimum IoU of a match.

    Returns:
        A tuple (results, confusion). results has TP, FP, FN, precision, recall
        and F1 per class. confusion (4, 4) counts colors of localised lights.
    """
    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in DET_CLASSES}
    # Rows are true colors, columns are predicted colors.
    confusion = np.zeros((4, 4), dtype=int)
    for name, s in samples.items():
        p = preds[name]
        for d, m in enumerate(match_image(s, p, iou_thr)):
            for key in ("tp", "fp", "fn"):
                counts[DET_CLASSES[d]][key] += len(m[key])
            if d == 1:
                # Maps CLASSES ids 1..4 to COLOR_CLASSES ids 0..3.
                true_color = s["labels"][m["gt_of_tp"]] - 1
                np.add.at(confusion, (true_color, p["colors"][m["tp"]]), 1)
    results = {}
    for c, v in counts.items():
        precision = v["tp"] / max(v["tp"] + v["fp"], 1)
        recall = v["tp"] / max(v["tp"] + v["fn"], 1)
        results[c] = {
            **v,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        }
    return results, confusion


def print_results(results, confusion=None):
    """Print detection metrics and the color confusion matrix.

    Args:
        results: Per-class metrics returned by evaluate().
        confusion: Optional color confusion matrix.
    """
    print(
        f"{'class':14s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'prec':>6s} {'recall':>7s} {'F1':>6s}"
    )
    for c, v in results.items():
        print(
            f"{c:14s} {v['tp']:6d} {v['fp']:6d} {v['fn']:6d} {v['precision']:6.1%} {v['recall']:7.1%} {v['f1']:6.1%}"
        )
    if confusion is not None and confusion.sum():
        print(
            f"\nColor accuracy on localised lights: {np.trace(confusion) / confusion.sum():.1%} ({confusion.sum()} lights)"
        )
        print(f"rows = true, columns = predicted: {COLOR_CLASSES}")
        print(confusion)


def save_predictions(preds, path):
    """Save predictions as JSON, one list of boxes per image.

    Every box is stored as {"box", "score", "class"} with a name from
    bdd_data.CLASSES, so any method can be read back with load_predictions().

    Args:
        preds: Predictions in the format expected by evaluate().
        path: Output file.
    """
    saved = {
        name: [
            {
                "box": [round(float(v), 1) for v in box],
                "score": round(float(score), 3),
                "class": "traffic_sign"
                if label == 0
                else f"traffic_light_{COLOR_CLASSES[color]}",
            }
            for box, score, label, color in zip(
                p["boxes"], p["scores"], p["labels"], p["colors"]
            )
        ]
        for name, p in preds.items()
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(saved))


def load_predictions(path):
    """Read predictions written by save_predictions().

    Args:
        path: JSON file.

    Returns:
        Predictions in the format expected by evaluate().
    """
    preds = {}
    for name, items in json.loads(Path(path).read_text()).items():
        is_light = [p["class"] != "traffic_sign" for p in items]
        preds[name] = {
            "boxes": np.array([p["box"] for p in items], np.float32).reshape(-1, 4),
            "scores": np.array([p["score"] for p in items], np.float32),
            "labels": np.array(is_light, int),
            "colors": np.array(
                [
                    COLOR_CLASSES.index(p["class"].rsplit("_", 1)[1]) if light else 0
                    for p, light in zip(items, is_light)
                ],
                int,
            ),
        }
    return preds


def color_scores(confusion):
    """Color accuracy and macro-F1 from a confusion matrix.

    Args:
        confusion: Square matrix of counts, rows are true colors.

    Returns:
        A dict with "accuracy" and "macro_f1". Macro-F1 averages over the
        colors that occur in the ground truth.
    """
    confusion = np.asarray(confusion)
    tp = np.diag(confusion)
    true, pred = confusion.sum(axis=1), confusion.sum(axis=0)
    f1 = 2 * tp / np.maximum(true + pred, 1)
    return {
        "accuracy": tp.sum() / max(confusion.sum(), 1),
        "macro_f1": f1[true > 0].mean() if (true > 0).any() else 0.0,
    }

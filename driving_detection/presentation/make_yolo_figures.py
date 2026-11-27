"""Make the pictures of the YOLO slides (lab 2B) from the saved results.

Run with the project environment:

    ../../.venv/bin/python make_yolo_figures.py

Metrics come from the files written by yolo.ipynb and finetune.ipynb. The only
model run here is the pretrained COCO YOLO on the two example frames.
"""

import ast
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from bdd_data import CLASSES, load_image, load_splits
from color import HUE_RANGES, S_MIN, V_MIN, crop_box, hist_features, lit_shares
from evaluation import load_predictions, match_boxes, match_image
from visualization import CLASS_COLORS, context_crop, draw_boxes

from make_figures import (
    FN,
    FP,
    LAMP_RGB,
    OUT,
    draw_matches,
    example_frames,
    save_chart,
    save_image,
    tile,
)

PRED_DIR = PROJECT_DIR / "predictions"
MODEL_DIR = PROJECT_DIR / "models" / "yolo26n_bdd5"

# RGB colors of the COCO detections, the same as in yolo.ipynb.
COCO_LIGHT, COCO_STOP = (255, 0, 255), (0, 255, 255)

# One color per method in every chart.
METHODS = [
    ("lab 2A", "Lab 2A", "#2a78d6"),
    ("hybrid", "Hybryda", "#eb6834"),
    ("fine-tuned YOLO", "Fine-tuned YOLO", "#1baf7a"),
]
PRED_FILES = [
    "lab2a_test_predictions.json",
    "lab2b_test_predictions.json",
    "lab2b_finetune_test_predictions.json",
]
COLORS_PL = ["czerw.", "żółte", "ziel.", "unkn."]


def style_axes(ax):
    """Keep only a light horizontal grid behind the data.

    Args:
        ax: Matplotlib axes.
    """
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------------------------------------------------------------- photos


def coco_photos(test):
    """Two test frames with the detections of the pretrained COCO model.

    Args:
        test: Test samples.
    """
    model = YOLO(PROJECT_DIR / "yolo26n.pt")
    for tag, prefix in [("stop", "b68445f5-fcfc98f7"), ("wrong", "b657d595")]:
        sample = next(s for n, s in test.items() if n.startswith(prefix))
        img = load_image(sample)
        # Ultralytics expects BGR arrays.
        r = model.predict(
            img[..., ::-1], imgsz=1280, conf=0.25, classes=[9, 11], verbose=False
        )[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        signs = sample["boxes"][sample["labels"] == 0]
        img = draw_boxes(img, signs, CLASS_COLORS["traffic_sign"], 4)
        img = draw_boxes(img, boxes[classes == 9], COCO_LIGHT, 4)
        img = draw_boxes(img, boxes[classes == 11], COCO_STOP, 6)
        save_image(f"y_coco_{tag}.jpg", img, 960)
        print(
            f"coco {tag}: {len(signs)} annotated signs, "
            f"{(classes == 11).sum()} stop, {(classes == 9).sum()} lights"
        )


def finetuned_photos(test, preds):
    """The two result frames of lab 2A, now with the fine-tuned YOLO.

    Args:
        test: Test samples.
        preds: Predictions of the fine-tuned model.
    """
    for tag, sample in example_frames(test).items():
        draw_matches(sample, preds[sample["path"].name], f"y_result_{tag}.jpg")


def color_feature_figures(train):
    """One annotated light with the inputs of both color classifiers.

    Args:
        train: Train samples.
    """
    red = CLASSES.index("traffic_light_red")
    pool = [
        (lit_shares(crop_box(load_image(s), b))[0], n, b)
        for n, s in train.items()
        for b, label in zip(s["boxes"], s["labels"])
        if label == red and 40 <= b[3] - b[1] <= 70
    ]
    # A lamp that covers a usual part of its box, not a close-up of glare.
    _, name, box = min(pool, key=lambda item: abs(item[0] - 0.12))
    crop = crop_box(load_image(train[name]), box)
    height = 480
    width = round(crop.shape[1] * height / crop.shape[0])
    big = cv2.resize(crop, (width, height), interpolation=cv2.INTER_NEAREST)
    save_image("y_color_crop.png", big)

    hsv = cv2.cvtColor(big, cv2.COLOR_RGB2HSV)
    lit = (hsv[..., 1] >= S_MIN) & (hsv[..., 2] >= V_MIN)
    mask = np.full_like(big, 20)
    for rgb, ranges in zip(LAMP_RGB, HUE_RANGES):
        hue = [(hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) for lo, hi in ranges]
        mask[lit & np.any(hue, axis=0)] = rgb
    save_image("y_color_mask.png", mask)

    features = hist_features(crop)
    hue_rgb = cv2.cvtColor(
        np.uint8([[[i * 15 + 7, 220, 220] for i in range(12)]]), cv2.COLOR_HSV2RGB
    )[0]
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    ax.bar(
        range(len(features)), features, width=1, color=np.repeat(hue_rgb, 9, 0) / 255
    )
    ax.set_xticks(range(0, 109, 18), [f"H {i}" for i in range(0, 181, 30)], fontsize=12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, 0))
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xlabel("108 cech: 12 przedziałów H × 3 S × 3 V", fontsize=13)
    save_chart(fig, "y_color_hist.svg")
    shares = lit_shares(crop)
    print(f"color example {name}: lit shares {shares.round(3).tolist()}")


def error_crops(test, preds):
    """Random wrong colors, false positives and false negatives.

    Args:
        test: Test samples.
        preds: Predictions of the fine-tuned model.
    """
    errors = {"color": [], "fp": [], "fn": []}
    for name, s in test.items():
        p = preds[name]
        for d, m in enumerate(match_image(s, p)):
            errors["fp"] += [(s, b, None) for b in p["boxes"][m["fp"]]]
            errors["fn"] += [(s, b, None) for b in s["boxes"][m["fn"]]]
            if d == 1:
                true_colors = s["labels"][m["gt_of_tp"]] - 1
                errors["color"] += [
                    (s, p["boxes"][i], (t, p["colors"][i]))
                    for i, t in zip(m["tp"], true_colors)
                    if p["colors"][i] != t
                ]
    rng = np.random.default_rng(0)
    marks = {"color": FN, "fp": FP, "fn": FN}
    for kind, items in errors.items():
        for k, i in enumerate(rng.choice(len(items), 6, replace=False)):
            s, box, colors = items[i]
            crop = context_crop(load_image(s), box, marks[kind])
            save_image(f"y_{kind}_{k}.png", tile(crop))
            if colors:
                print(
                    f"color error {k}: {COLORS_PL[colors[0]]} -> {COLORS_PL[colors[1]]}"
                )
        print(f"{kind}: {len(items)} cases")


# ---------------------------------------------------------------- charts


def training_chart():
    """Box loss and dev mAP of the fine-tuning, epoch by epoch."""
    log = pd.read_csv(MODEL_DIR / "results.csv")
    best = int(log["epoch"][log["metrics/mAP50-95(B)"].idxmax()])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.7))
    panels = [
        (
            "Strata ramek (box loss)",
            [
                ("train/box_loss", "train", "#8a8a8a", "-"),
                ("val/box_loss", "dev", "#1baf7a", "-"),
            ],
        ),
        (
            "Jakość na dev",
            [
                ("metrics/mAP50(B)", "mAP50", "#1baf7a", "-"),
                ("metrics/mAP50-95(B)", "mAP50-95", "#1baf7a", "--"),
            ],
        ),
    ]
    for ax, (title, lines) in zip(axes, panels):
        for column, label, color, line in lines:
            ax.plot(
                log["epoch"],
                log[column],
                color=color,
                linestyle=line,
                linewidth=2,
                label=label,
            )
        ax.axvline(best, color="#666666", linewidth=1, linestyle=":")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("epoka", fontsize=10)
        ax.tick_params(labelsize=10)
        style_axes(ax)
    axes[1].set_ylim(0, 0.5)
    axes[0].legend(frameon=False, fontsize=10)
    axes[1].legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout(w_pad=3)
    save_chart(fig, "y_chart_training.svg")
    print(f"training: {len(log)} epochs, best {best}")


def f1_chart():
    """Detection F1 of the three methods on lights and signs."""
    table = pd.read_csv(PRED_DIR / "lab2b_comparison.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    width = 0.26
    for i, (key, label, color) in enumerate(METHODS):
        values = [table.loc[key, "light f1"], table.loc[key, "sign f1"]]
        for g, value in enumerate(values):
            x = g + (i - 1) * (width + 0.02)
            if np.isnan(value):
                ax.text(x, 0.01, "brak", ha="center", fontsize=9, color="#666666")
                continue
            ax.bar(x, value, width, color=color, label=label if g == 0 else None)
            ax.text(x, value + 0.012, f"{value:.0%}", ha="center", fontsize=10)
    ax.set_xticks([0, 1], ["sygnalizatory", "znaki"], fontsize=11)
    ax.set_ylim(0, 0.68)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, 0))
    ax.tick_params(axis="y", labelsize=10)
    ax.set_title("F1 na teście", fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(
        frameon=False,
        fontsize=9,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
    )
    save_chart(fig, "y_chart_f1.svg")


def finetuned_confusion():
    """Read the color confusion matrix printed by finetune.ipynb.

    The saved predictions have rounded boxes, so matching them again can differ
    from the notebook by one light.

    Returns:
        An array (4, 4), rows are true colors.
    """
    notebook = json.loads((PROJECT_DIR / "finetune.ipynb").read_text())
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", ""))
            if "rows = true" in text:
                matrix = text[text.index("[[") : text.index("]]") + 2]
                return np.array(
                    ast.literal_eval(re.sub(r"(?<=[\d\]])\s+", ",", matrix))
                )
    raise ValueError("no confusion matrix in finetune.ipynb")


def confusion_chart(test, predictions):
    """Color confusion matrices of the three methods on their own found lights.

    Args:
        test: Test samples.
        predictions: One dict of predictions per method.
    """
    matrices = []
    for preds in predictions[:2]:
        matrix = np.zeros((4, 4), int)
        for name, s in test.items():
            p = preds[name]
            light = p["labels"] > 0
            gt = s["labels"] > 0
            matched = match_boxes(p["boxes"][light], p["scores"][light], s["boxes"][gt])
            for color, j in zip(p["colors"][light], matched):
                if j >= 0:
                    matrix[s["labels"][gt][j] - 1, color] += 1
        matrices.append(matrix)
    matrices.append(finetuned_confusion())

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.65))
    for ax, (_, label, _), matrix in zip(axes, METHODS, matrices):
        share = matrix / matrix.sum(axis=1, keepdims=True).clip(1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect=0.62)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=10,
                color="white" if share[i, j] > 0.55 else "#191919",
            )
        ax.set_xticks(range(4), COLORS_PL, fontsize=9)
        ax.set_yticks(range(4), COLORS_PL, fontsize=9)
        ax.set_title(f"{label} ({matrix.sum()} świateł)", fontsize=11)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("prawda", fontsize=10)
    axes[1].set_xlabel("predykcja", fontsize=10)
    fig.tight_layout(w_pad=1.5)
    save_chart(fig, "y_chart_confusion.svg")
    for (_, label, _), matrix in zip(METHODS, matrices):
        print(f"confusion, {label}: {matrix.tolist()}")


def main():
    """Make every picture of the YOLO slides."""
    OUT.mkdir(parents=True, exist_ok=True)
    train, _, test = load_splits()
    predictions = [load_predictions(PRED_DIR / name) for name in PRED_FILES]
    coco_photos(test)
    finetuned_photos(test, predictions[2])
    color_feature_figures(train)
    error_crops(test, predictions[2])
    training_chart()
    f1_chart()
    confusion_chart(test, predictions)


if __name__ == "__main__":
    main()

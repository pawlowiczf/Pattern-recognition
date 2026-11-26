"""Plotting helpers shared by the notebooks."""

import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from bdd_data import CLASSES, load_image

# RGB colors used for drawing.
CLASS_COLORS = {
    "traffic_sign": (0, 80, 255),
    "traffic_light_red": (255, 0, 0),
    "traffic_light_yellow": (255, 200, 0),
    "traffic_light_green": (0, 200, 0),
    "traffic_light_unknown": (150, 150, 150),
}


def draw_boxes(img, boxes, colors, thickness=2):
    """Draw boxes on a copy of the image.

    Args:
        img: RGB image.
        boxes: Boxes in xyxy format.
        colors: One RGB tuple for all boxes, or a list with one per box.
        thickness: Line thickness.

    Returns:
        The image with boxes drawn.
    """
    if isinstance(colors, tuple):
        colors = [colors] * len(boxes)
    out = img.copy()
    for (x1, y1, x2, y2), color in zip(boxes, colors):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return out


def draw_ground_truth(sample, thickness=2):
    """Load a sample image and draw its annotated boxes in class colors.

    Args:
        sample: A single sample dict.
        thickness: Line thickness.

    Returns:
        The image with boxes drawn.
    """
    colors = [CLASS_COLORS[CLASSES[c]] for c in sample["labels"]]
    return draw_boxes(load_image(sample), sample["boxes"], colors, thickness)


def pick_samples(samples, n=4, seed=0, where=None):
    """Pick random samples.

    Args:
        samples: Dict of samples.
        n: Maximum number of samples to pick.
        seed: Random seed.
        where: Optional function that takes a sample and returns True to keep it.

    Returns:
        A list of samples.
    """
    pool = [s for s in samples.values() if where is None or where(s)]
    return random.Random(seed).sample(pool, min(n, len(pool)))


def plot_grid(items, plot, cols=2, legend=None):
    """Show one subplot per item.

    Args:
        items: Items to show.
        plot: Function called as plot(ax, item) for every item.
        cols: Number of columns.
        legend: Optional dict mapping a label to an RGB tuple.
    """
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 4.5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, item in zip(axes.ravel(), items):
        plot(ax, item)
    if legend:
        handles = [
            patches.Patch(color=np.array(color) / 255, label=label)
            for label, color in legend.items()
        ]
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            fontsize=8,
            frameon=False,
        )
    plt.tight_layout(rect=(0, 0, 1, 0.96 if legend else 1))
    plt.show()


def show_samples(samples, n=4, cols=2, seed=0, where=None):
    """Show random images with their annotated boxes and a legend.

    Args:
        samples: Dict of samples.
        n: Number of images.
        cols: Number of columns.
        seed: Random seed.
        where: Optional function that takes a sample and returns True to keep it.
    """

    def plot(ax, sample):
        ax.imshow(draw_ground_truth(sample))
        a = sample["attributes"]
        ax.set_title(
            f"{sample['path'].name} | {a.get('timeofday')} | {a.get('weather')}",
            fontsize=8,
        )

    plot_grid(pick_samples(samples, n, seed, where), plot, cols, CLASS_COLORS)


# Colors of the compared series in charts, always used in this order.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def plot_bars(ax, table, title):
    """Draw grouped horizontal bars with value labels.

    Args:
        ax: Matplotlib axes.
        table: DataFrame with one row per category and one column per series,
            values between 0 and 1. Missing values are skipped.
        title: Chart title.
    """
    height = 0.8 / len(table.columns)
    for i, (column, color) in enumerate(zip(table.columns, SERIES_COLORS)):
        y = np.arange(len(table)) - 0.4 + (i + 0.5) * height
        bars = ax.barh(y, table[column], height * 0.9, color=color, label=column)
        labels = ["" if np.isnan(v) else f"{v:.1%}" for v in table[column]]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
    ax.set_yticks(np.arange(len(table)), table.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if len(table.columns) > 1:
        ax.legend(
            fontsize=8,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.07),
            ncol=len(table.columns),
        )


def plot_confusions(matrices, labels, cols=3):
    """Draw confusion matrices, shaded by the share of the true class.

    Args:
        matrices: Dict mapping a title to a square matrix of counts
            (rows are true classes, columns are predicted classes).
        labels: Class names.
        cols: Number of columns.
    """
    rows = (len(matrices) + cols - 1) // cols
    _, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, matrix) in zip(axes.ravel(), matrices.items()):
        share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.axis("on")
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(matrix):
            ink = "white" if share[i, j] > 0.55 else "black"
            ax.text(j, i, count, ha="center", va="center", color=ink, fontsize=9)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.show()


def show_crops(crops, titles, cols=8, title=None):
    """Show small image crops in a grid.

    Args:
        crops: List of RGB crops.
        titles: One title per crop.
        cols: Number of columns.
        title: Optional title of the whole figure.
    """
    if not crops:
        print(f"{title}: nothing to show")
        return
    rows = (len(crops) + cols - 1) // cols
    _, axes = plt.subplots(
        rows, cols, figsize=(1.8 * cols, 2.4 * rows), squeeze=False, layout="tight"
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, crop, text in zip(axes.ravel(), crops, titles):
        ax.imshow(crop)
        ax.set_title(text, fontsize=8)
    if title:
        plt.suptitle(title, fontsize=10)
    plt.show()


def plot_threshold_sweep(ax, sweep, chosen, title):
    """Draw precision, recall and F1 against the confidence threshold.

    Args:
        ax: Matplotlib axes.
        sweep: DataFrame indexed by threshold, with "precision", "recall"
            and "f1" columns.
        chosen: Threshold marked with a dashed line.
        title: Chart title.
    """
    for column, color in zip(["precision", "recall", "f1"], SERIES_COLORS):
        ax.plot(sweep.index, sweep[column], color=color, linewidth=2, label=column)
    ax.axvline(chosen, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="confidence threshold", ylim=(0, 1))
    ax.set_title(f"{title}: best F1 at {chosen:.2f}", fontsize=10)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)


def plot_training_curves(results):
    """Draw the losses and dev metrics of an Ultralytics training run.

    Args:
        results: DataFrame read from the results.csv of the run.
    """
    results = results.rename(columns=str.strip)
    losses = [
        c.split("/")[1]
        for c in results.columns
        if c.startswith("train/") and f"val/{c.split('/')[1]}" in results
    ]
    metrics = [c for c in results.columns if c.startswith("metrics/")]
    _, axes = plt.subplots(
        1, len(losses) + 1, figsize=(4.2 * (len(losses) + 1), 3.4), squeeze=False
    )
    for ax, loss in zip(axes[0], losses):
        for split, color in zip(("train", "val"), SERIES_COLORS):
            ax.plot(
                results["epoch"],
                results[f"{split}/{loss}"],
                color=color,
                linewidth=2,
                label="dev" if split == "val" else split,
            )
        ax.set_title(loss.replace("_", " "), fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    ax = axes[0, -1]
    # Four metrics do not fit the three series colors, so the line style differs.
    for column, color, style in zip(
        metrics, SERIES_COLORS + SERIES_COLORS[:1], ["-", "-", "-", "--"]
    ):
        name = column.removeprefix("metrics/").removesuffix("(B)")
        ax.plot(
            results["epoch"],
            results[column],
            color=color,
            linestyle=style,
            linewidth=2,
            label=name,
        )
    ax.set(ylim=(0, 1))
    ax.set_title("dev metrics", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes[0]:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def context_crop(img, box, color, scale=1.5):
    """Cut out a box with its surroundings and mark it.

    Args:
        img: RGB image.
        box: Box (x1, y1, x2, y2).
        color: RGB color of the mark.
        scale: Half of the crop side, in box sizes (at least 30 px).

    Returns:
        A square crop around the box.
    """
    x1, y1, x2, y2 = box
    r = max(x2 - x1, y2 - y1, 30) * scale
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = img.shape[:2]
    left, top = int(max(cx - r, 0)), int(max(cy - r, 0))
    right, bottom = int(min(cx + r, w)), int(min(cy + r, h))
    # Shift the box into the coordinates of the crop.
    shifted = (x1 - left, y1 - top, x2 - left, y2 - top)
    return draw_boxes(img[top:bottom, left:right], [shifted], color, 1)

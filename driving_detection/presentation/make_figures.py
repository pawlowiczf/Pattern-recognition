"""Make all pictures of the presentation from the real data.

Run with the project environment:

    ../../.venv/bin/python make_figures.py

The pipeline functions come from model.ipynb (see nb_pipeline.py), and the test
predictions are the ones saved by that notebook.
"""

import random

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from nb_pipeline import PROJECT_DIR, load_pipeline

lab = load_pipeline()

from bdd_data import (
    CLASSES,
    IMG_H,
    IMG_W,
    TRAIN_ANNOTATIONS,
    TRAIN_IMAGES,
    load_image,
    load_splits,
    load_targets,
)
from evaluation import iou_matrix, load_predictions, match_image
from visualization import (
    CLASS_COLORS,
    draw_boxes,
    draw_ground_truth,
    is_busy,
    pick_samples,
)

OUT = PROJECT_DIR / "presentation" / "public" / "img"

# RGB colors of boxes drawn on photos.
TP, FP, FN = (0, 220, 0), (255, 30, 30), (255, 255, 255)
CANDIDATE, PROPOSAL = (255, 0, 255), (255, 200, 0)
# Colors of the red, yellow and green masks.
LAMP_RGB = [(255, 40, 40), (255, 200, 0), (0, 220, 90)]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": "#191919",
        "axes.labelcolor": "#666666",
        "axes.edgecolor": "#c2c2c2",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "lab2a",
    }
)


# ---------------------------------------------------------------- helpers


def save_image(name, img, width=None, interpolation=cv2.INTER_AREA):
    """Save an RGB or grayscale image.

    Args:
        name: File name inside the output directory.
        img: Image array.
        width: Optional output width. The height keeps the aspect ratio.
        interpolation: OpenCV interpolation used for resizing.
    """
    if width is not None:
        height = round(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, height), interpolation=interpolation)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    options = [cv2.IMWRITE_JPEG_QUALITY, 90] if name.endswith(".jpg") else []
    cv2.imwrite(str(OUT / name), img, options)


def save_chart(fig, name):
    """Save a figure as SVG with a transparent background.

    Args:
        fig: Matplotlib figure.
        name: File name inside the output directory.
    """
    fig.savefig(OUT / name, bbox_inches="tight", transparent=True)
    plt.close(fig)


def zoom(img, window, width, boxes=(), thickness=2):
    """Cut out a window, enlarge it and draw boxes with sharp lines.

    Args:
        img: RGB or grayscale image.
        window: Region (x1, y1, x2, y2) in image pixels.
        width: Output width in pixels.
        boxes: Iterable of (box, color) in image coordinates.
        thickness: Line thickness in output pixels.

    Returns:
        The enlarged crop.
    """
    x1, y1, x2, y2 = window
    scale = width / (x2 - x1)
    out = cv2.resize(
        img[y1:y2, x1:x2],
        (width, round((y2 - y1) * scale)),
        interpolation=cv2.INTER_CUBIC,
    )
    for box, color in boxes:
        shifted = (np.asarray(box[:4]) - (x1, y1, x1, y1)) * scale
        out = draw_boxes(out, [shifted], color, thickness)
    return out


def window_around(box, width, height):
    """A window of a given size centred on a box and kept inside the frame.

    Args:
        box: Box (x1, y1, x2, y2).
        width: Window width.
        height: Window height.

    Returns:
        A tuple (x1, y1, x2, y2) of integers.
    """
    x = int(np.clip((box[0] + box[2]) / 2 - width / 2, 0, IMG_W - width))
    y = int(np.clip((box[1] + box[3]) / 2 - height / 2, 0, IMG_H - height))
    return x, y, x + width, y + height


def tile(img, size=160):
    """Fit a crop into a dark square tile, keeping its aspect ratio.

    Args:
        img: RGB crop.
        size: Side of the tile.

    Returns:
        An RGB array (size, size, 3).
    """
    scale = size / max(img.shape[:2])
    w, h = max(round(img.shape[1] * scale), 1), max(round(img.shape[0] * scale), 1)
    out = np.full((size, size, 3), 32, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top : top + h, left : left + w] = cv2.resize(
        img, (w, h), interpolation=cv2.INTER_CUBIC
    )
    return out


def strip(tiles, gap=8):
    """Join tiles into one row separated by white gaps.

    Args:
        tiles: List of images of equal height.
        gap: Gap in pixels.

    Returns:
        The joined image.
    """
    spacer = np.full((tiles[0].shape[0], gap, 3), 255, np.uint8)
    return np.hstack([p for t in tiles for p in (t, spacer)][:-1])


# ---------------------------------------------------------------- dataset


def dataset_figures(train, dev):
    """Photos, object crops and examples of problems in the data.

    Args:
        train: Train samples.
        dev: Dev samples.
    """
    every = {**train, **dev}

    def find(prefix):
        return next(s for n, s in every.items() if n.startswith(prefix))

    for name, prefix in [
        ("cover", "a3571c65"),
        ("cond_day", "0947dc75"),
        ("cond_night", "95349373"),
        ("cond_rain", "41456314"),
        ("cond_snow", "a933bbf8"),
        ("art_rain", "100a3dd7"),
    ]:
        save_image(f"{name}.jpg", draw_ground_truth(find(prefix), 3), 960)

    # Random crops of every class, large enough to be readable.
    rng = random.Random(4)
    for label, name in enumerate(CLASSES):
        pool = [
            (s, b)
            for s in train.values()
            for b, l in zip(s["boxes"], s["labels"])
            # Yellow lights are rare, so smaller ones are allowed.
            if l == label and b[3] - b[1] >= (14 if name.endswith("yellow") else 18)
        ]
        tiles = []
        for s, (x1, y1, x2, y2) in rng.sample(pool, 9):
            crop = load_image(s)[int(y1) : int(y2) + 1, int(x1) : int(x2) + 1]
            tiles.append(tile(crop))
        save_image(f"crops_{name}.jpg", strip(tiles))

    # A light of median height, pixel by pixel.
    pool = [
        (s, b)
        for s in train.values()
        for b, l in zip(s["boxes"], s["labels"])
        if l == 1 and 19.5 <= b[3] - b[1] <= 20.5 and 8 <= b[2] - b[0] <= 11
    ]
    s, box = pool[3]
    x1, y1, x2, y2 = np.round(box).astype(int)
    pixels = load_image(s)[y1:y2, x1:x2]
    save_image("tiny_pixels.png", pixels, pixels.shape[1] * 20, cv2.INTER_NEAREST)

    back = find("96442ce0")
    unknown = back["boxes"][back["labels"] == CLASSES.index("traffic_light_unknown")]
    biggest = unknown[np.argmax(unknown[:, 3] - unknown[:, 1])]
    save_image(
        "art_unknown.jpg",
        zoom(
            load_image(back),
            window_around(biggest, 240, 160),
            640,
            [(b, CLASS_COLORS["traffic_light_unknown"]) for b in unknown],
        ),
    )

    # The first record of the annotation file, shown as the raw JSON example.
    first = load_targets(TRAIN_ANNOTATIONS)[0]
    frame = {
        "path": TRAIN_IMAGES / first["name"],
        "boxes": np.array([o[:4] for o in first["objects"]], np.float32),
        "labels": np.array([3, 3, 0, 0, 0]),
        "attributes": first["attributes"],
    }
    save_image("json_frame.jpg", draw_ground_truth(frame, 4), 960)
    # Two of its sign boxes mark the same board.
    save_image(
        "art_duplicate.jpg",
        zoom(
            load_image(frame),
            (0, 0, 240, 160),
            640,
            [
                (frame["boxes"][3], CLASS_COLORS["traffic_sign"]),
                (frame["boxes"][4], PROPOSAL),
            ],
            3,
        ),
    )


# ---------------------------------------------------------------- stage 1


def sign_stage(dev):
    """Pictures of the edge-based sign proposals.

    Args:
        dev: Dev samples.
    """
    sample = next(s for n, s in dev.items() if n.startswith("6659db53"))
    img = lab.crop_dashboard(load_image(sample))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, *lab.CANNY)
    dilated = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    raw = np.array([cv2.boundingRect(c) for c in contours], np.float32)
    raw[:, 2:] += raw[:, :2]
    boxes = lab.propose_signs(img)[0]
    gt = sample["boxes"][sample["labels"] == 0]
    overlaps = iou_matrix(gt, boxes)
    hits = [boxes[row.argmax()] for row in overlaps if row.max() >= 0.5]

    window = (250, 60, 890, 460)
    save_image("sign_1_input.jpg", zoom(img, window, 640))
    save_image("sign_3_canny.png", zoom(edges, window, 640))
    save_image(
        "sign_5_contours.jpg", zoom(img, window, 640, [(b, PROPOSAL) for b in raw], 1)
    )
    marks = [(b, PROPOSAL) for b in boxes]
    marks += [(b, CLASS_COLORS["traffic_sign"]) for b in gt]
    marks += [(b, TP) for b in hits]
    save_image("sign_6_filtered.jpg", zoom(img, window, 640, marks, 1))
    print(
        f"signs: {len(raw)} contours, {len(boxes)} candidates, {len(hits)}/{len(gt)} hit"
    )


def light_stage(dev):
    """Pictures of the color blobs and anchors, and of the features of one light.

    Args:
        dev: Dev samples.
    """
    sample = next(s for n, s in dev.items() if n.startswith("15905cba"))
    img = lab.crop_dashboard(load_image(sample))
    gt = lab.gt_boxes(lab.LIGHT, sample)
    gt_box = gt[np.argmax(gt[:, 3] - gt[:, 1])]
    x1, y1, x2, y2 = window_around(gt_box, 128, 96)

    _, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
    lit = ((s >= lab.S_MIN) & (v >= lab.V_MIN)).astype(np.uint8) * 255
    for name, picture in [("light_1_input", img), ("light_5_lit", lit)]:
        enlarged = cv2.resize(
            picture[y1:y2, x1:x2], (512, 384), interpolation=cv2.INTER_NEAREST
        )
        save_image(f"{name}.png", enlarged)

    blobs = lab.light_blobs(img)
    boxes = lab.propose_lights(img)[0]
    overlaps = iou_matrix(gt_box, boxes)[0]
    best = boxes[overlaps.argmax()]
    # The blob inside the annotated box gives one proposal per anchor.
    first = int(overlaps.argmax()) // lab.N_ANCHORS * lab.N_ANCHORS
    own = boxes[first : first + lab.N_ANCHORS]
    cx, cy = (blobs[:, 0] + blobs[:, 2]) / 2, (blobs[:, 1] + blobs[:, 3]) / 2
    inside = (
        (cx >= gt_box[0]) & (cx <= gt_box[2]) & (cy >= gt_box[1]) & (cy <= gt_box[3])
    )
    blob = blobs[np.flatnonzero(inside)[0], :4]
    window = window_around(gt_box, 110, 150)
    save_image(
        "anchor_all.jpg",
        zoom(img, window, 440, [(b, PROPOSAL) for b in own] + [(blob, CANDIDATE)], 3),
    )
    save_image(
        "anchor_best.jpg",
        zoom(img, window, 440, [(gt_box, FN), (best, TP), (blob, CANDIDATE)], 3),
    )
    print(
        f"lights: {len(blobs)} blobs, {len(boxes)} candidates, "
        f"best IoU {overlaps.max():.2f}, blob IoU {iou_matrix(gt_box, blob)[0, 0]:.2f}"
    )
    blob_figures(img, (x1, y1, x2, y2))
    feature_figures(img, best)


def blob_figures(img, window):
    """Pictures of the color masks and the blobs kept as lamps.

    Args:
        img: RGB image.
        window: Region (x1, y1, x2, y2) in image pixels.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lit = (hsv[..., 1] >= lab.S_MIN) & (hsv[..., 2] >= lab.V_MIN)
    colored = np.full_like(img, 20)
    kernel = np.ones((lab.CLOSE, lab.CLOSE), np.uint8)
    for rgb, ranges in zip(LAMP_RGB, lab.HUE_RANGES):
        hue = [(hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) for lo, hi in ranges]
        mask = (lit & np.any(hue, axis=0)).astype(np.uint8)
        colored[cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0] = rgb
    x1, y1, x2, y2 = window
    enlarged = cv2.resize(
        colored[y1:y2, x1:x2], (512, 384), interpolation=cv2.INTER_NEAREST
    )
    save_image("c_light_mask.png", enlarged)
    blobs = lab.light_blobs(img)
    marks = [(b, CANDIDATE) for b in blobs]
    save_image("c_light_blobs.jpg", zoom(img, window, 512, marks, 3))


def anchor_chart():
    """The learned anchors, each drawn around the same square blob."""
    anchors = lab.LIGHT_ANCHORS
    centres, sizes = anchors[:, :2], np.exp(anchors[:, 2:])
    low = np.minimum((centres - sizes / 2).min(axis=0), -0.5) - 0.4
    high = np.maximum((centres + sizes / 2).max(axis=0), 0.5) + 0.4
    fig, axes = plt.subplots(1, len(anchors), figsize=(9.4, 2.9))
    for i, (ax, (cx, cy), (w, h)) in enumerate(zip(axes, centres, sizes)):
        ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, color="#d100d1"))
        ax.add_patch(
            plt.Rectangle(
                (cx - w / 2, cy - h / 2), w, h, fill=False, ec="#2a78d6", lw=2
            )
        )
        ax.set(xlim=(low[0], high[0]), ylim=(high[1], low[1]), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(True)
        ax.spines[:].set_color("#e3e3e3")
        label = f"{w:.1f} × {h:.1f}".replace(".", ",")
        ax.set_title(f"{i + 1}", fontsize=11)
        ax.set_xlabel(label, fontsize=10)
    fig.tight_layout(w_pad=0.6)
    save_chart(fig, "c_anchors.svg")
    print("anchors:", anchors.round(2).tolist())


# ---------------------------------------------------------------- stage 2


def feature_figures(img, box):
    """Pictures of the patch, HOG and color histogram of one candidate.

    Args:
        img: RGB image.
        box: Candidate box of a traffic light.
    """
    x1, y1 = int(box[0]), int(box[1])
    x2, y2 = int(np.ceil(box[2])), int(np.ceil(box[3]))
    size = lab.LIGHT["patch"]
    crop = img[y1:y2, x1:x2]
    save_image("feat_1_crop.png", crop, crop.shape[1] * 8, cv2.INTER_NEAREST)
    patch = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    save_image("feat_2_patch.png", patch, 256, cv2.INTER_NEAREST)
    gray = cv2.resize(
        cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[y1:y2, x1:x2],
        size,
        interpolation=cv2.INTER_AREA,
    )

    cell = size[0] // 4
    rows, cols = size[1] // cell, size[0] // cell
    gradient_figures(gray, cell)

    # Average the normalised block values back onto the cells to draw them.
    blocks = lab.hog(gray[None], cell).reshape(rows - 1, cols - 1, 4, 9)
    cells, hits = np.zeros((rows, cols, 9)), np.zeros((rows, cols, 1))
    # The order of the cells inside a block matches hog() in the notebook.
    for k, (di, dj) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        cells[di : di + rows - 1, dj : dj + cols - 1] += blocks[:, :, k]
        hits[di : di + rows - 1, dj : dj + cols - 1] += 1
    cells /= hits
    cells /= cells.max()
    fig, ax = plt.subplots(figsize=(2.4, 4.8))
    ax.imshow(np.zeros((rows, cols)), cmap="gray", extent=(0, cols, rows, 0))
    for (i, j, k), value in np.ndenumerate(cells):
        # An edge runs at a right angle to the gradient.
        angle = np.deg2rad(k * 20 + 10 + 90)
        dx, dy = 0.45 * np.cos(angle), 0.45 * np.sin(angle)
        ax.plot(
            [j + 0.5 - dx, j + 0.5 + dx],
            [i + 0.5 - dy, i + 0.5 + dy],
            color="white",
            alpha=float(value),
            linewidth=2,
        )
    ax.axis("off")
    save_chart(fig, "feat_4_hog.svg")

    features = lab.box_features(img, box[None], size)[0]
    hog_len = (rows - 1) * (cols - 1) * 36
    # The 12x2x2 histogram follows HOG. It is summed over S and V.
    hue = features[hog_len : hog_len + 48].reshape(12, 2, 2).sum(axis=(1, 2))
    hue_colors = cv2.cvtColor(
        np.uint8([[[i * 15 + 7, 220, 220] for i in range(12)]]), cv2.COLOR_HSV2RGB
    )[0]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(np.arange(12) * 15 + 7.5, hue, width=13, color=hue_colors / 255)
    ax.set_xticks(range(0, 181, 30))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, 0))
    ax.set_xlabel("odcień H (0–180)", fontsize=14)
    ax.set_ylabel("udział pikseli", fontsize=14)
    ax.tick_params(labelsize=13)
    save_chart(fig, "feat_5_hist.svg")


def gradient_figures(gray, cell):
    """Pictures of the HOG steps: gray patch, gradients, cells and one histogram.

    Args:
        gray: Grayscale patch (H, W).
        cell: Side of a HOG cell in pixels.
    """
    zoom_by = 16
    big = (gray.shape[1] * zoom_by, gray.shape[0] * zoom_by)
    save_image("c_hog_gray.png", cv2.resize(gray, big, interpolation=cv2.INTER_NEAREST))

    # Central differences, as in hog() of the notebook.
    p = gray.astype(np.float32)
    gx, gy = np.zeros_like(p), np.zeros_like(p)
    gx[:, 1:-1] = p[:, 2:] - p[:, :-2]
    gy[1:-1] = p[2:] - p[:-2]
    magnitude = np.hypot(gx, gy)
    shown = (magnitude / magnitude.max() * 255).astype(np.uint8)
    save_image(
        "c_hog_grad.png", cv2.resize(shown, big, interpolation=cv2.INTER_NEAREST)
    )

    bins = (np.arctan2(gy, gx) % np.pi / np.pi * 9).astype(int) % 9
    rows, cols = gray.shape[0] // cell, gray.shape[1] // cell
    histograms = np.array(
        [
            [
                np.bincount(
                    bins[i * cell : (i + 1) * cell, j * cell : (j + 1) * cell].ravel(),
                    magnitude[
                        i * cell : (i + 1) * cell, j * cell : (j + 1) * cell
                    ].ravel(),
                    9,
                )
                for j in range(cols)
            ]
            for i in range(rows)
        ]
    )
    # The cell with the strongest edges is shown as the example.
    i, j = np.unravel_index(histograms.sum(axis=2).argmax(), (rows, cols))
    grid = cv2.cvtColor(
        cv2.resize(gray, big, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB
    )
    step = cell * zoom_by
    for x in range(0, big[0] + 1, step):
        cv2.line(grid, (x, 0), (x, big[1]), (150, 150, 150), 1)
    for y in range(0, big[1] + 1, step):
        cv2.line(grid, (0, y), (big[0], y), (150, 150, 150), 1)
    top, left = min(i, rows - 2), min(j, cols - 2)
    block = [left * step, top * step, (left + 2) * step, (top + 2) * step]
    chosen = [j * step, i * step, (j + 1) * step, (i + 1) * step]
    # Frames on the border of the patch are moved inside, so no side is cut off.
    for box, color in [(block, PROPOSAL), (chosen, CANDIDATE)]:
        inside = np.clip(box, 3, [big[0] - 4, big[1] - 4] * 2)
        grid = draw_boxes(grid, [inside], color, 5)
    save_image("c_hog_cells.png", grid)

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.bar(range(9), histograms[i, j] / histograms[i, j].sum(), color="#d100d1")
    ax.set_xticks(range(0, 9, 2), [f"{k * 20}°" for k in range(0, 9, 2)])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, 0))
    ax.set_xlabel("kierunek gradientu", fontsize=14)
    ax.set_ylabel("udział siły gradientu", fontsize=13)
    ax.tick_params(labelsize=12)
    save_chart(fig, "c_hog_bins.svg")


# ---------------------------------------------------------------- results


def example_frames(test):
    """The two result frames, taken from the examples shown in model.ipynb.

    Args:
        test: Test samples.

    Returns:
        A dict {"night": sample, "day": sample}.
    """
    # The same call as in the notebook: images with at least 3 signs and 3 lights.
    chosen = pick_samples(test, n=4, seed=0, where=is_busy)
    return {"night": chosen[0], "day": chosen[3]}


def draw_matches(sample, pred, path):
    """Save a frame with true positives, false positives and false negatives.

    Args:
        sample: A single sample dict.
        pred: Predictions of this image.
        path: File name inside the output directory.
    """
    img = load_image(sample)
    counts = {"fn": 0, "fp": 0, "tp": 0}
    for match in match_image(sample, pred):
        for key, boxes, color in [
            ("fn", sample["boxes"], FN),
            ("fp", pred["boxes"], FP),
            ("tp", pred["boxes"], TP),
        ]:
            counts[key] += len(match[key])
            img = draw_boxes(img, boxes[match[key]], color, 4)
    # The dashboard strip is not searched, so it is left out of the picture.
    save_image(path, img[: lab.DASHBOARD_ROW], 960)
    print(f"{path} {sample['path'].name}: {counts}")


def result_photos(test):
    """The two result frames with the predictions of lab 2A.

    Args:
        test: Test samples.
    """
    preds = load_predictions(
        PROJECT_DIR / "predictions" / "lab2a_test_predictions.json"
    )
    for tag, sample in example_frames(test).items():
        draw_matches(sample, preds[sample["path"].name], f"result_{tag}.jpg")


def main():
    """Make every picture of the presentation."""
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev, test = load_splits()
    dataset_figures(train, dev)
    # The anchors are fitted on the train images, as in the notebook.
    lab.LIGHT_ANCHORS = lab.fit_anchors(train)
    anchor_chart()
    sign_stage(dev)
    light_stage(dev)
    result_photos(test)
    print(f"saved {len(list(OUT.iterdir()))} files to {OUT}")


if __name__ == "__main__":
    main()

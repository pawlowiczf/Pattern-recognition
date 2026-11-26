"""Fine-tuning a small YOLO on the five BDD100K classes.

Used by finetune.ipynb. It can also run on its own, for example on a machine
with a faster GPU and without Jupyter:

    python finetune.py --batch 16 --epochs 60

The trained model ends up in models/yolo26n_bdd5/ (weights, configuration
and validation results). Copy that folder back to run finetune.ipynb.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bdd_data import (
    CLASSES,
    DATA_DIR,
    IMG_H,
    IMG_W,
    N_TRAIN,
    SEED,
    link_or_copy,
    load_splits,
    prepare_data,
)
from evaluation import DET_CLASSES, DET_OF_CLASS, evaluate
from yolo_tools import nms

HERE = Path(__file__).resolve().parent
# Pretrained on COCO. The detection head is replaced, because the class count changes.
BASE_WEIGHTS = HERE / "yolo26n.pt"
# Images (hard links) and YOLO label files of every split.
YOLO_DATA_DIR = DATA_DIR / "yolo_bdd5"
DATA_YAML = YOLO_DATA_DIR / "bdd5.yaml"
# Ultralytics writes its training run here.
RUNS_DIR = HERE / "runs" / "finetune"
RUN_NAME = "yolo26n_bdd5"
# Everything needed after training: weights, configuration, validation results.
OUTPUT_DIR = HERE / "models" / RUN_NAME
WEIGHTS = OUTPUT_DIR / "best.pt"

# Smaller boxes (width or height in pixels) are annotation errors and are skipped.
MIN_BOX_SIZE = 2

# Training settings. Everything not listed keeps the Ultralytics default.
TRAIN_ARGS = {
    "epochs": 60,
    # Stop when the dev mAP50-95 has not improved for this many epochs.
    "patience": 15,
    # Half of the boxes are under 20 px high, so the full resolution is kept.
    "imgsz": 1280,
    # Lower it when the GPU runs out of memory, or use -1 to let Ultralytics choose.
    "batch": 16,
    # Weight of a class ~ (1 / count) ** cls_pw. Yellow lights are rare.
    "cls_pw": 0.5,
    # The hue is the label of a light, so it must not be shifted.
    "hsv_h": 0.0,
    # Default 0.5. Strong zoom-out would shrink small lights to a few pixels.
    "scale": 0.3,
    # A vertical flip would swap the red and green lamp positions.
    "flipud": 0.0,
    "fliplr": 0.5,
    # Mosaic is switched off for the last epochs, so they see whole images.
    "close_mosaic": 10,
    "seed": SEED,
    "deterministic": True,
    "workers": 8,
    "plots": True,
}


def yolo_label_lines(sample):
    """Convert the boxes of one sample to YOLO label lines.

    Args:
        sample: A single sample dict.

    Returns:
        A list of lines "class cx cy w h" with coordinates relative to the image size.
    """
    lines = []
    for (x1, y1, x2, y2), label in zip(sample["boxes"], sample["labels"]):
        x1, x2 = np.clip([x1, x2], 0, IMG_W)
        y1, y2 = np.clip([y1, y2], 0, IMG_H)
        w, h = x2 - x1, y2 - y1
        if min(w, h) < MIN_BOX_SIZE:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        lines.append(
            f"{label} {cx / IMG_W:.6f} {cy / IMG_H:.6f} {w / IMG_W:.6f} {h / IMG_H:.6f}"
        )
    return lines


def read_yolo_labels(path):
    """Read a YOLO label file back into pixel boxes.

    Args:
        path: Path to the label file.

    Returns:
        A tuple (boxes, labels): boxes (N, 4) in xyxy pixels, labels (N,) class ids.
    """
    lines = Path(path).read_text().split("\n")
    rows = np.array([line.split() for line in lines if line], float).reshape(-1, 5)
    centre = rows[:, 1:3] * (IMG_W, IMG_H)
    half = rows[:, 3:5] * (IMG_W, IMG_H) / 2
    return np.hstack([centre - half, centre + half]), rows[:, 0].astype(int)


def export_split(samples, split):
    """Write one split in the Ultralytics layout: split/images and split/labels.

    The folder is rebuilt from scratch, so images of an older export do not stay
    in it. Images are hard links, so no extra disk space is used.

    Args:
        samples: Dict of samples.
        split: Folder name, for example "train".

    Returns:
        A Counter of box counts per class name.
    """
    split_dir = YOLO_DATA_DIR / split
    shutil.rmtree(split_dir, ignore_errors=True)
    (split_dir / "images").mkdir(parents=True)
    (split_dir / "labels").mkdir()
    counts = Counter()
    for name, s in samples.items():
        link_or_copy(s["path"], split_dir / "images" / name)
        lines = yolo_label_lines(s)
        # An image without objects gets an empty file, so it is used as a background.
        (split_dir / "labels" / name).with_suffix(".txt").write_text(
            "\n".join(lines) + "\n" if lines else ""
        )
        counts.update(CLASSES[int(line.split()[0])] for line in lines)
    return counts


def export_dataset(splits):
    """Write all splits and the dataset YAML used by Ultralytics.

    Args:
        splits: Dict mapping "train", "dev" and "test" to sample dicts.

    Returns:
        A DataFrame with the number of images and of boxes per class (rows),
        one column per split.
    """
    counts = {
        split: {"images": len(samples), **export_split(samples, split)}
        for split, samples in splits.items()
    }
    config = {
        "path": str(YOLO_DATA_DIR),
        "train": "train/images",
        # Ultralytics calls the split used during training "val". It is our dev.
        "val": "dev/images",
        "test": "test/images",
        "names": dict(enumerate(CLASSES)),
    }
    DATA_YAML.write_text(yaml.safe_dump(config, sort_keys=False))
    return pd.DataFrame(counts, index=["images", *CLASSES]).fillna(0).astype(int)


def train(counts, train_args=TRAIN_ARGS, base_weights=BASE_WEIGHTS, **overrides):
    """Fine-tune the base model and copy the results to OUTPUT_DIR.

    OUTPUT_DIR gets best.pt, the full Ultralytics configuration (args.yaml),
    the per-epoch losses and dev metrics (results.csv) and train_info.json
    with the data that was used.

    Args:
        counts: DataFrame returned by export_dataset().
        train_args: Training settings passed to Ultralytics.
        base_weights: Pretrained weights to start from.
        **overrides: Settings that replace entries of train_args, for example
            batch=8 or device=0.

    Returns:
        The path to the best weights.
    """
    from ultralytics import YOLO

    args = {**train_args, **overrides}
    model = YOLO(base_weights)
    model.train(
        data=str(DATA_YAML),
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
        **args,
    )
    run_dir = Path(model.trainer.save_dir)

    # The run folder holds many plots, only the files below are needed later.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", WEIGHTS)
    for name in ("args.yaml", "results.csv"):
        shutil.copy2(run_dir / name, OUTPUT_DIR / name)
    info = {
        "base_weights": Path(base_weights).name,
        "train_args": args,
        "data": counts.to_dict(),
    }
    (OUTPUT_DIR / "train_info.json").write_text(json.dumps(info, indent=1))
    return WEIGHTS


def validate(weights=WEIGHTS, split="val", imgsz=TRAIN_ARGS["imgsz"]):
    """Run the Ultralytics validation and save the per-class results.

    Args:
        weights: Path to the trained weights.
        split: "val" (our dev) or "test".
        imgsz: Input image size.

    Returns:
        A DataFrame with precision, recall, mAP50 and mAP50-95 per class.
    """
    from ultralytics import YOLO

    metrics = YOLO(weights).val(
        data=str(DATA_YAML),
        split=split,
        imgsz=imgsz,
        batch=8,
        project=str(RUNS_DIR),
        name=f"{RUN_NAME}_{split}",
        exist_ok=True,
        verbose=False,
    )
    rows = metrics.summary()
    # Without any detection there are no rows, and so no "Class" column.
    table = pd.DataFrame(rows).set_index("Class") if rows else pd.DataFrame()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / f"ultralytics_{split}.csv")
    return table


def to_eval_format(raw, sign_thr, light_thr, light_nms_iou=0.6):
    """Turn five-class YOLO output into predictions for evaluate().

    Args:
        raw: Predictions returned by yolo_predict(), with CLASSES ids.
        sign_thr: Minimum confidence of a traffic sign.
        light_thr: Minimum confidence of a traffic light.
        light_nms_iou: Overlapping lights above this IoU are merged.

    Returns:
        A dict mapping file name to a dict with "boxes", "scores", "labels"
        (DET_CLASSES ids) and "colors" (COLOR_CLASSES ids).
    """
    preds = {}
    for name, p in raw.items():
        det = DET_OF_CLASS[p["classes"]]
        keep = p["scores"] >= np.where(det == 0, sign_thr, light_thr)
        boxes, scores, classes = p["boxes"][keep], p["scores"][keep], p["classes"][keep]

        # One light can be found twice, with two colors. The detection metric
        # merges colors, so only the most confident box of such a pair is kept.
        lights = np.flatnonzero(DET_OF_CLASS[classes] == 1)
        kept_lights = lights[nms(boxes[lights], scores[lights], light_nms_iou)]
        keep = np.sort(
            np.concatenate([np.flatnonzero(DET_OF_CLASS[classes] == 0), kept_lights])
        )
        preds[name] = {
            "boxes": boxes[keep],
            "scores": scores[keep],
            "labels": DET_OF_CLASS[classes[keep]],
            # CLASSES ids 1..4 are COLOR_CLASSES ids 0..3. Signs get 0, it is not used.
            "colors": np.maximum(classes[keep] - 1, 0),
        }
    return preds


def threshold_sweep(raw, samples, thresholds):
    """Detection metrics for a range of confidence thresholds.

    Signs and lights are matched separately, so one pass gives both curves.

    Args:
        raw: Predictions returned by yolo_predict(), with a low confidence.
        samples: Dict of samples.
        thresholds: Thresholds to test.

    Returns:
        A DataFrame with one row per (threshold, class).
    """
    rows = []
    for t in thresholds:
        results, _ = evaluate(to_eval_format(raw, t, t), samples)
        rows += [{"threshold": t, "class": c, **results[c]} for c in DET_CLASSES]
    return pd.DataFrame(rows)


def main():
    """Export the data and fine-tune from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-train", type=int, default=N_TRAIN, help="train images")
    parser.add_argument("--epochs", type=int, default=TRAIN_ARGS["epochs"])
    parser.add_argument("--batch", type=int, default=TRAIN_ARGS["batch"])
    parser.add_argument("--device", default=None, help="e.g. 0 or cpu")
    parser.add_argument("--data-src", default=None, help="local copy of BDD100K")
    args = parser.parse_args()

    prepare_data(args.data_src)
    train_samples, dev_samples, test_samples = load_splits(n_train=args.n_train)
    counts = export_dataset(
        {"train": train_samples, "dev": dev_samples, "test": test_samples}
    )
    print(counts)

    overrides = {"epochs": args.epochs, "batch": args.batch}
    if args.device is not None:
        overrides["device"] = args.device
    weights = train(counts, **overrides)
    print(validate(weights, "val"))
    print(f"done, copy {OUTPUT_DIR} back to run finetune.ipynb")


if __name__ == "__main__":
    main()

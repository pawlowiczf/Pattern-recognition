"""BDD100K data loading shared by model.ipynb and yolo.ipynb."""

import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

KAGGLE_DATASET = "marquis03/bdd100k"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "cache"
TRAIN_IMAGES = DATA_DIR / "train" / "images"
TRAIN_ANNOTATIONS = (
    DATA_DIR / "train" / "annotations" / "bdd100k_labels_images_train.json"
)
VAL_IMAGES = DATA_DIR / "val" / "images"
VAL_ANNOTATIONS = DATA_DIR / "val" / "annotations" / "bdd100k_labels_images_val.json"

# None means all images.
N_TRAIN, N_DEV, N_TEST = 1000, 500, 1000
DEV_FRAC = 0.1
SEED = 0
IMG_W, IMG_H = 1280, 720

# "unknown" is a light with no color in the annotation.
CLASSES = [
    "traffic_sign",
    "traffic_light_red",
    "traffic_light_yellow",
    "traffic_light_green",
    "traffic_light_unknown",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def link_or_copy(src, dst):
    """Hard link a file, or copy it if linking fails.

    Args:
        src: Source file path.
        dst: Destination file path. An existing file is not overwritten.

    Returns:
        The destination path.
    """
    if not os.path.exists(dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return dst


def prepare_data(src=None):
    """Prepare the BDD100K dataset in DATA_DIR.

    Args:
        src: Path to an unpacked copy of the dataset. If None, it is downloaded
            from Kaggle.

    Returns:
        The path to the data directory.

    Raises:
        FileNotFoundError: If the source does not have the expected layout.
    """
    needed = [TRAIN_IMAGES, TRAIN_ANNOTATIONS, VAL_IMAGES, VAL_ANNOTATIONS]
    if all(p.exists() for p in needed):
        return DATA_DIR
    if src is None:
        import kagglehub

        src = kagglehub.dataset_download(KAGGLE_DATASET)
    src = Path(src)
    # Check the layout before copying anything.
    missing = [p for p in needed if not (src / p.relative_to(DATA_DIR)).exists()]
    if missing:
        raise FileNotFoundError(
            f"{src} does not have the expected layout, missing: {missing}"
        )
    for part in ("train", "val", "test"):
        if (src / part).exists():
            shutil.copytree(
                src / part,
                DATA_DIR / part,
                copy_function=link_or_copy,
                dirs_exist_ok=True,
            )
    return DATA_DIR


def to_class(category, color):
    """Map a BDD100K label to a class name.

    Args:
        category: Object category, "traffic sign" or "traffic light".
        color: Traffic light color from the annotation.

    Returns:
        One of the names in CLASSES.
    """
    if category == "traffic sign":
        return "traffic_sign"
    return (
        f"traffic_light_{color}"
        if color in ("red", "yellow", "green")
        else "traffic_light_unknown"
    )


def iter_json_array(path, chunk_size=1 << 24):
    """Read a large JSON array one element at a time.

    Args:
        path: Path to the JSON file.
        chunk_size: Number of characters read at once.

    Yields:
        The next element of the array.
    """
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf = f.read(chunk_size)
        i = buf.index("[") + 1
        while True:
            while True:
                while i < len(buf) and buf[i] in " \t\r\n,":
                    i += 1
                if i < len(buf):
                    break
                buf, i = f.read(chunk_size), 0
                if not buf:
                    return
            if buf[i] == "]":
                return
            try:
                obj, i = decoder.raw_decode(buf, i)
            except json.JSONDecodeError:
                more = f.read(chunk_size)
                if not more:
                    raise
                buf, i = buf[i:] + more, 0
                continue
            yield obj


def load_targets(json_path, cache_dir=CACHE_DIR):
    """Load traffic sign and traffic light annotations.

    Args:
        json_path: Path to the BDD100K annotation file.
        cache_dir: Directory for the cached result.

    Returns:
        A list with one dict per image, with keys "name", "attributes" and
        "objects" (each object is [x1, y1, x2, y2, category, color]).
    """
    cache_path = Path(cache_dir) / f"{Path(json_path).stem}_targets.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    # Parse the large file once and keep only signs and lights.
    targets = []
    for entry in iter_json_array(json_path):
        objects = [
            [
                *(round(l["box2d"][k], 1) for k in ("x1", "y1", "x2", "y2")),
                l["category"],
                l.get("attributes", {}).get("trafficLightColor", "none"),
            ]
            for l in entry.get("labels", [])
            if "box2d" in l and l["category"] in ("traffic sign", "traffic light")
        ]
        targets.append(
            {
                "name": entry["name"],
                "attributes": entry.get("attributes", {}),
                "objects": objects,
            }
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(targets))
    tmp_path.replace(cache_path)
    return targets


def split_train_dev(targets, dev_frac=DEV_FRAC, seed=SEED):
    """Split targets into train and dev parts.

    Args:
        targets: Records returned by load_targets().
        dev_frac: Fraction of recording sessions used for dev.
        seed: Random seed.

    Returns:
        A tuple (train, dev).
    """
    # Split by name prefix so similar scenes do not land in both parts.
    groups = sorted({t["name"].split("-")[0] for t in targets})
    random.Random(seed).shuffle(groups)
    dev_groups = set(groups[: round(len(groups) * dev_frac)])
    train = [t for t in targets if t["name"].split("-")[0] not in dev_groups]
    dev = [t for t in targets if t["name"].split("-")[0] in dev_groups]
    return train, dev


def to_samples(targets, images_dir, n=None, seed=SEED):
    """Convert targets to samples.

    Args:
        targets: Records returned by load_targets().
        images_dir: Directory with the images.
        n: Number of random images to take. If None, all are used.
        seed: Random seed.

    Returns:
        A dict mapping file name to a dict with "path", "boxes" (N, 4) in xyxy
        format, "labels" (N,) class ids and "attributes".
    """
    if n is not None:
        targets = random.Random(seed).sample(targets, min(n, len(targets)))
    samples = {}
    for t in targets:
        labels = [CLASS_TO_ID[to_class(cat, color)] for *_, cat, color in t["objects"]]
        samples[t["name"]] = {
            "path": Path(images_dir) / t["name"],
            "boxes": np.array([o[:4] for o in t["objects"]], np.float32).reshape(-1, 4),
            "labels": np.array(labels, np.int64),
            "attributes": t["attributes"],
        }
    return samples


def load_splits(n_train=N_TRAIN, n_dev=N_DEV, n_test=N_TEST, seed=SEED):
    """Load the train, dev and test samples.

    Args:
        n_train: Number of train images.
        n_dev: Number of dev images.
        n_test: Number of test images.
        seed: Random seed.

    Returns:
        A tuple (train, dev, test) of sample dicts.
    """
    # The official test split has no labels, so val is used as test.
    train_part, dev_part = split_train_dev(load_targets(TRAIN_ANNOTATIONS), seed=seed)
    test_part = load_targets(VAL_ANNOTATIONS)
    return (
        to_samples(train_part, TRAIN_IMAGES, n_train, seed),
        to_samples(dev_part, TRAIN_IMAGES, n_dev, seed),
        to_samples(test_part, VAL_IMAGES, n_test, seed),
    )


def print_summary(name, samples):
    """Print the number of images and boxes per class.

    Args:
        name: Label shown at the start of the line.
        samples: Samples returned by to_samples().
    """
    counts = Counter(CLASSES[c] for s in samples.values() for c in s["labels"])
    print(
        f"{name}: {len(samples)} images, {sum(counts.values())} boxes | "
        + ", ".join(f"{c.replace('traffic_', '')} {counts[c]}" for c in CLASSES)
    )


def load_image(sample):
    """Load the image of a sample.

    Args:
        sample: A single sample dict.

    Returns:
        An RGB array of shape (H, W, 3).

    Raises:
        FileNotFoundError: If the image cannot be read.
    """
    img = cv2.imread(str(sample["path"]))
    if img is None:
        raise FileNotFoundError(sample["path"])
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

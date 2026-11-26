"""YOLO inference helpers shared by yolo.ipynb and finetune.ipynb."""

import time

import numpy as np

from bdd_data import load_image
from evaluation import iou_matrix


def yolo_predict(model, samples, conf, imgsz, classes=None):
    """Run YOLO on every image and measure the inference speed.

    Args:
        model: Loaded Ultralytics YOLO model.
        samples: Dict of samples.
        conf: Minimum confidence of a detection.
        imgsz: Input image size of the model.
        classes: Optional list of model class ids to keep. None keeps all.

    Returns:
        A tuple (preds, fps). preds maps a file name to a dict with "boxes"
        (N, 4) in xyxy format, "scores" (N,) and "classes" (N,) model class
        ids. fps counts only the model call, not image loading.
    """
    preds, elapsed = {}, 0.0
    # Warm-up, so the first slow call is not timed.
    model.predict(load_image(next(iter(samples.values()))), imgsz=imgsz, verbose=False)

    for name, s in samples.items():
        img = load_image(s)
        t0 = time.perf_counter()
        r = model.predict(
            # Ultralytics expects BGR arrays.
            img[..., ::-1],
            classes=classes,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )[0]
        elapsed += time.perf_counter() - t0
        preds[name] = {
            "boxes": r.boxes.xyxy.cpu().numpy(),
            "scores": r.boxes.conf.cpu().numpy(),
            "classes": r.boxes.cls.cpu().numpy().astype(int),
        }
    return preds, len(samples) / elapsed


def end_to_end_ms(model, samples, conf, imgsz, classes=None, device=None):
    """Measure reading an image and running YOLO on it, per image.

    Args:
        model: Loaded Ultralytics YOLO model.
        samples: Dict of samples. 100 images are enough.
        conf: Minimum confidence of a detection.
        imgsz: Input image size of the model.
        classes: Optional list of model class ids to keep. None keeps all.
        device: Optional device, for example "cpu". None uses the GPU if
            there is one.

    Returns:
        A tuple (read_ms, yolo_ms) of mean times per image.
    """
    timed = list(samples.values())
    # Read the files once, so the disk cache does not affect the result.
    for s in timed:
        load_image(s)
    t0 = time.perf_counter()
    images = [load_image(s) for s in timed]
    read_ms = (time.perf_counter() - t0) / len(timed) * 1000

    options = {"classes": classes, "conf": conf, "imgsz": imgsz, "verbose": False}
    if device is not None:
        options["device"] = device
    # Warm-up, so the first slow call is not timed.
    model.predict(images[0][..., ::-1], **options)
    t0 = time.perf_counter()
    for img in images:
        model.predict(img[..., ::-1], **options)
    yolo_ms = (time.perf_counter() - t0) / len(timed) * 1000
    return read_ms, yolo_ms


def nms(boxes, scores, iou_thr):
    """Greedy non-maximum suppression.

    Args:
        boxes: Boxes (N, 4) in xyxy format.
        scores: Scores (N,).
        iou_thr: Boxes that overlap a kept box more than this are removed.

    Returns:
        Indices of the kept boxes, by descending score.
    """
    ious = iou_matrix(boxes, boxes)
    removed = np.zeros(len(boxes), bool)
    keep = []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if not removed[i]:
            keep.append(i)
            removed |= ious[i] > iou_thr
    return np.array(keep, int)

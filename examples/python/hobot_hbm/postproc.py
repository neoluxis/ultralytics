"""NumPy-only decoding and coordinate restoration for raw Hobot detection heads."""

from __future__ import annotations

import math

import numpy as np


def _chw(tensor, layout):
    """View a single dequantized feature map as CHW without copying its data."""
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 3 or tensor.dtype.kind != "f" or not tensor.size:
        raise ValueError("Expected a nonempty floating-point feature map for one image. Dequantize integers first.")
    return tensor if layout == "NCHW" else tensor.transpose(2, 0, 1)


def _distances(raw):
    """Decode only the gathered LTRB rows, using a stable softmax for distributional regression."""
    if raw.shape[1] == 4:
        return raw
    bins = raw.shape[1] // 4
    logits = raw.reshape(-1, 4, bins)
    weights = np.exp(logits - logits.max(axis=2, keepdims=True))
    return np.einsum("ijk,k->ij", weights, np.arange(bins, dtype=np.float32)) / weights.sum(axis=2)


def _nms(dets, iou, limit):
    """Greedily suppress overlapping boxes of the same class, highest confidence first."""
    x1, y1, x2, y2, scores, labels = dets.T
    area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if len(keep) == limit or order.size == 1:
            break
        rest = order[1:]
        w = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        h = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        intersection = np.maximum(w, 0) * np.maximum(h, 0)
        suppress = (labels[rest] == labels[i]) & (intersection > iou * (area[i] + area[rest] - intersection))
        order = rest[~suppress]
    return dets[keep]


def postprocess(outputs, input_shape, conf_thres=0.25, iou_thres=0.45, layout="NCHW", max_det=300):
    """Return float32 rows [x1, y1, x2, y2, score, class_id] in model pixels for one image.

    Args:
        outputs (list[np.ndarray]): Alternating raw class and box maps per level, dequantized, optionally batched.
        input_shape (tuple[int, int]): Model input height and width.
        conf_thres (float): Minimum confidence, exclusive.
        iou_thres (float): Suppress same-class boxes above this IoU.
        layout (str): NCHW or NHWC, also used for arrays without a batch axis.
        max_det (int): Maximum number of detections after suppression.
    """
    if not len(outputs) or len(outputs) % 2 or layout not in ("NCHW", "NHWC"):
        raise ValueError("Supply alternating cls/bbox pairs in NCHW or NHWC layout.")
    if not 0 < conf_thres < 1 or not 0 <= iou_thres <= 1 or max_det < 1:
        raise ValueError("Require 0 < conf_thres < 1, 0 <= iou_thres <= 1 and max_det >= 1.")
    ih, iw = input_shape
    threshold = math.log(conf_thres / (1 - conf_thres))
    levels = []
    for c, b in zip(outputs[::2], outputs[1::2]):
        cls, box = _chw(c, layout), _chw(b, layout)
        _, h, w = cls.shape
        stride = ih // h
        if box.shape[1:] != (h, w) or box.shape[0] % 4 or stride <= 0 or (stride * h, stride * w) != (ih, iw):
            raise ValueError(
                f"Incompatible cls {cls.shape}, bbox {box.shape} or input {input_shape} after CHW conversion."
            )

        # The maximum raw logit is sufficient for screening. Gather before argmax, sigmoid and DFL.
        peak = cls.max(axis=0)
        ys, xs = np.nonzero(peak > threshold)
        if not ys.size:
            continue
        rows = np.empty((ys.size, 6), dtype=np.float32)
        rows[:, 5] = cls[:, ys, xs].argmax(axis=0)
        logits = peak[ys, xs].astype(np.float32, copy=False)
        rows[:, 4] = 1 / (1 + np.exp(-logits))
        distances = _distances(box[:, ys, xs].T.astype(np.float32, copy=False))
        centers = np.column_stack((xs, ys)).astype(np.float32) + 0.5
        rows[:, :2] = (centers - distances[:, :2]) * stride
        rows[:, 2:4] = (centers + distances[:, 2:]) * stride
        levels.append(rows)
    if not levels:
        return np.empty((0, 6), dtype=np.float32)
    return _nms(np.concatenate(levels), iou_thres, max_det)


def restore_boxes(detections, original_shape, pad):
    """Undo letterboxing using (original height, width) and (gain, left, top), preserving the input."""
    gain, left, top = pad
    height, width = original_shape
    result = detections.copy()
    xy = result[:, :4]
    xy -= (left, top, left, top)
    xy /= gain
    np.clip(xy, 0, (width, height, width, height), out=xy)
    return result

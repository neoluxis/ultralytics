"""NumPy detection decoding with an optional ONNX Runtime adapter."""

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


def postprocess(outputs, input_shape, conf_thres=0.25, iou_thres=0.45, layout="NCHW", max_det=300, *, nms=True):
    """Return float32 rows [x1, y1, x2, y2, score, class_id] in model pixels for one image.

    Args:
        outputs (list[np.ndarray]): Alternating raw class and box maps per level, dequantized, optionally batched.
        input_shape (tuple[int, int]): Model input height and width.
        conf_thres (float): Minimum confidence, exclusive.
        iou_thres (float): Suppress same-class boxes above this IoU.
        layout (str): NCHW or NHWC, also used for arrays without a batch axis.
        max_det (int): Maximum final detections. External NMS receives all candidates.
        nms (bool | None): True for class-aware suppression, None for unsuppressed candidates, False for E2E.
    """
    if not len(outputs) or len(outputs) % 2 or layout not in ("NCHW", "NHWC"):
        raise ValueError("Supply alternating cls/bbox pairs in NCHW or NHWC layout.")
    if not 0 < conf_thres < 1 or not 0 <= iou_thres <= 1 or max_det < 1:
        raise ValueError("Require 0 < conf_thres < 1, 0 <= iou_thres <= 1 and max_det >= 1.")
    ih, iw = input_shape
    threshold = math.log(conf_thres / (1 - conf_thres))
    levels = []
    anchors = 0
    for c, b in zip(outputs[::2], outputs[1::2]):
        cls, box = _chw(c, layout), _chw(b, layout)
        _, h, w = cls.shape
        stride = ih // h
        if box.shape[1:] != (h, w) or box.shape[0] % 4 or stride <= 0 or (stride * h, stride * w) != (ih, iw):
            raise ValueError(
                f"Incompatible cls {cls.shape}, bbox {box.shape} or input {input_shape} after CHW conversion."
            )

        # The maximum raw logit is sufficient for screening. Gather before argmax, sigmoid and DFL.
        anchors += h * w
        peak = cls.max(axis=0)
        ys, xs = np.nonzero(peak > threshold)
        if not ys.size:
            continue
        if nms is False:
            selected = cls[:, ys, xs].T
            indices, labels = np.nonzero(selected > threshold)
            levels.append((box, stride, ys[indices], xs[indices], labels, selected[indices, labels]))
        else:
            labels = cls[:, ys, xs].argmax(axis=0)
            levels.append((box, stride, ys, xs, labels, peak[ys, xs]))
    if not levels:
        return np.empty((0, 6), dtype=np.float32)

    # Rank class-position pairs before gathering regressions. A position can appear more than once.
    logits = np.concatenate([level[-1] for level in levels]).astype(np.float32, copy=False)
    if nms is False:
        k = min(max_det, anchors, logits.size)
        order = np.argsort(-logits, kind="stable")[:k]
        logits = logits[order]
    rows = np.empty((len(logits), 6), dtype=np.float32)
    rows[:, 4] = 1 / (1 + np.exp(-logits))
    start = 0
    for box, stride, ys, xs, labels, values in levels:
        stop = start + len(values)
        dest = slice(start, stop)
        if nms is False:
            dest = np.flatnonzero((order >= start) & (order < stop))
            src = order[dest] - start
            ys, xs, labels = ys[src], xs[src], labels[src]
        start = stop
        if not ys.size:
            continue
        distances = _distances(box[:, ys, xs].T.astype(np.float32, copy=False))
        centers = np.column_stack((xs, ys)).astype(np.float32) + 0.5
        rows[dest, :2] = (centers - distances[:, :2]) * stride
        rows[dest, 2:4] = (centers + distances[:, 2:]) * stride
        rows[dest, 5] = labels
    return _nms(rows, iou_thres, max_det) if nms is True else rows


def restore_boxes(detections, original_shape, pad, *, clip=True):
    """Undo letterboxing using (original height, width) and (gain, left, top), preserving the input."""
    gain, left, top = pad
    height, width = original_shape
    result = detections.copy()
    xy = result[:, :4]
    xy -= (left, top, left, top)
    xy /= gain
    if clip:
        np.clip(xy, 0, (width, height, width, height), out=xy)
    return result


class Decoder:
    """Return final detections with NumPy or a reusable CPU ONNX session."""

    def __init__(self, path=None, *, metadata=None, end2end=False, conf=None, iou=None, max_det=None):
        """Use metadata from the paired graphs when available, falling back to legacy NumPy defaults."""
        metadata = metadata or {}
        self.session = None
        if path:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            props = self.session.get_modelmeta().custom_metadata_map
            for key in ("nms_mode", "strides", "reg_max", "names", "imgsz"):
                if key in metadata and metadata[key] != props.get(key):
                    raise ValueError(f"Model and postprocessor disagree on {key}.")
            metadata = props
            self.input_names = [v.name for v in self.session.get_inputs() if v.name.startswith(("cls_", "bbox_"))]
        self.mode = metadata.get("nms_mode", "e2e" if end2end else "embedded")
        if end2end and self.mode != "e2e":
            raise ValueError("--end2end requires an E2E postprocessor.")
        self.conf = float(metadata.get("conf", 0.25)) if conf is None else conf
        self.iou = float(metadata.get("iou", 0.45)) if iou is None else iou
        self.max_det = int(metadata.get("max_det", 300)) if max_det is None else max_det
        if not 0 < self.conf < 1 or not 0 <= self.iou <= 1 or self.max_det < 1:
            raise ValueError("Require 0 < conf < 1, 0 <= iou <= 1 and max_det >= 1.")
        if self.session and self.mode != "external" and self.max_det != int(metadata["max_det"]):
            raise ValueError("Embedded max_det is fixed at export time.")

    def __call__(self, outputs, input_shape, original_shape, pad, layout="NCHW"):
        """Decode one image, applying external NMS and clipping only when required."""
        if self.session is None:
            mode = {"embedded": True, "external": None, "e2e": False}[self.mode]
            rows = postprocess(outputs, input_shape, self.conf, self.iou, layout, self.max_det, nms=mode)
            rows = restore_boxes(rows, original_shape, pad, clip=self.mode != "external")
        else:
            rows = self._run_onnx(outputs, original_shape, pad, layout)
        if self.mode == "external" and len(rows):
            rows = _nms(rows, self.iou, self.max_det)
            h, w = original_shape
            np.clip(rows[:, :4], 0, (w, h, w, h), out=rows[:, :4])
        return rows

    def _run_onnx(self, outputs, original_shape, pad, layout):
        """Feed one frame to the paired ONNX graph."""
        if len(outputs) != len(self.input_names):
            raise ValueError("Unexpected number of head tensors.")
        feed = {
            name: np.asarray(_chw(value, layout)[None], dtype=np.float32)
            for name, value in zip(self.input_names, outputs)
        }
        feed["image_info"] = np.asarray([*original_shape, *pad], dtype=np.float32)
        feed["conf_thres"] = np.asarray([self.conf], dtype=np.float32)
        if self.mode == "embedded":
            feed["iou_thres"] = np.asarray([self.iou], dtype=np.float32)
        return self.session.run(["detections"], feed)[0]

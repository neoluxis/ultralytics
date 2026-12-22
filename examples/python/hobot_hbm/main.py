"""Run a Hobot ONNX export on CPU with the shared NumPy decoder."""

from __future__ import annotations

import argparse
import ast
import math
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

if __package__:
    from .postproc import postprocess, restore_boxes
else:
    from postproc import postprocess, restore_boxes


def _common():
    """Load OpenCV-based image helpers only for the ONNX example."""
    if __package__ and "." in __package__:
        from ..common import yolo_common
    else:
        sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
        import yolo_common
    return yolo_common


class HobotDetector:
    """Run an exported single-image Hobot ONNX model on CPU."""

    def __init__(self, model, conf_thres=0.25, iou_thres=0.45, max_det=300):
        """Load the ONNX session and its input dimensions and class names."""
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        if inp.shape[:2] != [1, 3] or not all(isinstance(n, int) for n in inp.shape[2:]):
            raise ValueError("Expected a static [1, 3, H, W] input.")
        self.input_name = inp.name
        self.input_shape = tuple(inp.shape[2:])
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map.get("names", "{}"))
        self.conf_thres, self.iou_thres, self.max_det = conf_thres, iou_thres, max_det
        self.common = _common()

    def infer(self, image):
        """Return raw outputs and letterbox parameters for a BGR image."""
        blob, pad = self.common.preprocess(image, self.input_shape, "detect")
        return self.session.run(None, {self.input_name: blob}), pad

    def decode(self, outputs):
        """Decode one frame in input coordinates, without running ONNX again."""
        return postprocess(outputs, self.input_shape, self.conf_thres, self.iou_thres, max_det=self.max_det)

    def predict(self, image):
        """Return detections in original BGR image coordinates."""
        outputs, pad = self.infer(image)
        return restore_boxes(self.decode(outputs), image.shape[:2], pad)


def _benchmark(detector, outputs):
    """Time postprocessing alone on a fixed frame after warmup."""
    threshold = math.log(detector.conf_thres / (1 - detector.conf_thres))
    candidates = sum(np.count_nonzero(c.max(axis=1) > threshold) for c in outputs[::2])
    for _ in range(30):
        detector.decode(outputs)
    times = np.empty(1000)
    for i in range(times.size):
        start = perf_counter_ns()
        detector.decode(outputs)
        times[i] = (perf_counter_ns() - start) / 1e6
    p50, p95 = np.percentile(times, [50, 95])
    print(
        f"Postprocess ({times.size} runs, {candidates} candidates): mean {times.mean():.3f} ms, "
        f"P50 {p50:.3f} ms, P95 {p95:.3f} ms"
    )


def main():
    """Run a single image, optionally benchmark decoding, and save annotated results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to *_hobot_hbm.onnx")
    parser.add_argument("--source", required=True, help="Input image")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--out", default="result.jpg")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    import cv2

    image = cv2.imread(args.source)
    if image is None:
        parser.error(f"Cannot read {args.source}")
    detector = HobotDetector(args.model, args.conf, args.iou)
    outputs, pad = detector.infer(image)
    dets = restore_boxes(detector.decode(outputs), image.shape[:2], pad)
    if args.benchmark:
        _benchmark(detector, outputs)
    result = {
        "task": "detect",
        "boxes": dets[:, :4],
        "conf": dets[:, 4],
        "cls": dets[:, 5].astype(int),
        "names": detector.names,
    }
    detector.common.finish(image, result, args)


if __name__ == "__main__":
    main()

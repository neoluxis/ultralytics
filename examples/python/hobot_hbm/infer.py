# Copyright (c) 2025 D-Robotics Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run two-plane NV12 HBM detection with NumPy or ONNX postprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

if __package__:
    from .postproc import Decoder
else:
    from postproc import Decoder


class HobotDetector:
    """Run raw detection heads on the BPU, including direct and DFL box regression."""

    def __init__(self, opt):
        """Load the board runtime and resolve detection output order."""
        import hbm_runtime

        self.model = hbm_runtime.HB_HBMRuntime(opt.model_path)
        self.model_name = self.model.model_names[0]
        self.input_names = self.model.input_names[self.model_name]
        self.input_shapes = self.model.input_shapes[self.model_name]
        self.input_names = sorted(self.input_names, key=lambda name: self.input_shapes[name][-1])
        if [self.input_shapes[name][-1] for name in self.input_names] != [1, 2]:
            raise ValueError("Expected separate Y and UV input planes.")
        self.input_H, self.input_W = self.input_shapes[self.input_names[0]][1:3]
        self.output_quants = self.model.output_quants[self.model_name]
        self.output_names = self.model.output_names[self.model_name]
        # Use stride names when preserved by the compiler, otherwise keep the runtime's paired order.
        strides = sorted(int(n[4:]) for n in self.output_names if n.startswith("cls_") and n[4:].isdigit())
        names = [f"{kind}_{stride}" for stride in strides for kind in ("cls", "bbox")]
        if set(names) == set(self.output_names):
            self.output_names = names
        self.layout = getattr(opt, "layout", None)
        if not self.layout:
            shapes = self.model.output_shapes[self.model_name]
            cls, box = (shapes[name] for name in self.output_names[:2])
            if cls[2:] == box[2:] and cls[1:3] != box[1:3]:
                self.layout = "NCHW"
            elif cls[1:3] == box[1:3] and cls[2:] != box[2:]:
                self.layout = "NHWC"
            elif strides and set(names) == set(self.output_names):
                hw = [self.input_H // strides[0], self.input_W // strides[0]]
                self.layout = "NCHW" if list(cls[2:]) == hw else "NHWC"
            else:
                raise ValueError("Ambiguous output shapes. Pass --layout NCHW or --layout NHWC.")
        self.decoder = Decoder(
            getattr(opt, "postproc", None),
            end2end=getattr(opt, "end2end", False),
            conf=opt.score_thres,
            iou=getattr(opt, "nms_thres", None),
        )

        if self.decoder.session and set(self.output_names) == set(self.decoder.input_names):
            self.output_names = self.decoder.input_names

    def set_scheduling_params(self, priority: int | None = None, bpu_cores: list | None = None) -> None:
        """Assign optional BPU priority and cores for this model."""
        kwargs = {}
        if priority is not None:
            kwargs["priority"] = {self.model_name: priority}
        if bpu_cores is not None:
            kwargs["bpu_cores"] = {self.model_name: bpu_cores}

        if kwargs:
            self.model.set_scheduling_params(**kwargs)

    def _letterbox(self, width, height):
        """Compute the same centered padding for NV12 input and coordinate restoration."""
        gain = min(self.input_W / width, self.input_H / height)
        left = (self.input_W - round(width * gain)) // 2
        top = (self.input_H - round(height * gain)) // 2
        return gain, left, top

    def pre_process(self, img):
        """Letterbox a BGR image and prepare separate NV12 planes."""
        import cv2

        h, w = img.shape[:2]
        gain, left, top = self._letterbox(w, h)
        nw, nh = round(w * gain), round(h * gain)
        resized = cv2.resize(img, (nw, nh))
        padded = cv2.copyMakeBorder(
            resized,
            top,
            self.input_H - nh - top,
            left,
            self.input_W - nw - left,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        h, w = padded.shape[:2]
        planar = cv2.cvtColor(padded, cv2.COLOR_BGR2YUV_I420).ravel()
        y = planar[: h * w].reshape(1, h, w, 1)
        uv = planar[h * w :].reshape(2, h // 2, w // 2).transpose(1, 2, 0)
        uv = np.ascontiguousarray(uv[None])
        return {self.model_name: {self.input_names[0]: y, self.input_names[1]: uv}}

    def forward(self, input_tensor):
        """Run BPU inference and return the output dictionary."""
        return self.model.run(input_tensor)[self.model_name]

    def post_process(self, outputs, img_w, img_h):
        """Return original-image boxes, class IDs and scores using the same decoder as main.py."""
        return self._decode(self._dequantize(outputs), img_w, img_h)

    def _dequantize(self, outputs):
        """Pass through floating-point maps or convert quantized SDK outputs."""
        result = {}
        for name in self.output_names:
            value = outputs[name]
            if value.dtype.kind != "f":
                quant = self.output_quants[name]
                scale = np.asarray(quant.scale, dtype=np.float32)
                zero = np.asarray(quant.zero_point, dtype=np.float32)
                if not scale.size:
                    raise ValueError(f"Missing linear quantization scale for {name}")
                shape = [1] * value.ndim
                if scale.size > 1:
                    shape[quant.axis] = scale.size
                value = value.astype(np.float32)
                if zero.size:
                    value -= zero.item() if zero.size == 1 else zero.reshape(shape)
                value *= scale.reshape(shape)
            result[name] = value
        return result

    def _decode(self, outputs, img_w, img_h):
        """Filter and decode dequantized maps and restore original coordinates."""
        dets = self.decoder(
            [outputs[name] for name in self.output_names],
            (self.input_H, self.input_W),
            (img_h, img_w),
            self._letterbox(img_w, img_h),
            self.layout,
        )
        return dets[:, :4], dets[:, 5].astype(np.int32), dets[:, 4]

    def predict(self, image):
        """Run a BGR frame and return original-image boxes, class IDs and scores."""
        outputs = self.forward(self.pre_process(image))
        return self.post_process(outputs, image.shape[1], image.shape[0])

    def benchmark(self, image, warmup=30, iterations=1000):
        """Measure serial frame latency and throughput, returning the final frame for drawing."""
        if warmup < 0 or iterations < 1:
            raise ValueError("Expected warmup >= 0 and iterations >= 1.")
        for _ in range(warmup):
            self.predict(image)

        times = np.empty((iterations, 5), dtype=np.int64)
        start = perf_counter_ns()
        for i in range(iterations):
            t0 = perf_counter_ns()
            inputs = self.pre_process(image)
            t1 = perf_counter_ns()
            raw = self.forward(inputs)
            t2 = perf_counter_ns()
            outputs = self._dequantize(raw)
            t3 = perf_counter_ns()
            result = self._decode(outputs, image.shape[1], image.shape[0])
            t4 = perf_counter_ns()
            times[i] = t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0
        elapsed = perf_counter_ns() - start

        ms = times / 1e6
        stats = np.vstack((ms.mean(axis=0), np.percentile(ms, [50, 95], axis=0))).T
        print(f"HBM benchmark: {warmup} warmup, {iterations} measured frames, {self.input_W}x{self.input_H}")
        print(f"{'Stage (ms)':<16}{'Mean':>12}{'P50':>12}{'P95':>12}")
        stages = ("Preprocess", "Inference", "Dequantize", "Postprocess", "Total")
        for stage, (mean, p50, p95) in zip(stages, stats):
            print(f"{stage:<16}{mean:12.4f}{p50:12.4f}{p95:12.4f}")
        print(f"Serial FPS: {iterations * 1e9 / elapsed:.2f}")
        return result


def main() -> None:
    """Run a single image through the HBM runtime and save the annotated result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postproc", help="Optional CPU postproc.onnx")
    parser.add_argument("--end2end", action="store_true", help="Select one-to-one decoding for an E2E HBM with NumPy")
    parser.add_argument("--layout", choices=("NHWC", "NCHW"), help="Override automatic HBM output layout detection")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to a two-plane NV12 HBM model",
    )
    parser.add_argument(
        "--priority", type=int, default=0, help="Model priority (0~255). 0 is lowest, 255 is highest. Default: 0."
    )
    parser.add_argument(
        "--bpu-cores",
        nargs="+",
        type=int,
        default=[0],
        help="List of BPU core indexes to run inference, e.g., --bpu-cores 0 1.",
    )
    parser.add_argument("--test-img", type=str, required=True, help="Path to load test image.")
    parser.add_argument("--label-file", type=Path, help="Path to load class label file.")
    parser.add_argument(
        "--img-save-path", type=str, default="result.jpg", help="Path to save output image with detection results."
    )
    parser.add_argument("--nms-thres", type=float, help="IoU threshold for NMS.")
    parser.add_argument("--score-thres", type=float, help="Confidence threshold to filter detections.")

    parser.add_argument(
        "--benchmark", "--perf", action="store_true", help="Measure serial HBM pipeline latency and FPS."
    )
    parser.add_argument("--warmup", type=int, default=30, help="Untimed frames before benchmarking (default: 30).")
    parser.add_argument("--iterations", type=int, default=1000, help="Measured benchmark frames (default: 1000).")
    opt = parser.parse_args()
    if opt.warmup < 0 or opt.iterations < 1:
        parser.error("--warmup must be nonnegative and --iterations must be positive.")

    if not Path(opt.model_path).is_file():
        parser.error(f"Model not found: {opt.model_path}")

    import cv2

    detector = HobotDetector(opt)

    detector.set_scheduling_params(priority=opt.priority, bpu_cores=opt.bpu_cores)
    print(f"{detector.model_name} | {detector.input_W}x{detector.input_H} | {detector.layout}")
    img = cv2.imread(opt.test_img)
    if img is None:
        parser.error(f"Cannot read image: {opt.test_img}")
    names = opt.label_file.read_text(encoding="utf-8-sig").splitlines() if opt.label_file else []
    if opt.benchmark:
        boxes, cls_ids, scores = detector.benchmark(img, opt.warmup, opt.iterations)
    else:
        boxes, cls_ids, scores = detector.predict(img)
    print(f"{len(boxes)} detections")
    for box, cls, score in zip(boxes, cls_ids, scores):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        label = names[cls] if cls < len(names) else str(cls)
        text = f"{label} {score:.2f}"
        print(text, [int(v) for v in (x1, y1, x2, y2)])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, text, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    if not cv2.imwrite(opt.img_save_path, img):
        raise OSError(f"Cannot save {opt.img_save_path}")
    print(f"[Saved] Result saved to: {opt.img_save_path}")


if __name__ == "__main__":
    main()

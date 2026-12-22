# Hobot HBM raw detection heads

Use `postprocess` on dequantized one-to-many detection outputs from a board, or run a
`format="hobot_hbm"` ONNX export on a CPU to check the results before deployment.

## Board integration with NumPy

Copy `postproc.py` to your application and install NumPy. Importing the module and running the decoder requires no
ONNX Runtime, OpenCV, PyTorch or vendor SDK.

```python
from postproc import postprocess, restore_boxes

# Each array comes from the board runtime after dequantization.
outputs = [cls_8, bbox_8, cls_16, bbox_16, cls_32, bbox_32]
detections = postprocess(outputs, input_shape=(960, 960), layout="NHWC", conf_thres=0.25, iou_thres=0.45)
original = restore_boxes(detections, (original_height, original_width), (gain, left, top))
```

- Provide one image at a time. Choose `NCHW` (default) or `NHWC` to match the runtime. The leading batch dimension of one is optional. Remove any hardware padding first.
- Supply raw floating-point class logits followed by box regressions for each level. Reorder the SDK outputs into these pairs if necessary. For P2–P6, include the stride 4 pair first and the stride 64 pair last.
- Pass the model input as (height, width). Both spatial dimensions must imply the same integer stride at each level.
- The result is a float32 array of shape `(N, 6)` with rows `[x1, y1, x2, y2, score, class_id]` in model pixels, highest score first. Empty images return `(0, 6)`. Use the gain and actual left/top padding from your letterbox step to map back to the original image.
- Each location contributes its highest scoring class. Same-class NMS keeps up to `max_det=300` detections by default.

## HBM image inference on the board

Copy only `infer.py` and `postproc.py` to the board. The HBM script requires `hbm_runtime`, NumPy and OpenCV.
It runs independently of the vendor demo tree, SciPy and ONNX Runtime.

```bash
python3 infer.py --model-path best.hbm --test-img image.jpg --label-file classes.names \
    --score-thres 0.25 --nms-thres 0.45 --img-save-path result.jpg
```

Use a two-plane NV12 model with centered letterboxing. Supply one class name per line or omit `--label-file`
to draw numeric IDs. The script infers the output layout. Use `--layout NCHW` or `--layout NHWC` to override it.
NumPy applies the runtime's linear scales and zero points to integer outputs. Floating-point maps pass directly to
`postprocess`. When the compiler preserves `cls_<stride>` and `bbox_<stride>` names,
the script pairs them by stride. Otherwise, the runtime must list alternating class and box maps.
The board wrapper `infer.HobotDetector` accepts the CLI options. Its `predict(image)` returns boxes, class IDs and scores.

### Benchmark the HBM pipeline

```bash
python infer.py --model-path best.hbm --test-img image.jpg --label-file classes.names \
    --benchmark --warmup 30 --iterations 1000
```

`--perf` is an alias for `--benchmark`. After warmup, the script repeats the loaded frame and reports mean,
P50 and P95 milliseconds for NV12 preprocessing, the host-side runtime call, dequantization, postprocessing
(including NMS and coordinate restoration), and total frame latency. Floating-point outputs only incur the
dtype check in the dequantization stage. Serial FPS uses elapsed wall time for the entire measured loop.
Model loading, image reading, warmup, drawing and saving are excluded. Only the last result is drawn and saved.

## ONNX image inference

Run from the repository root. The image example reuses the preprocessing and drawing helpers in
[`../common`](../common). Use a static, batch-one Hobot ONNX export.

```bash
python -m pip install -r examples/python/hobot_hbm/requirements.txt
python examples/python/hobot_hbm/main.py --model best_hobot_hbm.onnx \
    --source ultralytics/assets/bus.jpg --conf 0.25 --iou 0.45 --out result.jpg --benchmark
```

Add `--show` to open the annotated image. To reuse the session across frames in Python:

```python
import cv2

from examples.python.hobot_hbm.main import HobotDetector

detector = HobotDetector("best_hobot_hbm.onnx")
image = cv2.imread("ultralytics/assets/bus.jpg")
detections = detector.predict(image)  # xyxy in original image pixels
```

## Measuring ONNX postprocessing

For each location the decoder compares its maximum logit with `log(conf / (1 - conf))`. NumPy advanced indexing
gathers only the passing locations before class selection, sigmoid and box decoding. Four box channels give direct
left/top/right/bottom distances. With more channels, the decoder computes the softmax expectation over
`channels / 4` DFL bins for each side.

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` in the environment before
starting Python for single-thread measurements. ONNX Runtime uses one thread. The `--benchmark` option reuses one
frame's outputs, warms up 30 times, then reports the mean, P50 and P95 over 1,000 calls, including class-aware NMS.
Image preparation, inference, coordinate restoration and drawing are excluded. Repeat with crowded scenes and
representative thresholds because NMS cost depends on the number of passing candidates.

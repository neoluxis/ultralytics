# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Build the CPU decoder directly from raw Hobot head shapes, independent of the BPU compiler."""

from __future__ import annotations

import numpy as np


def save_postproc(body, path, metadata):
    """Write a single-frame FP32 decoder for a static NCHW detection graph."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(body), load_external_data=False)
    onnx.checker.check_model(model)
    mode, max_det = metadata["nms_mode"], metadata["max_det"]
    outputs = model.graph.output
    nodes, constants, inputs = [], [], []

    def arg(name, shape):
        inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        return name

    def parameter(name, value):
        constants.append(numpy_helper.from_array(np.array([value], dtype=np.float32), name))
        return arg(name, [1])

    def const(value, dtype=np.int64):
        name = f"c{len(constants)}"
        constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(kind, *args, **attrs):
        name = f"v{len(nodes)}"
        nodes.append(helper.make_node(kind, args, [name], **attrs))
        return name

    def fp(x):
        return op("Cast", x, to=TensorProto.FLOAT)

    def col(x):
        return op("Unsqueeze", x, const([1]))

    def cat(*xs):
        return op("Concat", *xs, axis=0)

    def passing(x):
        return op("Squeeze", op("NonZero", op("Greater", x, threshold)), const([0]))

    def topk(values, limit):
        # Include a last-place sentinel so an empty frame never calls TopK with k=0.
        padded = cat(values, const([-np.inf], np.float32))
        k = op("Min", op("Shape", padded), const([limit]))
        nodes.append(helper.make_node("TopK", [padded, k], ["ranked", "order"], axis=0))
        return op("Slice", "order", const([0]), op("Shape", values))

    shapes = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in outputs]
    for out, shape in zip(outputs, shapes):
        arg(out.name, [1, *shape[1:]])
    info = arg("image_info", [5])  # height, width, scale, left, top
    conf = parameter("conf_thres", metadata["conf"])
    threshold = op("Log", op("Div", conf, op("Sub", const(1, np.float32), conf)))
    nc, channels = shapes[0][1], shapes[1][1]
    candidates, locations, levels = [], [], []
    anchors = 0
    for cls, box, shape in zip(outputs[::2], outputs[1::2], shapes[::2]):
        h, w = shape[2:]
        stride = int(cls.name.split("_")[-1])
        logits = op("Reshape", cls.name, const([nc, h * w]))
        idx = passing(op("ReduceMax", logits, axes=[0], keepdims=0))
        candidates.append(op("Transpose", op("Gather", logits, idx, axis=1), perm=[1, 0]))
        levels.append((box.name, anchors, h * w, w, stride, idx))
        if mode == "e2e":
            locations.append(op("Add", idx, const(anchors)))
        anchors += h * w

    logits = cat(*candidates)
    if mode == "e2e":
        # A position may win for several classes. Rank sparse pairs before reading any box values.
        flat = op("Reshape", logits, const([-1]))
        valid = passing(flat)
        chosen = op("Gather", valid, topk(op("Gather", flat, valid), min(max_det, anchors)))
        loc = op("Gather", cat(*locations), op("Div", chosen, const(nc)))
        labels = op("Mod", chosen, const(nc))
        scores = op("Sigmoid", op("Gather", flat, chosen))
    else:
        labels = op("ArgMax", logits, axis=1, keepdims=0)
        scores = op("Sigmoid", op("ReduceMax", logits, axes=[1], keepdims=0))

    regressions, positions, strides, ranks = [], [], [], []
    for box, start, size, w, stride, idx in levels:
        if mode == "e2e":
            local = op("Sub", loc, const(start))
            mask = op("And", op("GreaterOrEqual", local, const(0)), op("Less", local, const(size)))
            rank = op("Squeeze", op("NonZero", mask), const([0]))
            ranks.append(rank)
            idx = op("Gather", local, rank)
        raw = op("Reshape", box, const([channels, size]))
        regressions.append(op("Transpose", op("Gather", raw, idx, axis=1), perm=[1, 0]))
        x, y = fp(op("Mod", idx, const(w))), fp(op("Div", idx, const(w)))
        positions.append(op("Concat", col(x), col(y), axis=1))
        strides.append(op("Expand", const(stride, np.float32), op("Shape", idx)))
    raw, grid, stride = (cat(*parts) for parts in (regressions, positions, strides))
    bins = channels // 4
    if bins > 1:
        weights = op("Softmax", op("Reshape", raw, const([-1, 4, bins])), axis=2)
        raw = op("MatMul", weights, const(np.arange(bins), np.float32))
    centers = op("Add", op("Concat", grid, grid, axis=1), const(0.5, np.float32))
    xy = op("Mul", op("Add", centers, op("Mul", raw, const([-1, -1, 1, 1], np.float32))), col(stride))
    if mode == "e2e":
        # Restore global score order after gathering selected boxes level by level.
        xy = op("ScatterND", op("ConstantOfShape", op("Shape", xy)), col(cat(*ranks)), xy)
    elif mode == "embedded":
        mask = op("Equal", labels, const(np.arange(nc)[:, None]))
        per_class = op("Where", mask, scores, const(-1, np.float32))
        keep = op(
            "NonMaxSuppression",
            op("Unsqueeze", xy, const([0])),
            op("Unsqueeze", per_class, const([0])),
            const(max_det),
            parameter("iou_thres", metadata["iou"]),
            const(0, np.float32),
        )
        idx = op("Gather", keep, const(2), axis=1)
        idx = op("Gather", idx, topk(op("Gather", scores, idx), max_det))
        xy, scores, labels = (op("Gather", x, idx) for x in (xy, scores, labels))

    offset = op("Gather", info, const([3, 4, 3, 4]))
    xy = op("Div", op("Sub", xy, offset), op("Gather", info, const(2)))
    if mode != "external":  # Clip only after suppression to preserve the original IoUs.
        bounds = op("Gather", info, const([1, 0, 1, 0]))
        xy = op("Min", op("Max", xy, const(0, np.float32)), bounds)
    nodes.append(helper.make_node("Concat", [xy, col(scores), col(fp(labels))], ["detections"], axis=1))
    result = helper.make_tensor_value_info("detections", TensorProto.FLOAT, ["N", 6])
    graph = helper.make_graph(nodes, "HobotPostprocess", inputs, [result], constants)
    tail = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    tail.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(tail, full_check=True)
    onnx.save(tail, str(path))

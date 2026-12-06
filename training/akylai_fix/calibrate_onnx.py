"""Калибровка выхода модели под нужный рабочий порог: p' = sigmoid(logit(p) + b),
b подобран так, что исходный порог --src переходит в --dst (по умолчанию 0.6 -> 0.95).
Монотонное преобразование: порядок скоров (и вся кривая recall/FA) не меняется, меняется только
шкала — модель можно ставить на штатный порог устройства.

    python training/akylai_fix/calibrate_onnx.py IN.onnx OUT.onnx --src 0.6 --dst 0.95
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import onnx
from onnx import helper


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--src", type=float, default=0.6)
    ap.add_argument("--dst", type=float, default=0.95)
    a = ap.parse_args()
    b = logit(a.dst) - logit(a.src)

    m = onnx.load(a.inp)
    g = m.graph
    y = g.output[0].name
    pre = "calib_"
    g.initializer.extend([
        helper.make_tensor(pre + "eps", onnx.TensorProto.FLOAT, [], [1e-6]),
        helper.make_tensor(pre + "hi", onnx.TensorProto.FLOAT, [], [1 - 1e-6]),
        helper.make_tensor(pre + "one", onnx.TensorProto.FLOAT, [], [1.0]),
        helper.make_tensor(pre + "b", onnx.TensorProto.FLOAT, [], [b]),
    ])
    g.node.extend([
        helper.make_node("Clip", [y, pre + "eps", pre + "hi"], [pre + "p"]),
        helper.make_node("Sub", [pre + "one", pre + "p"], [pre + "q"]),
        helper.make_node("Div", [pre + "p", pre + "q"], [pre + "odds"]),
        helper.make_node("Log", [pre + "odds"], [pre + "logit"]),
        helper.make_node("Add", [pre + "logit", pre + "b"], [pre + "z"]),
        helper.make_node("Sigmoid", [pre + "z"], [pre + "out"]),
    ])
    old = g.output[0]
    new = helper.make_tensor_value_info(pre + "out", old.type.tensor_type.elem_type,
                                        [d.dim_value or d.dim_param for d in old.type.tensor_type.shape.dim])
    g.output.remove(old)
    g.output.append(new)
    onnx.checker.check_model(m)
    onnx.save(m, a.out, save_as_external_data=False)

    import onnxruntime as ort
    s0 = ort.InferenceSession(a.inp, providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    x = np.random.randn(64, 16, 96).astype(np.float32) * 3
    p0 = np.array([s0.run(None, {s0.get_inputs()[0].name: x[i:i + 1]})[0].item() for i in range(64)])
    p1 = np.array([s1.run(None, {s1.get_inputs()[0].name: x[i:i + 1]})[0].item() for i in range(64)])
    agree = ((p0 >= a.src) == (p1 >= a.dst)).mean()
    print(f"b={b:.4f}; решения при {a.src} (до) и {a.dst} (после) совпадают: {agree * 100:.1f}% -> {a.out}")


if __name__ == "__main__":
    main()

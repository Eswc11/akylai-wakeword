"""Склеивает несколько wake-word моделей в ОДИН .onnx: общий вход (1,16,96) -> среднее выходов.
На устройстве подключается как обычная модель openWakeWord.

    python training/akylai_fix/merge_ensemble.py --out D:/akylai_fix/results/akylai_ens.onnx A.onnx B.onnx
"""
from __future__ import annotations

import argparse

import numpy as np
import onnx
from onnx import compose, helper


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()

    graphs, outs = [], []
    inp = None
    for i, p in enumerate(a.models):
        m = onnx.load(p)
        m = compose.add_prefix(m, prefix=f"m{i}_")
        g = m.graph
        if inp is None:
            inp = helper.make_tensor_value_info("input", g.input[0].type.tensor_type.elem_type,
                                               [d.dim_value or d.dim_param for d in g.input[0].type.tensor_type.shape.dim])
        # вход подмодели -> общий вход
        old = g.input[0].name
        for n in g.node:
            n.input[:] = ["input" if x == old else x for x in n.input]
        graphs.append(g)
        outs.append(g.output[0].name)

    nodes, inits = [], []
    for g in graphs:
        nodes += list(g.node)
        inits += list(g.initializer)
    nodes.append(helper.make_node("Sum", outs, ["sum"]))
    inits.append(helper.make_tensor("inv_n", onnx.TensorProto.FLOAT, [], [1.0 / len(outs)]))
    nodes.append(helper.make_node("Mul", ["sum", "inv_n"], ["output"]))
    o0 = graphs[0].output[0]
    out = helper.make_tensor_value_info("output", o0.type.tensor_type.elem_type,
                                        [d.dim_value or d.dim_param for d in o0.type.tensor_type.shape.dim])
    g = helper.make_graph(nodes, "akylai_ensemble", [inp], [out], initializer=inits)
    first = onnx.load(a.models[0])
    m = helper.make_model(g, opset_imports=first.opset_import, ir_version=first.ir_version)
    onnx.checker.check_model(m)
    onnx.save(m, a.out, save_as_external_data=False)

    # проверка: совпадает со средним отдельных моделей
    import onnxruntime as ort
    x = np.random.randn(4, 16, 96).astype(np.float32)
    ref = []
    for p in a.models:
        s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        ref.append(np.concatenate([s.run(None, {s.get_inputs()[0].name: x[j:j + 1]})[0] for j in range(4)]))
    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    got = np.concatenate([s.run(None, {"input": x[j:j + 1]})[0] for j in range(4)])
    print("max diff vs mean:", float(np.abs(got - np.mean(ref, 0)).max()), "->", a.out)


if __name__ == "__main__":
    main()

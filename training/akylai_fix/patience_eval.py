"""Подбор patience: срабатывание, только если скор >= порога N кадров подряд (кадр = 80 мс).
Как Model(..., patience=...) в openWakeWord. Модель не переобучается — меняется только правило срабатывания.

Для каждого клипа считается «скор с patience N» = max_t min(score[t..t+N-1]);
FA/час — события на валидационной речи (как compare.py) по скользящему минимуму из N кадров.

    python training/akylai_fix/patience_eval.py --models A.onnx B.onnx --n 1 2 3 4 --thr 0.95 --save scores.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402  (пути, группы, events, val_windows)
from compare import EV, POS, NEG, Model, events, predict, val_windows, VAL_HOURS  # noqa: E402


def run_min(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) < n:
        return x if n <= 1 else np.array([x.min()]) if len(x) else x
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x, n).min(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="первая — базовая")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--thr", type=float, default=0.95)
    ap.add_argument("--save")
    a = ap.parse_args()
    keys = [Path(p).stem for p in a.models]
    m = Model(wakeword_models=a.models, inference_framework="onnx")
    sc = {(k, g, n): [] for k in keys for g in POS + NEG for n in a.n}
    for g in POS + NEG:
        if not (EV / g).exists():
            continue
        for p in sorted((EV / g).glob("*.wav")):
            x, _ = sf.read(p, dtype="float32", always_2d=True)
            m.reset()
            pr = m.predict_clip((np.clip(x.mean(1), -1, 1) * 32767).astype(np.int16), padding=1)
            for k in keys:
                s = np.array([f[k] for f in pr], dtype=np.float32)
                for n in a.n:
                    sc[(k, g, n)].append(float(run_min(s, n).max()))
        print(f"  группа {g}", file=sys.stderr, flush=True)
    val = val_windows()
    vs = {}
    for mp, k in zip(a.models, keys):
        v = predict(ort.InferenceSession(mp, providers=["CPUExecutionProvider"]), val)
        for n in a.n:
            vs[(k, n)] = run_min(v, n)
    S = {kk: np.array(v) for kk, v in sc.items()}
    if a.save:
        np.savez_compressed(a.save, **{f"{k}|{g}|{n}": v for (k, g, n), v in S.items()},
                            **{f"{k}|__val__|{n}": v.astype(np.float16) for (k, n), v in vs.items()})

    def row(k, n, t):
        c = [k, str(n), f"{t:.2f}"]
        c += [f"{(S[(k, g, n)] >= t).mean() * 100:.1f}%" for g in POS + NEG if len(S[(k, g, n)])]
        c.append(f"{events(vs[(k, n)], t) / VAL_HOURS:.2f}")
        return c

    gs = [g for g in POS + NEG if len(S[(keys[0], g, a.n[0])])]
    hdr = ["модель", "patience", "порог"] + [("recall " if g in POS else "FA ") + g for g in gs] + ["FA/час"]

    def table(title, rows):
        print(f"\n### {title}\n\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        for r in rows:
            print("| " + " | ".join(r) + " |")

    table(f"Порог {a.thr}", [row(k, n, a.thr) for k in keys for n in a.n])
    # равный recall (pos_api+pos_real) — как у последней модели без patience при a.thr
    ref = keys[-1]
    target = (np.concatenate([S[(ref, "pos_api", a.n[0])], S[(ref, "pos_real", a.n[0])]]) >= a.thr).mean()
    rows = []
    for k in keys:
        for n in a.n:
            pp = np.concatenate([S[(k, "pos_api", n)], S[(k, "pos_real", n)]])
            t = float(np.quantile(pp, 1 - target))
            rows.append(row(k, n, min(max(t, 0.01), 0.999)))
    table(f"Равный recall = {target * 100:.1f}% (как у {ref}, patience {a.n[0]}, порог {a.thr})", rows)


if __name__ == "__main__":
    main()

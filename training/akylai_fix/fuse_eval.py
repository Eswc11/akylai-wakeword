"""Покадровое объединение моделей (среднее скоров) на папках с клипами: пик по клипу, доля >= порога.

    python training/akylai_fix/fuse_eval.py --models A.onnx B.onnx ... --ens a+b a+a+b --dirs DIR... --thr 0.95 0.6
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from openwakeword.model import Model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ens", nargs="*", default=[])
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--thr", type=float, nargs="+", default=[0.95])
    a = ap.parse_args()
    m = Model(wakeword_models=a.models, inference_framework="onnx")
    keys = [Path(p).stem for p in a.models] + a.ens
    for d in a.dirs:
        fs = sorted(Path(d).glob("*.wav"))
        sc = {k: [] for k in keys}
        for f in fs:
            x, _ = sf.read(f, dtype="int16")
            if x.ndim > 1:
                x = x[:, 0]
            z = np.zeros(16000, np.int16)
            m.reset()
            pr = m.predict_clip(np.concatenate([z, x, z]))
            for e in a.ens:
                parts = e.split("+")
                for p in pr:
                    p[e] = float(np.mean([p[k] for k in parts]))
            for k in keys:
                sc[k].append(max(p[k] for p in pr))
        print(f"\n{d}: {len(fs)} клипов")
        for k in keys:
            s = np.array(sc[k])
            print(f"  {k:60s} " + "  ".join(f">={t}: {int((s >= t).sum())}/{len(s)} ({100 * (s >= t).mean():.0f}%)" for t in a.thr))


if __name__ == "__main__":
    main()

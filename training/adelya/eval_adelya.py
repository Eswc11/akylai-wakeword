"""Оценка моделей «Аделя» (по образцу training/akylai/eval_det.py).

Метрики для каждого *.onnx в D:/adelya_oww/oww:
  * AUT       — площадь под DET-кривой (меньше = лучше), как у команды
  * recall    — позитивы на ОТЛОЖЕННЫХ голосах (их не было в обучении)
  * FPPH      — ложные срабатывания в час на ~11.3 ч общей речи; считаются СОБЫТИЯ
                (подряд идущие кадры выше порога = одно срабатывание), а не кадры
  * conf_FA   — доля двойников-holdout (Аделия, Наиля, Аллея...), на которых модель сработала
  * real_FA   — доля реальных клипов датасета Акылай (вкл. «акылай»), где модель сработала

    python training/adelya/eval_adelya.py [--model путь.onnx]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

OWW = Path(r"D:/adelya_oww/oww")
FEAT = OWW / "adelya"
VAL = Path(r"D:/adelya_oww/data/validation_set_features.npy")
VAL_HOURS = 11.3
TARGET_FPPH = 0.5


def predict(sess, feats: np.ndarray, bs: int = 512) -> np.ndarray:
    iname = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(feats), bs):
        try:
            out.append(sess.run(None, {iname: feats[i:i + bs].astype(np.float32)})[0].ravel())
        except Exception:  # модель с фиксированным batch=1
            for j in range(i, min(i + bs, len(feats))):
                out.append(sess.run(None, {iname: feats[j:j + 1].astype(np.float32)})[0].ravel())
    return np.concatenate(out)


def val_windows() -> np.ndarray:
    v = np.load(str(VAL))
    if v.ndim == 3:
        return v
    # (frames, 96) -> скользящие окна по 16 кадров с шагом 1 (как в потоке)
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(v, (16, 96))[:, 0]   # view, без копии (~3 ГБ иначе)


def events(scores: np.ndarray, thr: float, refractory: int = 10) -> int:
    """Число срабатываний: после срабатывания refractory кадров (~0.8 с) глухие, потом снова
    может сработать (как устройство). Непрерывный «залип» выше порога = много срабатываний."""
    n, nxt = 0, -1
    for i in np.flatnonzero(scores >= thr):
        if i >= nxt:
            n += 1
            nxt = i + refractory
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    pos = np.load(str(FEAT / "positive_features_test.npy"))
    neg = np.load(str(FEAT / "negative_features_test.npy"))
    conf = np.load(str(FEAT / "confusable_features_test.npy")) if (FEAT / "confusable_features_test.npy").exists() else None
    val = val_windows()
    print(f"pos_test={len(pos)} neg_test={len(neg)} conf_holdout={0 if conf is None else len(conf)} "
          f"val_windows={len(val)} (~{VAL_HOURS} ч)")

    models = [Path(args.model)] if args.model else sorted(OWW.glob("*.onnx"))
    thr = np.linspace(0, 1, 201)
    print("\n" + "=" * 100)
    print(f"{'model':18s}{'AUT':>7}{'rec@.5':>8}{'FPPH@.5':>9}{'conf@.5':>9}{'thr*':>6}"
          f"{'rec@thr*':>10}{'FPPH@thr*':>10}{'conf@thr*':>10}{'neg@thr*':>9}")
    print("-" * 100)
    for mp in models:
        sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
        ps, ns, vs = predict(sess, pos), predict(sess, neg), predict(sess, val)
        cs = predict(sess, conf) if conf is not None else np.zeros(0)
        allneg = np.concatenate([ns, vs])
        fpr = np.array([(allneg >= t).mean() for t in thr])
        fnr = np.array([(ps < t).mean() for t in thr])
        si = np.argsort(fpr)
        aut = float(np.trapz(fnr[si], fpr[si]))
        fpph = np.array([events(vs, t) / VAL_HOURS for t in thr])
        ok = np.flatnonzero(fpph <= TARGET_FPPH)
        bi = ok[np.argmax([(ps >= thr[i]).mean() for i in ok])] if len(ok) else int(np.argmin(fpph))
        t = thr[bi]
        cf = lambda th: (cs >= th).mean() * 100 if len(cs) else float("nan")  # noqa: E731
        print(f"{mp.stem:18s}{aut:7.3f}{(ps >= .5).mean() * 100:7.1f}%{events(vs, .5) / VAL_HOURS:9.2f}"
              f"{cf(.5):8.1f}%{t:6.2f}{(ps >= t).mean() * 100:9.1f}%{fpph[bi]:10.2f}{cf(t):9.1f}%"
              f"{(ns >= t).mean() * 100:8.1f}%")
    print("=" * 100)
    print(f"thr* = порог с max recall при FPPH <= {TARGET_FPPH}. conf = двойники-holdout, neg = тестовые негативы.")


if __name__ == "__main__":
    main()

"""До/после: модель команды vs akylai_fix на честных тестовых группах (prepare_data.py -> D:/akylai_fix/eval).

Для каждой модели:
  * пиковый скор в потоке на каждом клипе (predict_clip, как на устройстве);
  * FPPH — ложные срабатывания в час на ~11.3 ч общей речи (события, refractory 0.8 с).
Таблица 1 — при штатном пороге 0.5.
Таблица 2 — при РАВНОМ recall: порог каждой модели подбирается так, чтобы recall на
            pos_api+pos_real был равен recall модели команды при 0.5. Так сравнение честное:
            нельзя «выиграть» по ложным, просто став глуше.

    python training/akylai_fix/compare.py --models training/akylai/models/akylai_real.onnx D:/akylai_fix/oww/akylai_fix.onnx
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training" / "adelya"))
from openwakeword.model import Model  # noqa: E402
import eval_adelya  # noqa: E402
from eval_adelya import events, predict, val_windows, VAL_HOURS  # noqa: E402
if os.environ.get("AKYLAI_VAL"):          # Colab: свои пути
    eval_adelya.VAL = Path(os.environ["AKYLAI_VAL"])

EV = Path(os.environ.get("AKYLAI_EVAL", r"D:/akylai_fix/eval"))
POS = ["pos_api", "pos_real", "pos_noisy"]
NEG = ["conf_api", "conf_hn", "conf_real", "speech_real", "speech_yt", "speech_ky", "speech_cv", "noise"]
DESC = {
    "pos_api": "«Акылай», новые голоса akylai.com",
    "pos_real": "«Акылай», живые записи (30%)",
    "pos_noisy": "«Акылай» в шуме, SNR 0-10 дБ",
    "conf_api": "двойники (Алтынай, Николай...), новые голоса+имена",
    "conf_hn": "двойники из hard_negatives.parquet (test + слова из holdout)",
    "conf_real": "живые двойники (30%)",
    "speech_real": "живая обычная речь (30%)",
    "speech_yt": "обычная речь YouTube (20% роликов, не в обучении)",
    "speech_ky": "кыргызская речь FLEURS test (новые дикторы, не в обучении)",
    "speech_cv": "кыргызская речь Common Voice test (новые дикторы, не в обучении)",
    "noise": "шум/музыка MUSAN, клипы по 10 с",
}


def peaks_all(model_paths: list[str], ens: list[list[str]] = ()) -> dict[str, dict[str, np.ndarray]]:
    """Все модели в одном Model: аудиопризнаки считаются один раз на клип (в N раз быстрее).
    ens — группы моделей, чьи покадровые скоры усредняются (ансамбль, ключ 'a+b')."""
    m = Model(wakeword_models=model_paths, inference_framework="onnx")
    keys = [Path(p).stem for p in model_paths]
    assert set(keys) <= set(m.models), (keys, list(m.models))
    keys += ["+".join(e) for e in ens]
    out = {k: {} for k in keys}
    for g in POS + NEG:
        if not (EV / g).exists():
            continue
        sc = {k: [] for k in keys}
        for p in sorted((EV / g).glob("*.wav")):
            x, _ = sf.read(p, dtype="float32", always_2d=True)
            m.reset()
            x16 = (np.clip(x.mean(1), -1, 1) * 32767).astype(np.int16)
            pr = m.predict_clip(x16, padding=1)
            for e in ens:
                for f in pr:
                    f["+".join(e)] = float(np.mean([f[k] for k in e]))
            for k in keys:
                sc[k].append(max(f[k] for f in pr))
        for k in keys:
            out[k][g] = np.array(sc[k])
        print(f"  группа {g}: {len(sc[keys[0]])} клипов", file=sys.stderr, flush=True)
    return out


def row(name, s, vs, t) -> list[str]:
    cells = [name, f"{t:.2f}"]
    cells += [f"{(s[g] >= t).mean() * 100:.1f}%" for g in POS]
    cells += [f"{(s[g] >= t).mean() * 100:.1f}%" for g in NEG]
    cells.append(f"{events(vs, t) / VAL_HOURS:.2f}")
    return cells


def table(title, rows) -> None:
    hdr = ["модель", "порог"] + [f"recall {g}" for g in POS] + [f"FA {g}" for g in NEG] + ["FA/час"]
    print(f"\n### {title}\n")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="первая — базовая (команды)")
    ap.add_argument("--ens", nargs="*", default=[], help="ансамбли: стемы моделей через '+', напр. a_w10+b_w1010")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.5], help="штатные пороги (у команды 0.95)")
    ap.add_argument("--save", help="сохранить скоры в .npz (чтобы пересчитывать пороги без прогона)")
    a = ap.parse_args()
    ens = [e.split("+") for e in a.ens]
    val = val_windows()
    pk = peaks_all(a.models, ens)
    res, vss = [], {}
    for mp in a.models:
        sess = ort.InferenceSession(mp, providers=["CPUExecutionProvider"])
        vss[Path(mp).stem] = predict(sess, val)
        res.append((Path(mp).stem, pk[Path(mp).stem], vss[Path(mp).stem]))
        print(f"готово: {mp}", file=sys.stderr, flush=True)
    for e in ens:
        k = "+".join(e)
        res.append((k, pk[k], np.mean([vss[x] for x in e], axis=0)))

    print("\nгруппы:", {g: len(res[0][1][g]) for g in POS + NEG})
    for g in POS + NEG:
        print(f"  {g}: {DESC[g]}")
    if a.save:
        np.savez_compressed(a.save, **{f"{n}|{g}": s[g] for n, s, _ in res for g in s},
                            **{f"{n}|__val__": vs.astype(np.float16) for n, _, vs in res})
    base = res[0][1]
    for T in a.thr:
        table(f"Порог {T}", [row(n, s, vs, T) for n, s, vs in res])
        target = (np.concatenate([base["pos_api"], base["pos_real"]]) >= T).mean()
        rows = []
        for n, s, vs in res:
            pp = np.concatenate([s["pos_api"], s["pos_real"]])
            t = float(np.quantile(pp, 1 - target)) if target < 1 else float(pp.min())
            rows.append(row(n, s, vs, min(max(t, 0.01), 0.999)))
        table(f"Равный recall = {target * 100:.1f}% (как у базовой при {T})", rows)
    print("\nrecall — больше лучше; FA — меньше лучше. Живые записи модель команды, вероятно, видела в обучении.")


if __name__ == "__main__":
    main()

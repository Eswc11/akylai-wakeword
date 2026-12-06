"""Поиск ложных срабатываний на НОВОЙ кыргызской речи (google/fleurs ky_kg).

  * test  -> eval/speech_ky (честная тестовая группа, в обучение не идёт);
  * train+dev -> прогоняем модель, куски ~2.3 с вокруг пика (скор >= THR) пишем в
    oww/mined/*.wav — это жёсткие негативы для следующего раунда.
Клипы, в тексте которых есть «акылай», пропускаем.

    python training/akylai_fix/mine_fleurs.py --model D:/akylai_fix/results/akylai_fix_w10.onnx
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from openwakeword.model import Model  # noqa: E402

F = Path(r"D:/akylai_fix/fleurs")
EV = Path(r"D:/akylai_fix/eval/speech_ky")
OUT = Path(r"D:/akylai_fix/oww/mined")
SR, CH = 16000, 1280
THR = 0.1          # низкий порог: берём и «почти срабатывания»
csv.field_size_limit(10 ** 8)


def extract(split: str) -> Path:
    d = F / split
    if not d.exists() or not any(d.glob("*.wav")):
        d.mkdir(exist_ok=True)
        with tarfile.open(F / f"{split}.tar.gz") as t:
            for m in t:
                if m.isfile() and m.name.endswith(".wav"):
                    (d / Path(m.name).name).write_bytes(t.extractfile(m).read())
    return d


def banned(split: str) -> set[str]:
    out = set()
    with open(F / f"{split}.tsv", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) > 3 and "акылай" in (r[2] + r[3]).lower():
                out.add(r[1])
    return out


def load(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        import torch, torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    m = Model(wakeword_models=[a.model], inference_framework="onnx")
    key = list(m.models)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)

    d, bad = extract("test"), banned("test")
    n_ev = 0
    for p in sorted(d.glob("*.wav")):
        if p.name not in bad:
            sf.write(EV / p.name, load(p), SR, subtype="PCM_16"); n_ev += 1
    print("eval speech_ky:", n_ev, flush=True)

    stats, sec = [], 0.0
    for split in ("train", "dev"):
        d, bad = extract(split), banned(split)
        files = [p for p in sorted(d.glob("*.wav")) if p.name not in bad]
        for k, p in enumerate(files):
            x = load(p)
            sec += len(x) / SR
            m.reset()
            sc = np.array([f[key] for f in m.predict_clip((np.clip(x, -1, 1) * 32767).astype(np.int16), padding=1)])
            hits, last = 0, -100
            for i in np.argsort(-sc):
                if sc[i] < THR or hits >= 3:
                    break
                if abs(i - last) < 15:
                    continue
                end = (i + 1) * CH - SR                       # конец окна модели в исходном аудио
                a0, a1 = max(0, end - int(2.0 * SR)), min(len(x), end + int(0.3 * SR))
                if a1 - a0 > SR // 2:
                    sf.write(OUT / f"fl_{p.stem}_{i}.wav", x[a0:a1], SR, subtype="PCM_16")
                    hits += 1; last = i
            stats.append((p.name, float(sc.max())))
            if k % 200 == 0:
                print(f"  {split} {k}/{len(files)}  mined={len(list(OUT.glob('*.wav')))}", flush=True)
    mx = np.array([s for _, s in stats])
    print(json.dumps({"clips": len(mx), "hours": round(sec / 3600, 2), "mined": len(list(OUT.glob('*.wav'))),
                      ">=0.1": int((mx >= .1).sum()), ">=0.3": int((mx >= .3).sum()),
                      ">=0.5": int((mx >= .5).sum())}, ensure_ascii=False))
    json.dump(stats, open(OUT.parent / "mined_stats.json", "w"))


if __name__ == "__main__":
    main()

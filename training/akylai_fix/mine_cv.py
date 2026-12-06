"""Раунд 5: ложные срабатывания на Common Voice Kyrgyz (fsicoli/common_voice_17_0, CC0).

  * test  -> eval/speech_cv (новая честная тестовая группа, в обучение не идёт);
  * train+dev+other -> прогоняем модель, куски ~2.3 с вокруг пика (скор >= THR) -> oww/mined_cv/*.wav.
Дикторы test пересекаются с train у CV редко, но на всякий случай клипы дикторов из test
в майнинг не берём.

    python training/akylai_fix/mine_cv.py --model D:/akylai_fix/results/akylai_ens_r3w1010_r4w1010.onnx
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from openwakeword.model import Model  # noqa: E402

CV = Path(r"D:/akylai_fix/cv_ky")
EV = Path(r"D:/akylai_fix/eval/speech_cv")
OUT = Path(r"D:/akylai_fix/oww/mined_cv")
SR, CH = 16000, 1280
THR = 0.1
csv.field_size_limit(10 ** 8)


def meta(split: str) -> dict[str, tuple[str, str]]:
    with open(CV / f"{split}.tsv", encoding="utf-8") as f:
        return {r["path"]: (r["client_id"], r["sentence"]) for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


def clips(split: str):
    with tarfile.open(CV / f"ky_{split}_0.tar") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".mp3"):
                yield Path(m.name).name, t.extractfile(m).read()


def decode(b: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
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

    test_meta = meta("test")
    test_spk = {c for c, _ in test_meta.values()}
    n_ev = 0
    for name, b in clips("test"):
        if "акылай" in test_meta.get(name, ("", ""))[1].lower():
            continue
        sf.write(EV / (Path(name).stem + ".wav"), decode(b), SR, subtype="PCM_16"); n_ev += 1
    print("eval speech_cv:", n_ev, flush=True)

    stats, sec, skipped = [], 0.0, 0
    for split in ("train", "dev", "other"):
        md = meta(split)
        for k, (name, b) in enumerate(clips(split)):
            spk, sent = md.get(name, ("", ""))
            if spk in test_spk or "акылай" in sent.lower():
                skipped += 1; continue
            x = decode(b)
            sec += len(x) / SR
            m.reset()
            sc = np.array([f[key] for f in m.predict_clip((np.clip(x, -1, 1) * 32767).astype(np.int16), padding=1)])
            hits, last = 0, -100
            for i in np.argsort(-sc):
                if sc[i] < THR or hits >= 3:
                    break
                if abs(i - last) < 15:
                    continue
                end = (i + 1) * CH - SR
                a0, a1 = max(0, end - int(2.0 * SR)), min(len(x), end + int(0.3 * SR))
                if a1 - a0 > SR // 2:
                    sf.write(OUT / f"cv_{Path(name).stem}_{i}.wav", x[a0:a1], SR, subtype="PCM_16")
                    hits += 1; last = i
            stats.append((name, float(sc.max())))
            if k % 500 == 0:
                print(f"  {split} {k}  mined={len(list(OUT.glob('*.wav')))}", flush=True)
    mx = np.array([s for _, s in stats])
    print(json.dumps({"clips": len(mx), "hours": round(sec / 3600, 2), "skipped_test_spk": skipped,
                      "mined": len(list(OUT.glob('*.wav'))), ">=0.1": int((mx >= .1).sum()),
                      ">=0.3": int((mx >= .3).sum()), ">=0.5": int((mx >= .5).sum())}, ensure_ascii=False))
    json.dump(stats, open(OUT.parent / "mined_cv_stats.json", "w"))


if __name__ == "__main__":
    main()

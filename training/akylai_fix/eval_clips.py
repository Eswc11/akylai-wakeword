"""Оценка wake word моделей «Акылай» на клипах датасета akylai-dataset-v2 (+ любые папки wav).

Для каждого клипа считается ПИКОВЫЙ скор в потоке (как на устройстве, predict_clip),
затем доля срабатываний при порогах. Группы датасета:
  real_pos   true_*.wav label=1  — живые «Акылай»
  real_conf  false_*/true_* label=0 — живые двойники (Асылай, Актай, Алай...)
  real_speech id_*.wav label=0  — живая обычная речь
  tts_conf   uuid label=0        — синтетические двойники (Алтынай, Айкул...)
  tts_pos    uuid label=1        — синтетические «Акылай»
ВНИМАНИЕ: модель команды, скорее всего, видела эти клипы в обучении -> цифры оптимистичные.

    python training/akylai_fix/eval_clips.py --model training/akylai/models/akylai_real.onnx --n 400
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from openwakeword.model import Model  # noqa: E402

DATA = Path(r"D:/adelya_oww/data/akylai_v2")
THRS = (0.5, 0.7, 0.9, 0.95)


def group(path: str, label: int) -> str:
    m = re.match(r"([a-z]+)_\d+\.wav$", path or "")
    g = m.group(1) if m else "uuid"
    if g == "uuid":
        return "tts_pos" if label == 1 else "tts_conf"
    if g == "id":
        return "real_speech"
    return "real_pos" if label == 1 else "real_conf"


def index() -> list[tuple[str, int, str]]:
    cache = DATA / "index.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows = []
    for f in sorted(glob.glob(str(DATA / "*.parquet"))):
        t = pq.read_table(f, columns=["audio", "label"]).to_pydict()
        rows += [(f, i, group(a["path"], l)) for i, (a, l) in enumerate(zip(t["audio"], t["label"]))]
    cache.write_text(json.dumps(rows))
    return rows


def to_int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=400, help="клипов на группу (0 = все)")
    ap.add_argument("--dirs", nargs="*", default=[], help="доп. папки wav: имя=путь")
    a = ap.parse_args()

    m = Model(wakeword_models=[a.model], inference_framework="onnx")
    key = list(m.models)[0]

    def peak(x16: np.ndarray) -> float:
        m.reset()
        return max(p[key] for p in m.predict_clip(to_int16(x16), padding=1))

    rows = index()
    rnd = random.Random(0)
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(r[2], []).append(r)
    res = {}
    cols: dict[str, object] = {}
    for g, rs in sorted(groups.items()):
        rs = rs if not a.n or len(rs) <= a.n else rnd.sample(rs, a.n)
        sc = []
        for f, i, _ in rs:
            if f not in cols:
                cols = {f: pq.read_table(f, columns=["audio"]).column("audio")}
            x, sr = sf.read(io.BytesIO(cols[f][i].as_py()["bytes"]), dtype="float32", always_2d=True)
            sc.append(peak(x.mean(1)))
        res[g] = np.array(sc)
    for spec in a.dirs:
        name, path = spec.split("=", 1)
        sc = []
        for p in sorted(Path(path).glob("*.wav")):
            x, sr = sf.read(p, dtype="float32", always_2d=True)
            sc.append(peak(x.mean(1)))
        res[name] = np.array(sc)

    print(f"\nмодель: {a.model}")
    print(f"{'группа':14s}{'n':>6}" + "".join(f"{'>=' + str(t):>9}" for t in THRS) + f"{'median':>9}")
    for g, sc in res.items():
        print(f"{g:14s}{len(sc):6d}" + "".join(f"{(sc >= t).mean() * 100:8.1f}%" for t in THRS)
              + f"{np.median(sc):9.3f}")
    print("pos-группы: доля = recall; остальные: доля = ложные срабатывания")


if __name__ == "__main__":
    main()

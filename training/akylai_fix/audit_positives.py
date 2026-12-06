"""Аудит меток датасета akylai-dataset-v2: кыргызский Whisper расшифровывает каждый клип.

Пишет D:/akylai_fix/audit.jsonl: {shard, row, group, asr, verdict}
verdict для позитивов:
  ok        — ASR слышит «акылай» (акылай / акыл ай / аклай)
  confuser  — ASR слышит похожее, но ДРУГОЕ слово (аккулай, кулай, алтынай, ах лай...) -> не позитив
  unclear   — остальное (английская каша, пусто) -> отложим
Для негативов отмечает случаи, где ASR слышит «акылай» (возможная ошибка метки).

Повторный запуск продолжает с места остановки.
    python training/akylai_fix/audit_positives.py            # (venv_tts, GPU)
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adelya"))
from gen_tts import ASR, norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from words import CONFUSER_RE, POS_RE  # noqa: E402

DATA = Path(r"D:/adelya_oww/data/akylai_v2")
OUT = Path(r"D:/akylai_fix/audit.jsonl")
BATCH = 16


def verdict(text: str, label: int) -> str:
    t = norm(text)
    pos = bool(POS_RE.search(t))
    if label == 1:
        if pos:
            return "ok"
        return "confuser" if CONFUSER_RE.search(t) else "unclear"
    return "has_wakeword" if pos else "ok"


class BatchASR(ASR):
    @torch.no_grad()
    def batch(self, xs: list[np.ndarray]) -> list[str]:
        f = self.p(xs, sampling_rate=16000, return_tensors="pt").input_features.to(self.m.device)
        ids = self.m.generate(f, max_new_tokens=30)   # язык задан в конфиге дообученной модели
        return self.p.batch_decode(ids, skip_special_tokens=True)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["shard"], r["row"]))
    asr = BatchASR()
    out = open(OUT, "a", encoding="utf-8")
    for sh in sorted(DATA.glob("*.parquet")):
        t = pq.read_table(sh, columns=["audio", "label"])
        audio, labels = t.column("audio"), t.column("label").to_pylist()
        todo = [i for i in range(len(labels)) if (sh.name, i) not in done]
        print(f"{sh.name}: {len(todo)} клипов", flush=True)
        for b in range(0, len(todo), BATCH):
            idx = todo[b:b + BATCH]
            xs, meta = [], []
            for i in idx:
                a = audio[i].as_py()
                x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
                xs.append(x.mean(1))
                meta.append((i, a["path"]))
            for (i, path), text in zip(meta, asr.batch(xs)):
                out.write(json.dumps({"shard": sh.name, "row": i, "path": path, "label": labels[i],
                                      "asr": text.strip(), "verdict": verdict(text, labels[i])},
                                     ensure_ascii=False) + "\n")
            if b % (BATCH * 50) == 0:
                out.flush()
                print(f"  {b + len(idx)}/{len(todo)}", flush=True)
        out.flush()
    out.close()
    summarize()


def summarize() -> None:
    import collections
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    grp = lambda p: "real" if re.match(r"[a-z]+_\d+\.wav$", p or "") else "tts"  # noqa: E731
    c = collections.Counter((grp(r["path"]), r["label"], r["verdict"]) for r in rows)
    for k, v in sorted(c.items()):
        print(k, v)
    conf = collections.Counter(norm(r["asr"]) for r in rows if r["verdict"] == "confuser")
    print("частые 'confuser' среди позитивов:", conf.most_common(25))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
    else:
        main()

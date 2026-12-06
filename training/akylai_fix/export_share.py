"""Экспорт наших akylai.com-двойников (ТОЛЬКО train) в parquet для обмена с коллегами.

Формат как у hard_negatives.parquet: audio{bytes,path}, label=0, text (расшифровка Whisper),
language, voice_id, split, category. Позитивы, test-часть, аудит и скрипты НЕ экспортируются.

    python training/akylai_fix/export_share.py      # venv_tts (нужен GPU для ASR)
"""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_positives import BatchASR  # noqa: E402

SRC = Path(r"D:/akylai_fix/tts/confusable_train")
RAW = Path(r"D:/akylai_fix/akylai_raw")
OUT = Path(r"D:/akylai_fix/share/akylai_confusables_train.parquet")


def main() -> None:
    meta = {p.stem[-12:]: json.loads(p.read_text(encoding="utf-8")) for p in RAW.glob("*.json")}
    files = sorted(SRC.glob("*.wav"))
    asr = BatchASR()
    rows = []
    for i in range(0, len(files), 16):
        chunk = files[i:i + 16]
        xs = [sf.read(p, dtype="float32")[0] for p in chunk]
        for p, x, text in zip(chunk, xs, asr.batch(xs)):
            m = meta.get(p.stem.split("_")[1], {})
            rows.append({"audio": {"bytes": p.read_bytes(), "path": p.name}, "label": 0,
                         "text": text.strip(), "language": m.get("lang"), "voice_id": m.get("voice"),
                         "split": "train", "category": "akylai.com confusable (single word cut)",
                         "duration_ms": int(len(x) / 16)})
        if i % 800 == 0:
            print(f"{i + len(chunk)}/{len(files)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), OUT)
    print("saved", OUT, len(rows))


if __name__ == "__main__":
    main()

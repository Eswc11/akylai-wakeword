"""Данные для дообучения «Акылай» без ложных срабатываний на двойников и шум.

Что меняем относительно модели команды (akylai_real.onnx):
  * позитивы TTS из датасета — только те, где kyrgyz-whisper слышит «Акылай» (аудит);
    клипы, где слышно «Аккулай/Ах лай/Акула», уходят в НЕГАТИВЫ (жёсткие двойники);
  * + двойники с akylai.com (Алтынай, Николай, Кулай, ...) x CONF_DUP;
  * + шум/музыка MUSAN: как фон для аугментации и как отдельные негативы.

Честный тест (в обучение не попадает):
  * голоса akylai.com из test-части и двойники-HOLDOUT (words.py);
  * 30% живых записей (pos / двойники / речь) — по хэшу имени файла;
  * 20% файлов MUSAN: шум-тест и позитивы, смешанные с этим шумом (SNR 0..10 дБ).
  (модель команды, вероятно, видела живые записи -> на них её цифры оптимистичны)

    python training/akylai_fix/prepare_data.py          # venv_oww
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio

W = Path(r"D:/akylai_fix")
TTS = W / "tts"                                   # нарезка akylai.com
AUDIT = W / "audit.jsonl"
MUSAN = W / "data" / "musan"
HN = W / "hard_negatives.parquet"                # от руководителя
TTS_HN = W / "tts_hard_negatives.parquet"        # 664 двойника разными голосами akylai.com
YT = W / "youtube_negatives.parquet"             # ~10k кусков обычной речи с YouTube
YT_TEST = 0.2                                     # доля роликов (по source_video) в тест
INDEX = Path(r"D:/adelya_oww/data/akylai_v2/index.json")   # [shard, row, group] из eval_clips.py
OWW = W / "oww" / "akylai_fix"                    # то, что читает train.py
BG = W / "oww" / "backgrounds_wav"
EV = W / "eval"                                   # тестовые группы для сравнения моделей
SR = 16000
CONF_DUP = 3
REAL_TEST = 0.3
rng = np.random.default_rng(0)


def held(name: str, frac: float) -> bool:
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def load(b) -> np.ndarray:
    x, sr = sf.read(b if not isinstance(b, bytes) else io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x


def write(p: Path, x: np.ndarray) -> None:
    sf.write(p, np.clip(x, -1, 1), SR, subtype="PCM_16")


def reset(d: Path) -> Path:
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def main() -> None:
    o = {k: reset(OWW / k) for k in ("positive_train", "positive_test", "negative_train", "negative_test")}
    e = {k: reset(EV / k) for k in ("pos_api", "pos_real", "pos_noisy", "conf_api", "conf_hn", "conf_real",
                                     "speech_real", "speech_yt", "noise")}
    reset(BG)
    n: dict[str, int] = {}

    def add(key, dst: Path, name: str, x: np.ndarray) -> None:
        write(dst / name, x)
        n[key] = n.get(key, 0) + 1

    # ── akylai.com нарезка ──
    for p in (TTS / "positive_train").glob("*.wav"):
        shutil.copy(p, o["positive_train"] / p.name); n["pos_train_api"] = n.get("pos_train_api", 0) + 1
    for p in (TTS / "positive_test").glob("*.wav"):
        shutil.copy(p, o["positive_test"] / p.name); shutil.copy(p, e["pos_api"] / p.name)
    for p in (TTS / "confusable_train").glob("*.wav"):
        for k in range(CONF_DUP):
            shutil.copy(p, o["negative_train"] / f"c{k}_{p.name}")
    for p in (TTS / "generic_train").glob("*.wav"):
        shutil.copy(p, o["negative_train"] / p.name)
    for p in (TTS / "confusable_test").glob("*.wav"):
        shutil.copy(p, o["negative_test"] / p.name); shutil.copy(p, e["conf_api"] / p.name)

    # ── hard_negatives.parquet от руководителя (1094 TTS-двойника, свои train/test) ──
    # слова из нашего HOLDOUT в обучение не пускаем (иначе тест двойников станет нечестным)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from words import CONFUSABLES_HOLDOUT
    hold = {w.lower() for w in CONFUSABLES_HOLDOUT}
    if HN.exists():
        t = pq.read_table(HN, columns=["audio", "word", "split"]).to_pydict()
        for k, (au, w, sp) in enumerate(zip(t["audio"], t["word"], t["split"])):
            x, name = load(au["bytes"]), f"hn_{k:05d}.wav"
            if sp == "train" and (w or "").lower() not in hold:
                for j in range(CONF_DUP):
                    add("neg_hard_negatives", o["negative_train"], f"h{j}_" + name, x)
            else:
                add("test_conf_hn", e["conf_hn"], name, x)
                write(o["negative_test"] / name, x)

    if TTS_HN.exists():
        t = pq.read_table(TTS_HN, columns=["audio", "word"]).to_pydict()
        for k, (au, w) in enumerate(zip(t["audio"], t["word"])):
            x, name = load(au["bytes"]), f"thn_{k:05d}.wav"
            if (w or "").lower() not in hold:
                for j in range(CONF_DUP):
                    add("neg_tts_hard_negatives", o["negative_train"], f"t{j}_" + name, x)
            else:
                add("test_conf_hn", e["conf_hn"], name, x)
                write(o["negative_test"] / name, x)

    # ── обычная речь с YouTube: целые ролики уходят либо в обучение, либо в тест ──
    if YT.exists():
        pf = pq.ParquetFile(YT)
        k = 0
        for b in pf.iter_batches(batch_size=500, columns=["audio", "source_video"]):
            d = b.to_pydict()
            for au, sv in zip(d["audio"], d["source_video"]):
                x, name = load(au["bytes"]), f"yt_{k:05d}.wav"
                k += 1
                if held(sv or "", YT_TEST):
                    add("test_speech_yt", e["speech_yt"], name, x)
                    write(o["negative_test"] / name, x)
                else:
                    add("neg_youtube", o["negative_train"], name, x)

    # ── датасет команды ──
    verdict = {}
    for line in open(AUDIT, encoding="utf-8"):
        r = json.loads(line)
        verdict[(r["shard"], r["row"])] = r["verdict"]
    rows = json.loads(INDEX.read_text())
    by_shard: dict[str, list] = {}
    for f, i, g in rows:
        by_shard.setdefault(f, []).append((i, g))
    for f, items in sorted(by_shard.items()):
        sh = Path(f).name
        col = pq.read_table(f, columns=["audio"]).column("audio")
        for i, g in items:
            name = f"{Path(f).stem[-14:-9]}_{i:05d}.wav"
            if g == "tts_pos":
                v = verdict.get((sh, i))
                if v == "ok":
                    add("pos_train_ds_ok", o["positive_train"], "ds_" + name, load(col[i].as_py()["bytes"]))
                elif v == "confuser":       # «Аккулай» и т.п. — жёсткий негатив
                    add("neg_ds_akkulai", o["negative_train"], "akk_" + name, load(col[i].as_py()["bytes"]))
                continue                    # unclear / не проверено — не берём
            x = load(col[i].as_py()["bytes"])
            if g == "tts_conf":
                add("neg_ds_conf", o["negative_train"], "dsc_" + name, x)
                continue
            test = held(name, REAL_TEST)
            if g == "real_pos":
                if test:
                    add("test_real_pos", e["pos_real"], name, x); write(o["positive_test"] / name, x)
                else:
                    add("pos_train_real", o["positive_train"], "real_" + name, x)
            elif g == "real_conf":
                if test:
                    add("test_real_conf", e["conf_real"], name, x); write(o["negative_test"] / name, x)
                else:
                    for k in range(CONF_DUP):
                        add("neg_real_conf", o["negative_train"], f"rc{k}_" + name, x)
            else:   # real_speech
                if test:
                    add("test_real_speech", e["speech_real"], name, x)
                else:
                    add("neg_real_speech", o["negative_train"], "sp_" + name, x)
                    if len(x) >= SR:
                        write(BG / ("sp_" + name), x)
        print(f"  {sh}: {len(items)}", flush=True)
        del col

    # ── MUSAN ──
    noise_test_files = []
    for kind in ("noise", "music"):
        for p in sorted((MUSAN / kind).rglob("*.wav")):
            if held(p.name, 0.2):
                noise_test_files.append(p)
                continue
            x = load(str(p))
            for k in range(min(3, len(x) // (10 * SR))):          # фоны по 10 с
                a = int(rng.integers(0, len(x) - 10 * SR + 1))
                write(BG / f"mu_{p.stem}_{k}.wav", x[a:a + 10 * SR])
            for k in range(min(2, len(x) // (3 * SR))):           # негативы по 3 с
                a = int(rng.integers(0, len(x) - 3 * SR + 1))
                add("neg_musan", o["negative_train"], f"mu_{p.stem}_{k}.wav", x[a:a + 3 * SR])
    noise_chunks = []
    for p in noise_test_files:
        x = load(str(p))
        for k in range(min(3, len(x) // (10 * SR))):
            a = int(rng.integers(0, len(x) - 10 * SR + 1))
            seg = x[a:a + 10 * SR]
            add("test_noise", e["noise"], f"{p.stem}_{k}.wav", seg)
            noise_chunks.append(seg)
    # позитивы теста в шуме
    for p in sorted(list(e["pos_api"].glob("*.wav")) + list(e["pos_real"].glob("*.wav"))):
        s = load(str(p))
        nz = noise_chunks[int(rng.integers(len(noise_chunks)))]
        a = int(rng.integers(0, len(nz) - len(s))) if len(nz) > len(s) else 0
        nz = nz[a:a + len(s)]
        nz = np.pad(nz, (0, len(s) - len(nz)))
        snr = rng.uniform(0, 10)
        ps, pn = (s ** 2).mean() + 1e-9, (nz ** 2).mean() + 1e-9
        mix = s + nz * np.sqrt(ps / (pn * 10 ** (snr / 10)))
        mix = mix / max(1e-6, np.abs(mix).max()) * rng.uniform(0.3, 0.9)
        add("test_pos_noisy", e["pos_noisy"], p.name, mix)

    print("\n", json.dumps(n, indent=1, ensure_ascii=False))
    for d in list(o.values()) + list(e.values()) + [BG]:
        print(f"  {d}: {len(list(d.glob('*.wav')))}")


if __name__ == "__main__":
    main()

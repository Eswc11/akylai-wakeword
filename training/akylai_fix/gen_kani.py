"""Раунд 5: новые голоса из KaniTTS Kyrgyz (nineninesix/kani-tts-400m-ky, спикеры syimyk/elina).
Позитивы — «Акылай» (одно слово / короткая фраза, слово в конце), негативы — двойники из words.py.
Пишет 16 кГц int16 wav, тишина по краям срезана, длиннее 2 с -> хвост 2 с (генератор аугментации
берёт клип с начала и паддит слева). Можно перезапускать: готовые файлы пропускаются.

    python gen_kani.py OUT_DIR [--pos-per 70 --neg-per 3]       # Colab
"""
import argparse
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from words import CONFUSABLES_TRAIN  # noqa: E402

POS = ["Акылай", "Акылай!", "Акылай?", "Акылай.", "Эй, Акылай", "Салам, Акылай", "Слушай, Акылай"]
SR = 16000
MAXLEN = 2 * SR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pos-per", type=int, default=70, help="сэмплов на (текст, спикер)")
    ap.add_argument("--neg-per", type=int, default=3)
    a = ap.parse_args()
    import librosa
    from kani_tts import KaniTTS

    m = KaniTTS("nineninesix/kani-tts-400m-ky", suppress_logs=True, show_info=False)
    spk = list(getattr(m, "speaker_list", None) or ["syimyk", "elina"])
    print("speakers:", spk, "sr:", m.sample_rate, flush=True)
    jobs = [("pos", t, s, k) for t in POS for s in spk for k in range(a.pos_per)]
    jobs += [("neg", t, s, k) for t in CONFUSABLES_TRAIN for s in spk for k in range(a.neg_per)]
    random.Random(0).shuffle(jobs)
    out = Path(a.out)
    for d in ("pos", "neg"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t0, done, bad = time.time(), 0, 0
    for i, (kind, text, s, k) in enumerate(jobs):
        name = f"kani_{s}_{zlib.crc32(text.encode()) % 10**8:08d}_{k:03d}.wav"
        p = out / kind / name
        if p.exists():
            continue
        try:
            audio, _ = m(text, speaker_id=s)
        except Exception as e:  # noqa: BLE001
            print("ERR", text, s, e, flush=True); bad += 1; continue
        x = np.asarray(audio, dtype=np.float32).ravel()
        x = librosa.resample(x, orig_sr=m.sample_rate, target_sr=SR)
        x, _ = librosa.effects.trim(x, top_db=35)
        dur = len(x) / SR
        if dur < 0.35 or dur > (4.0 if kind == "pos" else 6.0):   # пусто / галлюцинация
            bad += 1; continue
        if kind == "pos" and len(x) > MAXLEN:
            x = x[-MAXLEN:]
        x = x / max(1e-4, np.abs(x).max()) * 0.9
        sf.write(p, (x * 32767).astype(np.int16), SR, subtype="PCM_16")
        done += 1
        if done % 20 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{len(jobs)} ok={done} bad={bad} {el / done:.2f}s/clip", flush=True)
    print("DONE ok", done, "bad", bad, flush=True)


if __name__ == "__main__":
    main()

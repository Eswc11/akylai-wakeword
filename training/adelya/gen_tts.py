"""Синтез клипов для «Аделя»: несколько TTS-движков + ASR-арбитраж меток.

Движки (голос выбирается случайно на каждый клип):
  * piper — 19 голосов ru/kk/uk (D:/adelya_oww/data/piper/*.onnx), быстро, CPU.
            Параметры length/noise рандомизируются -> разный темп и тембр.
  * kani  — KaniTTS-2 (TTS компании) с клонированием 39 голосов nineninesix/platform_voices.
            Медленно (~5 с/клип на GTX 1060) и часто «болтает», поэтому опционально.

ASR-арбитраж (nineninesix/kyrgyz-whisper-small):
  * позитив сохраняем, только если ASR услышал «аделя»/«адэля»;
  * двойник/обычную фразу ВЫБРАСЫВАЕМ, если ASR услышал «аделя» (иначе шум в метках).

Разбиение по голосам: TEST_VOICES не используются для train-позитивов -> честный recall.

    python training/adelya/gen_tts.py --n_pos 100 --n_conf 200 --n_generic 50            # пробный
    python training/adelya/gen_tts.py --engines piper kani --n_pos 8000 ...                # полный
Повторный запуск ДОПИСЫВАЕТ клипы до нужного числа (можно прерывать).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from texts import (CONFUSABLES_HOLDOUT, CONFUSABLES_TRAIN, GENERIC_TEXTS,  # noqa: E402
                   POSITIVE_TEXTS)

WORK = Path(r"D:/adelya_oww")
PIPER_DIR = WORK / "data" / "piper"
VOICES_PARQUET = WORK / "data" / "platform_voices" / "voices.parquet"
OUT = WORK / "tts"
SR = 16000
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Голоса только для теста (не звучат в train-позитивах).
TEST_VOICES = {"piper:ru_RU-ruslan-medium", "piper:kk_KZ-raya-x_low", "piper:uk_UA-tetiana-high",
               "piper:kk_KZ-issai-high#5",
               "kani:alice_brazil_f", "kani:james_ny_m", "kani:noor_amsterdam_f", "kani:diego_mexico_city_m"}

UK_MAP = str.maketrans({"э": "е", "Э": "Е", "ы": "и", "Ы": "И", "ң": "н", "Ң": "Н",
                        "ө": "о", "Ө": "О", "ү": "у", "Ү": "У", "ё": "йо", "Ё": "Йо"})
POS_RE = re.compile(r"ад[еэ]л[ьъ]?я|ад[еэ]ля")


def norm(s: str) -> str:
    return re.sub(r"[^а-яёөүң ]", "", s.lower().replace("ё", "е"))


# ── ASR ──────────────────────────────────────────────────────────────────────────
class ASR:
    def __init__(self, name: str = "nineninesix/kyrgyz-whisper-small"):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.p = WhisperProcessor.from_pretrained(name)
        self.m = WhisperForConditionalGeneration.from_pretrained(name).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, x16k: np.ndarray) -> str:
        f = self.p(x16k, sampling_rate=SR, return_tensors="pt").input_features.to(DEVICE)
        return self.p.batch_decode(self.m.generate(f, max_new_tokens=40), skip_special_tokens=True)[0]


# ── движки ───────────────────────────────────────────────────────────────────────
class Piper:
    def __init__(self):
        from piper import PiperVoice
        self.voices = {}
        for p in sorted(PIPER_DIR.glob("*.onnx")):
            v = PiperVoice.load(str(p))
            n = v.config.num_speakers
            for sid in range(n):
                key = f"piper:{p.stem}" + (f"#{sid}" if n > 1 else "")
                self.voices[key] = (v, sid if n > 1 else None)

    def synth(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        from piper import SynthesisConfig
        v, sid = self.voices[voice]
        if voice.startswith("piper:uk_UA"):
            # укр. espeak читает «э/ы» как названия букв («а-дэ-е-эль-я»), а ukrainian_tts
            # (буквенная модель) не знает заглавных и кырг. букв -> приводим к укр. алфавиту
            text = text.translate(UK_MAP)
            if "ukrainian_tts" in voice:
                text = text.lower()
        cfg = SynthesisConfig(speaker_id=sid, length_scale=float(np.random.uniform(0.8, 1.35)),
                              noise_scale=float(np.random.uniform(0.4, 1.0)),
                              noise_w_scale=float(np.random.uniform(0.5, 1.2)))
        a = np.concatenate([c.audio_float_array for c in v.synthesize(text, syn_config=cfg)])
        return a, v.config.sample_rate


class Kani:
    def __init__(self):
        import pyarrow.parquet as pq
        from kani_tts import KaniTTS, SpeakerEmbedder
        cache = WORK / "voices_emb.pt"
        if cache.exists():
            self.embs = torch.load(cache)
        else:
            emb = SpeakerEmbedder(device=DEVICE)
            self.embs = {}
            tmp = WORK / "_ref.wav"
            for r in pq.read_table(VOICES_PARQUET).to_pylist():
                a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                sf.write(tmp, a.mean(axis=1)[: sr * 20], sr)
                self.embs[f"kani:{r['voice_name']}"] = emb.embed_audio_file(str(tmp)).cpu()
            torch.save(self.embs, cache)
            del emb
            torch.cuda.empty_cache()
        self.model = KaniTTS("nineninesix/kani-tts-2-pt", max_new_tokens=400, show_info=False)
        self.voices = dict.fromkeys(self.embs)

    def synth(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        a, _ = self.model(text, speaker_emb=self.embs[voice],
                          temperature=float(np.random.uniform(0.6, 0.9)))
        return np.asarray(a, dtype=np.float32).flatten(), self.model.sample_rate


# ── утилиты ──────────────────────────────────────────────────────────────────────
def to16k(a: np.ndarray, sr: int) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    if sr != SR:
        x = torchaudio.functional.resample(x, sr, SR)
    return x.numpy()


def trim(x: np.ndarray, thr_db: float = -35.0, pad: int = 1600) -> np.ndarray:
    fr = 160
    n = len(x) // fr
    if n == 0:
        return x
    rms = np.sqrt((x[: n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12)
    idx = np.flatnonzero(20 * np.log10(rms / rms.max()) > thr_db)
    return x[max(0, idx[0] * fr - pad): min(len(x), (idx[-1] + 1) * fr + pad)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["piper"], choices=["piper", "kani"])
    ap.add_argument("--n_pos", type=int, default=100, help="train-позитивов (test = 20%%)")
    ap.add_argument("--n_conf", type=int, default=200, help="train-двойников (test = 20%%)")
    ap.add_argument("--n_generic", type=int, default=50)
    ap.add_argument("--max_dur", type=float, default=2.5)
    ap.add_argument("--no_asr", action="store_true", help="без ASR-арбитража (не рекомендуется)")
    args = ap.parse_args()
    random.seed(SEED + os.getpid()); np.random.seed((SEED + os.getpid()) % 2**32)

    engines = {}
    if "piper" in args.engines:
        engines["piper"] = Piper()
    if "kani" in args.engines:
        engines["kani"] = Kani()
    all_voices = {v: e for e in engines.values() for v in e.voices}
    train_v = [v for v in all_voices if v not in TEST_VOICES]
    test_v = [v for v in all_voices if v in TEST_VOICES]
    print(f"voices: train {len(train_v)}, test {len(test_v)}")
    asr = None if args.no_asr else ASR()

    jobs = [
        ("positive_train", POSITIVE_TEXTS, train_v, args.n_pos, True),
        ("positive_test", POSITIVE_TEXTS, test_v, max(1, args.n_pos // 5), True),
        ("confusable_train", CONFUSABLES_TRAIN, train_v, args.n_conf, False),
        ("confusable_test", CONFUSABLES_HOLDOUT, test_v, max(1, args.n_conf // 5), False),
        ("generic_train", GENERIC_TEXTS, train_v, args.n_generic, False),
    ]
    meta = open(OUT / "meta.jsonl", "a", encoding="utf-8") if OUT.exists() else None
    if meta is None:
        OUT.mkdir(parents=True)
        meta = open(OUT / "meta.jsonl", "a", encoding="utf-8")
    for folder, texts, voices, n, is_pos in jobs:
        d = OUT / folder
        d.mkdir(parents=True, exist_ok=True)
        i = len(list(d.glob("*.wav")))
        tried = rejected = 0
        while i < n:
            text, voice = random.choice(texts), random.choice(voices)
            tried += 1
            try:
                a, sr = all_voices[voice].synth(text, voice)
            except Exception as e:  # noqa: BLE001 — TTS иногда не выдаёт спецтокены
                rejected += 1
                continue
            x = trim(to16k(a, sr))
            if not (0.3 * SR <= len(x) <= args.max_dur * SR):
                rejected += 1
                continue
            hyp = asr(x) if asr else ""
            heard = bool(POS_RE.search(norm(hyp)))
            if asr and heard != is_pos:
                rejected += 1
                continue
            peak = np.abs(x).max()
            x = x / peak * np.random.uniform(0.3, 0.95) if peak > 0 else x
            fn = d / f"{voice.split(':')[0]}_{i:06d}_{os.getpid()}.wav"
            sf.write(fn, x, SR, subtype="PCM_16")
            meta.write(json.dumps({"file": fn.name, "folder": folder, "text": text, "voice": voice,
                                   "asr": hyp}, ensure_ascii=False) + "\n")
            i += 1
            if i % 25 == 0:
                meta.flush()
                print(f"  {folder}: {i}/{n}  (отбраковано {rejected}/{tried})", flush=True)
        print(f"{folder}: {n} готово, отбраковано {rejected}/{tried}", flush=True)
    meta.close()


if __name__ == "__main__":
    main()

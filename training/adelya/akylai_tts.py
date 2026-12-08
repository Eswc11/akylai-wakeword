"""Синтез «Аделя» и двойников через API akylai.com (KaniTTS компании, родные ky/kk/ru голоса).

ЭКОНОМИЯ БЮДЖЕТА: расход считается целыми минутами С ОКРУГЛЕНИЕМ ВВЕРХ НА ЗАДАЧУ, т.е.
один клип «Аделя» (0.7 с) стоит целую минуту. Поэтому в один запрос кладём пачку из ~40 фраз
через паузы (~50 с аудио = 1 минута), а потом режем по тишине и подписываем ASR.

Ключ НЕ хранится в коде: создайте файл D:/adelya_oww/.akylai_key с одной строкой (ключом)
или задайте переменную окружения AKYLAI_API_KEY.

    python training/adelya/akylai_tts.py me                       # тариф и расход (бесплатно)
    python training/adelya/akylai_tts.py voices                   # список голосов -> voices_akylai.json
    python training/adelya/akylai_tts.py gen --minutes 20         # синтез пачками, не больше 20 минут
    python training/adelya/akylai_tts.py slice                    # нарезка + ASR-арбитраж -> tts/*
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Проект выбирается переменной окружения WW_PROJECT: adelya (по умолчанию) или akylai.
PROJECT = os.environ.get("WW_PROJECT", "adelya")
if PROJECT == "akylai":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "akylai_fix"))
    from words import (CONFUSABLES_HOLDOUT, CONFUSABLES_TRAIN, GENERIC_TEXTS,  # noqa: E402
                       POSITIVE_TEXTS, POS_RE as PROJECT_POS_RE)
    RAW = Path(r"D:/akylai_fix/akylai_raw")
    SLICE_OUT = Path(r"D:/akylai_fix/tts")
else:
    from texts import (CONFUSABLES_HOLDOUT, CONFUSABLES_TRAIN, GENERIC_TEXTS,  # noqa: E402
                       POSITIVE_TEXTS)
    PROJECT_POS_RE = None
    RAW = Path(r"D:/adelya_oww/akylai_raw")
    SLICE_OUT = None

WORK = Path(r"D:/adelya_oww")
VOICES_JSON = WORK / "voices_akylai.json"   # общий список голосов и разбиение train/test
BASE = "https://akylai.com/api/v1"
PHRASES_PER_BATCH = 40               # старый режим (давал ~15 с звука на задание)
FULL_MINUTE = os.environ.get("FULL_MINUTE", "1") == "1"
POS_PER_FULL = 17                    # «фраза, Акылай» ~2.5 с -> ~55 с
CONF_WORDS_FULL = 52               # >60 с звука = 2 мин тарифа, держим ~45 с
CTX_PER_FULL = 4                    # двойники: все слова поодиночке + 25 фраз-носителей
TEST_FRACTION = 0.25                 # доля голосов только для теста


def session() -> requests.Session:
    key = os.environ.get("AKYLAI_API_KEY")
    kf = WORK / ".akylai_key"
    if not key and kf.exists():
        key = kf.read_text(encoding="utf-8").strip()
    if not key:
        sys.exit("Нет ключа: создайте D:/adelya_oww/.akylai_key или задайте AKYLAI_API_KEY")
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {key}"
    return s


def call(s, method, path, **kw):
    while True:
        r = s.request(method, f"{BASE}{path}", timeout=120, **kw)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 5)))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
        return r


def wait(s, job, every=1.5):
    while job["status"] in ("queued", "processing"):
        time.sleep(every)
        job = call(s, "GET", f"/jobs/{job['id']}").json()
    if job["status"] != "succeeded":
        raise RuntimeError(job.get("error"))
    return job


def cmd_me(s):
    print(json.dumps(call(s, "GET", "/me").json(), ensure_ascii=False, indent=1))


def cmd_voices(s):
    vs = call(s, "GET", "/voices").json()
    vs = vs.get("voices", vs) if isinstance(vs, dict) else vs
    vs = [v for v in vs if v.get("available", True) and v.get("language") in ("ky", "kk", "ru")]
    rng = random.Random(0)
    ids = sorted(v["id"] for v in vs)
    rng.shuffle(ids)
    test = set(ids[: max(1, int(len(ids) * TEST_FRACTION))])
    for v in vs:
        v["split"] = "test" if v["id"] in test else "train"
    VOICES_JSON.write_text(json.dumps(vs, ensure_ascii=False, indent=1), encoding="utf-8")
    for v in sorted(vs, key=lambda v: (v["language"], v["split"])):
        print(f"{v['language']}  {v['gender']:7s} {v['split']:5s} {v['name']:20s} {v['id']}")
    print(f"всего {len(vs)} голосов -> {VOICES_JSON}")


def batch_text(kind: str, split: str, rng: random.Random) -> list[str]:
    if kind == "pos":
        pool = POSITIVE_TEXTS
    elif kind == "conf":
        pool = CONFUSABLES_HOLDOUT if split == "test" else CONFUSABLES_TRAIN
    else:
        pool = GENERIC_TEXTS
    # TTS (LLM-модель) выкидывает повторы, поэтому: фразы без повторов, а позитивы
    # перемежаем обычными фразами (их куски ASR-арбитр просто отбросит).
    punct = lambda t: t.rstrip(".!?") + rng.choice([".", "!", "?", "..."])  # noqa: E731
    if FULL_MINUTE:
        # Тариф округляет каждое задание до минуты -> набиваем ~50-60 с уникальным текстом.
        carriers = ["{}, бери кел", "Бүгүн {} менен сүйлөштүм", "Привет, {}", "{}, саат канча",
                    "Сен {} дегенди билесиңби", "Слушай, {}", "Кечээ {} үйгө келди"]
        if kind == "pos":
            combos = [f"{g}, {p}" if rng.random() < 0.5 else f"{p}, {g}"
                      for p in POSITIVE_TEXTS for g in GENERIC_TEXTS]
            return [punct(t) for t in rng.sample(combos, POS_PER_FULL)]
        if kind == "conf":
            words = rng.sample(pool, min(len(pool), CONF_WORDS_FULL))
            src = pool * (1 if len(pool) < 30 else 1)   # holdout короткий -> больше фраз-носителей
            ctx = list({rng.choice(carriers).format(w) for w in rng.sample(src, len(src) if len(pool) < 30 else CTX_PER_FULL)})
            out = [punct(t) for t in words + ctx]
            rng.shuffle(out)
            return out
    if kind == "pos":
        pos = [punct(rng.choice(pool)) for _ in range(PHRASES_PER_BATCH // 2)]
        gen = rng.sample(GENERIC_TEXTS, min(len(GENERIC_TEXTS), len(pos)))
        out = []
        for i, p in enumerate(pos):
            out.append(p)
            if i < len(gen):
                out.append(punct(gen[i]))
        return out
    return [punct(t) for t in rng.sample(pool, min(len(pool), PHRASES_PER_BATCH))]


def cmd_gen(s, minutes: int, mix: dict[str, float]):
    RAW.mkdir(parents=True, exist_ok=True)
    vs = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
    rng = random.Random(int(time.time()))
    used0 = call(s, "GET", "/me").json()["usage"]["audioMinutes"]
    print(f"бюджет до: {used0}")
    spent = 0
    kinds = list(mix)
    while spent < minutes:
        v = rng.choice(vs)
        kind = rng.choices(kinds, weights=[mix[k] for k in kinds])[0]
        if v["split"] == "test" and kind == "gen":
            continue
        phrases = batch_text(kind, v["split"], rng)
        # Паузы не нужны: режем по таймкодам слов Whisper. «...» ломает синтез (выкидывает слова).
        text = " ".join(phrases)   # SSML <break> часть голосов читает вслух -> без него
        body = {"text": text, "voiceId": v["id"]}
        job = call(s, "POST", "/tts", json=body, headers={"Idempotency-Key": str(uuid.uuid4())}).json()
        job = wait(s, job)
        name = f"{v['language']}_{v['split']}_{kind}_{job['id']}"
        with call(s, "GET", f"/tts/{job['id']}/audio", stream=True) as r, open(RAW / f"{name}.wav", "wb") as f:
            for ch in r.iter_content(1 << 16):
                f.write(ch)
        meta = {"voice": v["id"], "voice_name": v["name"], "lang": v["language"], "split": v["split"],
                "kind": kind, "phrases": phrases, "durationMs": job["result"]["durationMs"]}
        (RAW / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        spent += max(1, -(-job["result"]["durationMs"] // 60000))
        print(f"  {name}: {job['result']['durationMs'] / 1000:.1f} с, потрачено ~{spent}/{minutes} мин", flush=True)
    print(f"бюджет после: {call(s, 'GET', '/me').json()['usage']['audioMinutes']}")


def cmd_slice():
    """Режет пачки по паузам, каждый кусок подписывает ASR (тот же арбитраж, что в gen_tts.py)."""
    import torch
    import torchaudio
    from gen_tts import ASR, OUT, POS_RE, SR, norm, trim
    if PROJECT_POS_RE is not None:
        POS_RE, OUT = PROJECT_POS_RE, SLICE_OUT

    asr = ASR()
    stats = {}
    for wav in sorted(RAW.glob("*.wav")):
        meta = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
        done_flag = wav.with_suffix(".sliced")
        if done_flag.exists():
            continue
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = torchaudio.functional.resample(torch.from_numpy(x.mean(1)), sr, SR).numpy()
        # куски = отдельные слова по таймкодам Whisper (часть голосов читает слитно);
        # метку потом ставит повторная ASR-проверка самого куска
        from word_cut import words
        ws = words(asr, x)
        merged, i = [], 0
        while i < len(ws):   # Whisper часто пишет «акыл | ай» двумя словами -> склеиваем
            t, a, b = ws[i]
            if i + 1 < len(ws) and not POS_RE.search(norm(t)) \
                    and POS_RE.search(norm(t + " " + ws[i + 1][0])):
                t, b = t + " " + ws[i + 1][0], ws[i + 1][2]
                i += 1
            merged.append((t, a, b))
            i += 1
        segs = [(t, max(0, int((a - 0.1) * SR)), min(len(x), int((b + 0.15) * SR)))
                for t, a, b in merged]
        split, kind = meta["split"], meta["kind"]
        folder = {("pos", "train"): "positive_train", ("pos", "test"): "positive_test",
                  ("conf", "train"): "confusable_train", ("conf", "test"): "confusable_test",
                  ("gen", "train"): "generic_train"}[(kind, split)]
        d = OUT / folder
        d.mkdir(parents=True, exist_ok=True)
        ok = 0
        for k, (t, a, b) in enumerate(segs):
            seg = trim(x[a:b])
            if not (0.3 * SR <= len(seg) <= 2.5 * SR):
                continue
            # позитив: слово распознано как «Акылай» в контексте всей пачки
            # (изолированный кусок Whisper часто путает: "Aclai", "Акыл Иса");
            # негатив: «Акылай» нет ни в контексте, ни при повторной проверке куска
            in_ctx = bool(POS_RE.search(norm(t)))
            if kind == "pos":
                if not in_ctx:
                    continue
            elif in_ctx or (os.environ.get("RECHECK", "1") == "1" and POS_RE.search(norm(asr(seg)))):
                continue
            peak = np.abs(seg).max()
            seg = seg / peak * np.random.uniform(0.3, 0.95) if peak > 0 else seg
            sf.write(d / f"akylai_{wav.stem[-12:]}_{k:03d}.wav", seg, SR, subtype="PCM_16")
            ok += 1
        stats[folder] = stats.get(folder, 0) + ok
        print(f"  {wav.name}: {len(segs)} кусков, принято {ok}", flush=True)
        done_flag.touch()
    print("итого:", stats)


def split_on_silence(x: np.ndarray, sr: int = 16000, min_sil: float = 0.15, thr_db: float = -40):
    fr = 160
    n = len(x) // fr
    rms = np.sqrt((x[: n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12)
    voiced = 20 * np.log10(rms / rms.max()) > thr_db
    segs, start, sil = [], None, 0
    for i, v in enumerate(voiced):
        if v:
            if start is None:
                start = i
            sil = 0
        elif start is not None:
            sil += 1
            if sil * fr >= min_sil * sr:
                segs.append((start * fr, (i - sil + 1) * fr))
                start, sil = None, 0
    if start is not None:
        segs.append((start * fr, n * fr))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["me", "voices", "gen", "slice"])
    ap.add_argument("--minutes", type=int, default=10, help="лимит минут тарифа на этот запуск")
    ap.add_argument("--mix", default="pos:0.6,conf:0.35,gen:0.05", help="доли пачек по типам")
    a = ap.parse_args()
    if a.cmd == "slice":
        return cmd_slice()
    s = session()
    if a.cmd == "me":
        cmd_me(s)
    elif a.cmd == "voices":
        cmd_voices(s)
    else:
        mix = {k: float(v) for k, v in (p.split(":") for p in a.mix.split(","))}
        cmd_gen(s, a.minutes, mix)


if __name__ == "__main__":
    main()

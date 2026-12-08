"""Клонирование голосов Emolia в akylai.com + синтез «Акылай»/двойников этими голосами.

Схема как у cloned.parquet команды: референс (emolia_refs.py) -> POST /voices (ky) -> 2 пачки TTS
(позитивы + двойники, ~1 мин каждая) -> DELETE /voices/{id}. Нарезка той же функцией slice
(akylai_tts.py), сырьё в D:/akylai_fix/clone_raw, клипы в D:/akylai_fix/clone_tts/*.
Каждый 5-й спикер (по порядку в refs.csv) уходит в тест.

Ключ только из D:/adelya_oww/.akylai_key или AKYLAI_API_KEY.

    WW_PROJECT=akylai python akylai_clone.py gen --n 2          # проба
    WW_PROJECT=akylai python akylai_clone.py gen --n 40 --max-minutes 120
    WW_PROJECT=akylai python akylai_clone.py slice
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("WW_PROJECT", "akylai")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adelya"))
import akylai_tts as T  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
REFS = Path("D:/akylai_fix/emolia")
T.RAW = Path(os.environ.get("CLONE_RAW", "D:/akylai_fix/clone_raw"))
T.SLICE_OUT = Path("D:/akylai_fix/clone_tts")
DONE = T.RAW / "done.json"
T.CONF_WORDS_FULL = 42   # 52 давало >60 с = 2 мин


def usage(s):
    return T.call(s, "GET", "/me").json()["usage"]


def clone(s, ref: dict) -> str:
    p = REFS / "refs" / ref["file"]
    with open(p, "rb") as f:
        job = T.call(s, "POST", "/voices", files={"file": (p.name, f, "audio/mpeg")},
                     data={"name": f"ww_{ref['speaker']}"[:100], "gender": ref["gender"], "language": "ky",
                           "consent": "true"}).json()
    job = T.wait(s, job, every=2)
    return job["result"]["voice"]["id"]


def tts(s, voice_id, ref, split, kind, rng):
    phrases = T.batch_text(kind, split, rng)
    job = T.call(s, "POST", "/tts", json={"text": " ".join(phrases), "voiceId": voice_id},
                 headers={"Idempotency-Key": str(uuid.uuid4())}).json()
    job = T.wait(s, job)
    name = f"{ref['speaker']}_{split}_{kind}_{job['id'][-12:]}"
    with T.call(s, "GET", f"/tts/{job['id']}/audio", stream=True) as r, open(T.RAW / f"{name}.wav", "wb") as f:
        for ch in r.iter_content(1 << 16):
            f.write(ch)
    meta = {"voice": voice_id, "voice_name": ref["speaker"], "lang": "ky", "split": split, "kind": kind,
            "gender": ref["gender"], "ref_lang": ref["lang"], "phrases": phrases,
            "durationMs": job["result"]["durationMs"]}
    (T.RAW / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    mins = max(1, -(-job["result"]["durationMs"] // 60000))
    print(f"    {kind}: {job['result']['durationMs'] / 1000:.1f} с ({mins} мин)", flush=True)
    return mins


def cmd_gen(n: int, max_minutes: int, kinds: list[str]):
    T.RAW.mkdir(parents=True, exist_ok=True)
    s = T.session()
    refs = list(csv.DictReader(open(REFS / "refs.csv", encoding="utf-8")))
    done = json.loads(DONE.read_text()) if DONE.exists() else {}
    u0 = usage(s)
    print("до:", u0["audioMinutes"], "клоны:", u0["voiceClones"], flush=True)
    spent, made = 0, 0
    for i, ref in enumerate(refs):
        if made >= n or spent >= max_minutes:
            break
        if ref["speaker"] in done:
            continue
        split = "test" if i % 5 == 4 else "train"
        rng = random.Random(ref["speaker"])
        print(f"[{made + 1}/{n}] {ref['speaker']} {ref['gender']} {ref['lang']} -> {split}", flush=True)
        try:
            vid = clone(s, ref)
        except RuntimeError as e:
            print("  клон не удался:", e, flush=True)
            if "voice_limit_reached" in str(e) or "402" in str(e):
                break
            done[ref["speaker"]] = "clone_failed"
            DONE.write_text(json.dumps(done))
            continue
        try:
            for kind in kinds:
                spent += tts(s, vid, ref, split, kind, rng)
        finally:
            for _ in range(10):
                try:
                    T.call(s, "DELETE", f"/voices/{vid}")
                    break
                except RuntimeError as e:
                    if "409" not in str(e):
                        print("  удаление:", e)
                        break
                    time.sleep(3)
        done[ref["speaker"]] = split
        DONE.write_text(json.dumps(done))
        made += 1
        print(f"  потрачено ~{spent} мин; клоны: {usage(s)['voiceClones']}", flush=True)
    print("после:", usage(s), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "slice", "me"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max-minutes", type=int, default=10)
    ap.add_argument("--kinds", default="pos,conf")
    a = ap.parse_args()
    if a.cmd == "slice":
        return T.cmd_slice()
    if a.cmd == "me":
        return print(usage(T.session()))
    cmd_gen(a.n, a.max_minutes, a.kinds.split(","))


if __name__ == "__main__":
    main()

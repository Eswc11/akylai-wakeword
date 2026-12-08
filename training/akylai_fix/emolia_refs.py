"""Референсы голосов из laion/Emolia (стриминг tar.gz, целиком не качаем) для клонирования в akylai.com.

Берём по одному чистому клипу 10-25 с на спикера, пол из emotion_caption, пропускаем спикеров
из cloned.parquet команды. Шарды других языков/номеров, чтобы голоса были новыми.

    python emolia_refs.py --out D:/akylai_fix/emolia --per-shard 12 --shards FR-B000000_standard ...
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tarfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url

sys.stdout.reconfigure(encoding="utf-8")


def gender_of(caption: str) -> str | None:
    c = caption.lower()
    m = bool(re.search(r"\b(male|man|boy)\b", c))
    f = bool(re.search(r"\b(female|woman|girl)\b", c))
    return "male" if m and not f else "female" if f and not m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/akylai_fix/emolia")
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--per-shard", type=int, default=12)
    ap.add_argument("--min-dnsmos", type=float, default=3.3)
    ap.add_argument("--exclude", default="D:/PycharmProjects/AkylaiProject/cloned (1).parquet")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "refs").mkdir(parents=True, exist_ok=True)
    excl = set()
    if Path(a.exclude).exists():
        import pyarrow.parquet as pq
        excl = set(pq.read_table(a.exclude, columns=["speaker_id"]).column(0).to_pylist())
    meta_csv = out / "refs.csv"
    have = {}
    if meta_csv.exists():
        have = {r["speaker"]: r for r in csv.DictReader(open(meta_csv, encoding="utf-8"))}
    for shard in a.shards:
        url = hf_hub_url("laion/Emolia", f"{shard}.tar.gz", repo_type="dataset")
        r = requests.get(url, stream=True, timeout=120)
        r.raise_for_status()
        t = tarfile.open(fileobj=r.raw, mode="r|gz")
        got, pending = 0, {}
        for m in t:
            if not m.isfile():
                continue
            stem = Path(m.name).stem
            if m.name.endswith(".json"):
                j = json.loads(t.extractfile(m).read())
                spk = j["speaker"]
                g = gender_of(j.get("emotion_caption", ""))
                if (spk in excl or spk in have or g is None or not 10 <= j["duration"] <= 25
                        or j.get("dnsmos", 0) < a.min_dnsmos):
                    continue
                pending[stem] = (spk, g, j)
            elif m.name.endswith(".mp3") and stem in pending:
                spk, g, j = pending.pop(stem)
                if spk in have:
                    continue
                p = out / "refs" / f"{spk}.mp3"
                p.write_bytes(t.extractfile(m).read())
                have[spk] = {"speaker": spk, "gender": g, "lang": j["language"], "dur": j["duration"],
                             "dnsmos": j["dnsmos"], "file": p.name}
                got += 1
                print(f"{shard}: {spk} {g} {j['duration']:.1f}s", flush=True)
                if got >= a.per_shard:
                    break
        r.close()
        with open(meta_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["speaker", "gender", "lang", "dur", "dnsmos", "file"])
            w.writeheader()
            w.writerows(have.values())
    print("всего референсов:", len(have))


if __name__ == "__main__":
    main()

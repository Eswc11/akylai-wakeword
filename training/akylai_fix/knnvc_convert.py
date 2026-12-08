"""Конвертация голоса kNN-VC: клипы akylai.com («Акылай» и двойники) -> голоса дикторов Common Voice ky.

Цели: дикторы CV ky (train/other/dev, >= 20 клипов; test-сплит CV не трогаем, он в оценке speech_cv).
Каждый 6-й диктор -> тест (и источник для него берём из тестовых голосов akylai.com).
Выход: D:/akylai_fix/vc_tts/{positive,confusable}_{train,test}/<spk8>_<src>.wav (16 кГц).

    python knnvc_convert.py --pos 20 --conf 40
"""
from __future__ import annotations

import argparse
import io
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path("D:/akylai_fix")
KN = ROOT / "knnvc"
sys.path.insert(0, str(KN / "code"))
from hifigan.models import Generator as HiFiGAN  # noqa: E402
from hifigan.utils import AttrDict  # noqa: E402
from matcher import KNeighborsVC  # noqa: E402
from wavlm.WavLM import WavLM, WavLMConfig  # noqa: E402

import json  # noqa: E402


def load_model(dev="cuda"):
    h = AttrDict(json.loads((KN / "code/hifigan/config_v1_wavlm.json").read_text()))
    g = HiFiGAN(h).to(dev)
    g.load_state_dict(torch.load(KN / "weights/prematch_g_02500000.pt", map_location=dev, weights_only=False)["generator"])
    g.eval()
    g.remove_weight_norm()
    ck = torch.load(KN / "weights/WavLM-Large.pt", map_location=dev, weights_only=False)
    w = WavLM(WavLMConfig(ck["cfg"]))
    w.load_state_dict(ck["model"])
    w = w.to(dev).eval()
    return KNeighborsVC(w, g, h, dev)


def cv_speakers(min_clips=20, max_clips=60):
    rows = []
    for s in ["train", "other", "dev"]:
        d = pd.read_csv(ROOT / f"cv_ky/{s}.tsv", sep="\t", quoting=3, usecols=["client_id", "path", "gender"])
        d["split"] = s
        rows.append(d)
    d = pd.concat(rows)
    v = d.client_id.value_counts()
    keep = v[v >= min_clips].index
    d = d[d.client_id.isin(keep)]
    spk = {}
    for cid, g in d.groupby("client_id"):
        g = g.sample(min(len(g), max_clips), random_state=0)
        spk[cid] = list(zip(g.split, g.path))
    return spk


def read_cv(needed: dict[str, set[str]]):
    """needed: split -> {mp3 names}; возвращает name -> float32 16k."""
    out = {}
    for split, names in needed.items():
        with tarfile.open(ROOT / f"cv_ky/ky_{split}_0.tar") as t:
            for m in t:
                n = Path(m.name).name
                if n in names:
                    x, sr = torchaudio.load(io.BytesIO(t.extractfile(m).read()))
                    out[n] = torchaudio.functional.resample(x.mean(0), sr, 16000)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=20)
    ap.add_argument("--conf", type=int, default=40)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "vc_tts"))
    a = ap.parse_args()
    out = Path(a.out)
    spk = cv_speakers()
    ids = sorted(spk)
    random.Random(0).shuffle(ids)
    print("дикторов CV:", len(ids), flush=True)
    needed = {}
    for cid in ids:
        for s, p in spk[cid]:
            needed.setdefault(s, set()).add(p)
    audio = read_cv(needed)
    print("клипов CV прочитано:", len(audio), flush=True)
    src = {k: sorted((ROOT / "tts" / k).glob("*.wav"))
           for k in ["positive_train", "positive_test", "confusable_train", "confusable_test"]}
    vc = load_model()
    rng = random.Random(1)
    for i, cid in enumerate(ids):
        split = "test" if i % 6 == 5 else "train"
        tag = cid[:8]
        if (out / f"positive_{split}" / f".{tag}.done").exists():
            continue
        ref = [audio[p] for _, p in spk[cid] if p in audio]
        with torch.inference_mode():
            feats = []
            for r in ref:
                try:
                    feats.append(vc.get_features(r[None], vad_trigger_level=7).cpu())
                except Exception:   # VAD обрезал всё / слишком короткий клип
                    pass
            mset = torch.cat(feats, 0)
            for kind, n in [("positive", a.pos), ("confusable", a.conf)]:
                d = out / f"{kind}_{split}"
                d.mkdir(parents=True, exist_ok=True)
                for f in rng.sample(src[f"{kind}_{split}"], n):
                    q = vc.get_features(str(f))
                    try:
                        y = vc.match(q, mset, topk=a.topk).cpu().numpy()
                    except RuntimeError:   # клип < 0.4 с: loudness не считается
                        continue
                    pk = np.abs(y).max()
                    y = y / pk * rng.uniform(0.3, 0.95) if pk > 0 else y
                    sf.write(d / f"{tag}_{f.stem}.wav", y, 16000, subtype="PCM_16")
        (out / f"positive_{split}" / f".{tag}.done").touch()
        print(f"[{i + 1}/{len(ids)}] {tag} {split}: {len(ref)} реф. клипов, {mset.shape[0] / 50:.0f} с", flush=True)


if __name__ == "__main__":
    main()

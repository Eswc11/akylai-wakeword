"""Нарезка длинной TTS-записи на отдельные слова по таймкодам слов из Whisper.

Нужна, потому что часть голосов akylai.com читает фразы слитно (паузы не помогают,
а SSML <break> некоторые голоса произносят вслух).

words(asr, x) -> [(word, start_s, end_s)] для 16 кГц моно x любой длины
(режем на окна <= 28 с по паузам, внутри окна — таймкоды токенов Whisper).
"""
from __future__ import annotations

import numpy as np
import torch

SR = 16000


def _windows(x: np.ndarray, max_s: float = 28.0) -> list[tuple[int, int]]:
    """Окна <= max_s, границы — по самым тихим местам."""
    out, start, n = [], 0, len(x)
    fr = 160
    while n - start > max_s * SR:
        lo, hi = start + int(max_s * 0.6 * SR), start + int(max_s * SR)
        seg = x[lo:hi]
        k = len(seg) // fr
        rms = np.sqrt((seg[: k * fr].reshape(k, fr) ** 2).mean(1))
        cut = lo + int(np.argmin(np.convolve(rms, np.ones(10), "same"))) * fr
        out.append((start, cut))
        start = cut
    out.append((start, n))
    return out


@torch.no_grad()
def words(asr, x: np.ndarray) -> list[tuple[str, float, float]]:
    res = []
    for a, b in _windows(x):
        f = asr.p(x[a:b], sampling_rate=SR, return_tensors="pt").input_features.to(asr.m.device)
        out = asr.m.generate(f, return_token_timestamps=True, return_dict_in_generate=True,
                             max_new_tokens=220)
        ids = out["sequences"][0].tolist()
        ts = out["token_timestamps"][0].tolist()
        tok = asr.p.tokenizer
        cur, t0, t1 = "", None, None
        for i, (tid, t) in enumerate(zip(ids, ts)):
            if tid >= tok.eos_token_id:          # служебные токены
                continue
            piece = tok.decode([tid])
            if piece.startswith(" ") and cur:
                res.append((cur.strip(), a / SR + t0, a / SR + t1))
                cur, t0 = "", None
            if t0 is None:
                t0 = ts[i - 1] if i > 0 else t
            cur += piece
            t1 = t
        if cur.strip():
            res.append((cur.strip(), a / SR + t0, a / SR + t1))
    return res

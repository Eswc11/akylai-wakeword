"""Раунд 5: признаки для новых клипов обычным рецептом аугментации (как build_mined.py).

    python training/akylai_fix/build_extra.py SRC_DIR OUT_NAME [--rounds 3] [--tail]

  --tail  — оставить последние 2 с клипа (майнинг: пик в конце окна; генератор режет С НАЧАЛА).
Пишет D:/akylai_fix/oww/akylai_fix/<OUT_NAME>.npy
"""
import argparse
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adelya"))
import build_features as bf  # noqa: E402
af = bf.af
from openwakeword.utils import compute_features_from_generator  # noqa: E402

OWW = Path(r"D:/akylai_fix/oww/akylai_fix")
BG = Path(r"D:/akylai_fix/oww/backgrounds_wav")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out_name")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tail", action="store_true")
    a = ap.parse_args()
    np.random.seed(13); random.seed(13); torch.manual_seed(13)
    bgs = [str(p) for p in BG.glob("*.wav")]
    rirs = [str(p) for p in bf.RIR_DIR.glob("*.wav")]
    total_length = af.compute_total_length(OWW / "positive_test")
    src = Path(a.src)
    if a.tail:
        crop = Path(tempfile.mkdtemp(prefix="tail_", dir=str(src.parent)))
        for p in src.glob("*.wav"):
            x, sr = sf.read(p, dtype="int16")
            sf.write(crop / p.name, x[-total_length:], sr, subtype="PCM_16")
        src = crop
    files = sorted(str(p) for p in src.glob("*.wav")) * a.rounds
    random.shuffle(files)
    out = OWW / f"{a.out_name}.npy"
    print(f"{a.src}: clips={len(files) // a.rounds} x{a.rounds} -> {out}", flush=True)
    gen = af.device_augment_generator(files, total_length, bgs, rirs, batch_size=16)
    compute_features_from_generator(gen, n_total=len(files), clip_duration=total_length,
                                    output_file=str(out), device="cpu",
                                    ncpu=max(1, (os.cpu_count() or 2) // 4))
    print("saved", np.load(out, mmap_mode="r").shape)


if __name__ == "__main__":
    main()

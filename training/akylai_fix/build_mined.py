"""Признаки для жёстких негативов из mine_fleurs.py (обычный рецепт аугментации, ROUNDS прогонов).
Пишет oww/akylai_fix/negative_features_train_mined.npy (дописывается к негативам уже в Colab).

    python training/akylai_fix/build_mined.py      # venv_oww
"""
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adelya"))
import build_features as bf  # noqa: E402
af = bf.af
from openwakeword.utils import compute_features_from_generator  # noqa: E402

OWW = Path(r"D:/akylai_fix/oww/akylai_fix")
MINED = Path(r"D:/akylai_fix/oww/mined")
BG = Path(r"D:/akylai_fix/oww/backgrounds_wav")
ROUNDS = 3


def main() -> None:
    np.random.seed(11); random.seed(11); torch.manual_seed(11)
    bgs = [str(p) for p in BG.glob("*.wav")]
    rirs = [str(p) for p in bf.RIR_DIR.glob("*.wav")]
    total_length = af.compute_total_length(OWW / "positive_test")
    import soundfile as sf
    crop = MINED.parent / "mined_crop"                     # генератор режет С НАЧАЛА -> оставляем
    crop.mkdir(exist_ok=True)                              # последние total_length (там пик)
    for p in MINED.glob("*.wav"):
        x, sr = sf.read(p, dtype="int16")
        sf.write(crop / p.name, x[-total_length:], sr, subtype="PCM_16")
    files = sorted(str(p) for p in crop.glob("*.wav")) * ROUNDS
    random.shuffle(files)
    out = OWW / "negative_features_train_mined.npy"
    print(f"mined clips={len(files) // ROUNDS} x{ROUNDS}", flush=True)
    gen = af.device_augment_generator(files, total_length, bgs, rirs, batch_size=16)
    compute_features_from_generator(gen, n_total=len(files), clip_duration=total_length,
                                    output_file=str(out), device="cpu",
                                    ncpu=max(1, (os.cpu_count() or 2) // 4))
    print("saved", np.load(out, mmap_mode="r").shape)


if __name__ == "__main__":
    main()

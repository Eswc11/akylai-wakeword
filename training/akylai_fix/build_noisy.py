"""Доп. позитивы в сильном шуме: обычный рецепт брал фон при SNR 5..20 дБ, а в жизни (и в тесте
pos_noisy) бывает 0..10 дБ. Один проход positive_train с фоном ВСЕГДА и SNR 0..10 дБ
(фоны — только train-часть MUSAN + речь, тестовые 20% MUSAN сюда не попадают),
затем дописываем к positive_features_train.npy (оригинал -> *_clean.npy).

    python training/akylai_fix/build_noisy.py      # venv_oww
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
BG = Path(r"D:/akylai_fix/oww/backgrounds_wav")
SNR = (0.0, 10.0)


def main() -> None:
    np.random.seed(7); random.seed(7); torch.manual_seed(7)
    af.PARAMS.update(p_background=1.0, snr_db=SNR)
    bgs = [str(p) for p in BG.glob("*.wav")]
    rirs = [str(p) for p in bf.RIR_DIR.glob("*.wav")]
    total_length = af.compute_total_length(OWW / "positive_test")
    files = sorted(str(p) for p in (OWW / "positive_train").glob("*.wav"))
    random.shuffle(files)
    out = OWW / "positive_features_train_noisy.npy"
    print(f"bg={len(bgs)} rir={len(rirs)} clips={len(files)} snr={SNR}", flush=True)
    gen = af.device_augment_generator(files, total_length, bgs, rirs, batch_size=16)
    compute_features_from_generator(gen, n_total=len(files), clip_duration=total_length,
                                    output_file=str(out), device="cpu",
                                    ncpu=max(1, (os.cpu_count() or 2) // 4))
    noisy = np.load(out)
    main_f = OWW / "positive_features_train.npy"
    clean_f = OWW / "positive_features_train_clean.npy"
    if not clean_f.exists():
        main_f.rename(clean_f)
    clean = np.load(clean_f)
    np.save(main_f, np.concatenate([clean, noisy]))
    print("clean", clean.shape, "+ noisy", noisy.shape, "->", np.load(main_f, mmap_mode="r").shape)


if __name__ == "__main__":
    main()

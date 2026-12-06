"""Признаки openWakeWord (N,16,96) для «Аделя» с аугментацией.

Переиспользует рецепт из training/akylai/augment_features.py (Conservative:
окраска колонки -> RIR -> фон -> pitch), меняет только пути:
  * RIR   — 270 откликов комнат MIT (D:/adelya_oww/data/rirs_mit)
  * фон   — реальная речь из датасета Акылай (prepare_data.py)

Пишет те же файлы, что читает `train.py --train_model`, плюс confusable_features_test.npy
для отдельной метрики по двойникам-holdout.

    python training/adelya/build_features.py [--rounds 2] [--subset 64]
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "akylai"))
sys.path.insert(0, str(HERE.parent.parent))
import augment_features as af  # noqa: E402  (патчит trim_mmap под Windows при импорте)
from openwakeword.utils import compute_features_from_generator  # noqa: E402

WORK = Path(r"D:/adelya_oww")
OWW = WORK / "oww" / "adelya"
BACKGROUND_DIRS = [WORK / "oww" / "backgrounds_wav"]
RIR_DIR = WORK / "data" / "rirs_mit"
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=1,
                    help="сколько раз прогонять train-клипы (каждый раз своя аугментация)")
    ap.add_argument("--only", nargs="*", default=None, help="например: positive_train confusable_test")
    args = ap.parse_args()

    np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
    bgs = [str(p) for d in BACKGROUND_DIRS for p in Path(d).glob("*.wav")]
    rirs = [str(p) for p in RIR_DIR.glob("*.wav")]
    print(f"backgrounds: {len(bgs)}   RIRs: {len(rirs)}")
    total_length = af.compute_total_length(OWW / "positive_test")
    print(f"total_length: {total_length} ({total_length / 16000:.2f} s)")

    sets = [
        ("positive_train", "positive_features_train.npy", args.rounds),
        ("negative_train", "negative_features_train.npy", args.rounds),
        ("positive_test", "positive_features_test.npy", 1),
        ("negative_test", "negative_features_test.npy", 1),
        ("confusable_test", "confusable_features_test.npy", 1),
    ]
    if args.only:
        sets = [s for s in sets if s[0] in args.only]
    n_cpus = max(1, (os.cpu_count() or 2) // 2)

    for clip_dir, out_name, rounds in sets:
        files = sorted(str(p) for p in (OWW / clip_dir).glob("*.wav"))
        if args.subset:
            files = files[: args.subset]
        files = files * rounds
        random.shuffle(files)
        out_file = str(OWW / out_name)
        print(f"\n=== {clip_dir}: {len(files)} clips (x{rounds}) -> {out_name}")
        gen = af.device_augment_generator(files, total_length, bgs, rirs, batch_size=args.batch_size)
        compute_features_from_generator(gen, n_total=len(files), clip_duration=total_length,
                                        output_file=out_file, device="cpu", ncpu=n_cpus)
        print(f"  saved shape={np.load(out_file, mmap_mode='r').shape}")


if __name__ == "__main__":
    main()

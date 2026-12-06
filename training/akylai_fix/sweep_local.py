"""Локальный аналог colab_train.ipynb: перебор веса негативов с пулом речи ACAV100M + сравнение.

    python training/akylai_fix/sweep_local.py            # venv_oww, из корня репо
Готовые модели пропускаются. Итог: D:/akylai_fix/results/{*.onnx, *.log, compare.md}
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent.parent
W = Path(r"D:/akylai_fix")
FEAT = W / "oww" / "akylai_fix"
ACAV = W / "acav" / "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
VAL = Path(r"D:/adelya_oww/data/validation_set_features.npy")
RES = W / "results"
WEIGHTS = [int(x) for x in (sys.argv[1:] or ["10", "50", "200", "1000"])]


def main() -> None:
    RES.mkdir(exist_ok=True)
    base = yaml.safe_load(open(REPO / "training/akylai_fix/akylai_fix.yml", encoding="utf-8"))
    for w in WEIGHTS:
        name = f"akylai_fix_w{w}"
        if (RES / f"{name}.onnx").exists():
            print("уже есть", name, flush=True)
            continue
        out = W / "sweep" / name
        feat = out / name
        feat.mkdir(parents=True, exist_ok=True)
        for f in FEAT.glob("*.npy"):          # жёсткие ссылки: без копирования гигабайт
            if not (feat / f.name).exists():
                os.link(f, feat / f.name)
        cfg = dict(base)
        cfg.update(model_name=name, output_dir=str(out), false_positive_validation_data_path=str(VAL),
                   feature_data_files={"ACAV100M_sample": str(ACAV)},
                   batch_n_per_class={"ACAV100M_sample": 1024, "adversarial_negative": 50, "positive": 50},
                   max_negative_weight=w, target_false_positives_per_hour=1000000)
        yml = out / "cfg.yml"
        yaml.safe_dump(cfg, open(yml, "w", encoding="utf-8"), allow_unicode=True)
        print("=== обучение", name, flush=True)
        with open(out / "train.log", "w", encoding="utf-8") as lf:
            subprocess.run([sys.executable, "openwakeword/train.py", "--training_config", str(yml), "--train_model"],
                           cwd=REPO, stdout=lf, stderr=subprocess.STDOUT)
        onnx = out / f"{name}.onnx"
        if onnx.exists():
            shutil.copy(onnx, RES / onnx.name)
            shutil.copy(out / "train.log", RES / f"{name}.log")
            print("  готово:", RES / onnx.name, flush=True)
        else:
            print("  !! нет onnx, хвост лога:\n", (out / "train.log").read_text(encoding="utf-8", errors="replace")[-2000:])

    models = [str(REPO / "training/akylai/models/akylai_real.onnx")] + \
        [str(p) for p in sorted(RES.glob("akylai_fix_w*.onnx"), key=lambda p: int(p.stem.split("_w")[1]))]
    r = subprocess.run([sys.executable, "training/akylai_fix/compare.py", "--models", *models],
                       cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    (RES / "compare.md").write_text(r.stdout, encoding="utf-8")
    print(r.stdout[-6000:], r.stderr[-2000:])


if __name__ == "__main__":
    main()

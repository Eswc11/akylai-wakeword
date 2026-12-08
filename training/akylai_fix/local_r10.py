"""Раунд 10 локально (GPU дома) — тот же рецепт, что colab_r10.py, но пути на D:.

Нужен venv с CUDA-torch и зависимостями openwakeword (D:/adelya_oww/venv_tts).
    python local_r10.py --name akylai_r10vc_w1010 --nv vc
    python local_r10.py --name akylai_r10_w1010 --nv vc,clone
Модель -> D:/akylai_fix/results/<name>.onnx
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wf
import yaml

REPO = Path(__file__).resolve().parents[2]
D = Path("D:/akylai_fix")
F = D / "oww/akylai_fix"
WORK = D / "local_train"
RES = D / "results"
ACAV = Path(os.environ.get("ACAV", D / "acav_feats/openwakeword_features_ACAV100M_2000_hrs_16bit.npy"))
VAL = Path("D:/adelya_oww/data/validation_set_features.npy")


def base():
    b = WORK / "base"
    if not (b / "negative_features_train.npy").exists():
        b.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(D / "colab/akylai_upload.zip") as z:
            for n in ["positive_features_train", "negative_features_train",
                      "positive_features_test", "negative_features_test"]:
                with z.open(f"data/{n}.npy") as s, open(b / f"{n}.npy", "wb") as t:
                    shutil.copyfileobj(s, t)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--nv", default="vc", help="новые голоса: vc, clone или vc,clone")
    ap.add_argument("--nv-pos", type=int, default=1)
    ap.add_argument("--nv-neg", type=int, default=1)
    ap.add_argument("--w", type=int, default=10)
    ap.add_argument("--layer", type=int, default=64)
    ap.add_argument("--steps", type=int, default=0, help="0 = как в конфиге")
    a = ap.parse_args()
    L = lambda p: np.load(p).astype(np.float32)  # noqa: E731
    up = base()
    noisy = np.concatenate([L(D / f"colab/noisy/noisy_part{i}.npy") for i in range(4)])
    cl_pos, cl_neg = L(F / "positive_features_train_cloned.npy"), L(F / "negative_features_train_cloned.npy")
    kinds = a.nv.split(",")
    nv_pos = np.concatenate([L(F / f"positive_features_train_{k}.npy") for k in kinds])
    nv_neg = np.concatenate([L(F / f"negative_features_train_{k}.npy") for k in kinds])
    mined, mined_cv = L(F / "negative_features_train_mined.npy"), L(F / "negative_features_train_mined_cv.npy")
    # те же доли, что в colab_r10 с REAL/YT/DEV = 0, MINED_CV = 4, CL = 1
    pos = np.concatenate([nv_pos] * a.nv_pos + [cl_pos, L(up / "positive_features_train.npy"), noisy, noisy])
    neg = np.concatenate([L(up / "negative_features_train.npy")] + [mined] * 4 + [mined_cv] * 4 + [cl_neg]
                         + [nv_neg] * a.nv_neg)
    print("new voices", nv_pos.shape, nv_neg.shape, "pos", pos.shape, "neg", neg.shape, flush=True)

    out = WORK / a.name
    feat = out / a.name
    (feat / "positive_test").mkdir(parents=True, exist_ok=True)
    for i in range(20):   # train.py берёт длину клипа из wav: 20000 -> total_length 32000 (2 с)
        wf.write(str(feat / "positive_test" / f"dummy_{i}.wav"), 16000, np.zeros(20000, np.int16))
    np.save(feat / "positive_features_train.npy", pos)
    np.save(feat / "negative_features_train.npy", neg)
    for f in ("positive_features_test.npy", "negative_features_test.npy"):
        shutil.copy(up / f, feat / f)
    cfg = yaml.safe_load(open(REPO / "training/akylai_fix/akylai_fix.yml", encoding="utf-8"))
    cfg.update(model_name=a.name, output_dir=str(out), false_positive_validation_data_path=str(VAL),
               feature_data_files={"ACAV100M_sample": str(ACAV)},
               batch_n_per_class={"ACAV100M_sample": 1024, "adversarial_negative": 50, "positive": 50},
               max_negative_weight=a.w, layer_size=a.layer, target_false_positives_per_hour=1000000)
    if a.steps:
        cfg["steps"] = a.steps
    yml = out / "cfg.yml"
    yaml.safe_dump(cfg, open(yml, "w", encoding="utf-8"), allow_unicode=True)
    # копия train.py с экспортом ONNX без dynamo (torch>=2.6 иначе пишет внешний .data)
    tp = WORK / "train_local.py"
    src = (REPO / "openwakeword/train.py").read_text(encoding="utf-8")
    tp.write_text(src.replace("opset_version=13)", "opset_version=13, dynamo=False)").replace(
        "batch_size=len(X_val_fp_labels)", "batch_size=8192"), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    print("=== обучение", a.name, flush=True)
    with open(out / "train.log", "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(tp), "--training_config", str(yml), "--train_model"],
                       cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
    onnx = out / f"{a.name}.onnx"
    if onnx.exists():
        shutil.copy(onnx, RES / onnx.name)
        shutil.copy(out / "train.log", RES / f"{a.name}.log")
        print("сохранено:", RES / onnx.name, flush=True)
    else:
        print("!! нет onnx; хвост лога:\n", (out / "train.log").read_text(encoding="utf-8")[-2000:])


if __name__ == "__main__":
    main()

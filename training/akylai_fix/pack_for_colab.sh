#!/usr/bin/env bash
# Упаковка для Colab: наши скрипты + готовые признаки + тестовые группы -> один zip.
# Загрузите D:/akylai_fix/colab/akylai_upload.zip на Google Drive в папку MyDrive/akylai_fix/
#   bash training/akylai_fix/pack_for_colab.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT=/d/akylai_fix/colab
STAGE=$OUT/stage
rm -rf "$STAGE"; mkdir -p "$STAGE/scripts/training" "$STAGE/data"
cp -r "$REPO/training/akylai_fix" "$STAGE/scripts/training/"
mkdir -p "$STAGE/scripts/training/adelya"
cp "$REPO/training/adelya/"{build_features.py,eval_adelya.py} "$STAGE/scripts/training/adelya/"
cp /d/akylai_fix/oww/akylai_fix/*.npy "$STAGE/data/"
cp -r /d/akylai_fix/eval "$STAGE/data/eval"
rm -f "$OUT/akylai_upload.zip"
( cd "$STAGE" && /d/adelya_oww/venv_oww/Scripts/python.exe -c "import shutil; shutil.make_archive('../akylai_upload', 'zip', '.')" )
rm -rf "$STAGE"
ls -la "$OUT/akylai_upload.zip"

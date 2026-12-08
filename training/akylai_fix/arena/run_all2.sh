#!/bin/bash
# per-tag cache dir: the score cache key does not include OWW_MODELS
R=D:/akylai_fix/results
TEAM=D:/PycharmProjects/AkylaiProject/openww-AkylAi/training/akylai/models/akylai_real.onnx
run(){ tag=$1; shift; echo "=== $tag $(date)"; OWW_MODELS="$1" OMP_NUM_THREADS=2 /d/adelya_oww/venv_oww/Scripts/python -m wake_bench.bench --evalset ../evalset --neg ../evalset/podcast --detector oww_det:factory --cache-dir cache_$tag --tag $tag 2>&1 | grep -v Warn | grep -E "wrote|Error|rror|recall|FP" | tail -8; echo "=== $tag done $(date)"; }
if [ "$1" = A ]; then
  run team "$TEAM"
  run r3r4r10 "$R/akylai_r3_w1010.onnx;$R/akylai_r4_w1010.onnx;$R/akylai_r10_w1010.onnx"
else
  run final "$R/akylai_final.onnx"
  run r3r4r10vc "$R/akylai_r3_w1010.onnx;$R/akylai_r4_w1010.onnx;$R/akylai_r10vc_w1010.onnx"
fi

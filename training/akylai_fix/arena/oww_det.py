"""Детектор openWakeWord для Арены: --detector oww_det:factory

Модели — через переменную OWW_MODELS (пути через ';'); несколько моделей усредняются (ансамбль).
Каждое окно Арены (1.5 с) дополняется тишиной слева до 2.0 с — ровно формат обучения
openWakeWord (слово в конце 2-секундного клипа) — и даёт один скор по последним 16 эмбеддингам.
"""
import os

import numpy as np
import onnxruntime as ort
from openwakeword.utils import AudioFeatures

CLIP = 32000  # 2.0 с @ 16 кГц


def factory():
    paths = [p for p in os.environ["OWW_MODELS"].split(";") if p]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = [ort.InferenceSession(p, opts, providers=["CPUExecutionProvider"]) for p in paths]
    names = [(s.get_inputs()[0].name, s.get_inputs()[0].shape[0]) for s in sess]
    feats = AudioFeatures(inference_framework="onnx", ncpu=int(os.environ.get("OWW_NCPU", "4")))

    def run(s, name, bs, e):
        if bs == 1:
            return np.array([s.run(None, {name: e[i:i + 1]})[0].reshape(-1)[0] for i in range(len(e))])
        return s.run(None, {name: e})[0].reshape(-1)

    def detect(windows, sr):
        assert sr == 16000, sr
        w = np.asarray(windows, np.float32)
        if w.shape[1] < CLIP:
            w = np.concatenate([np.zeros((len(w), CLIP - w.shape[1]), np.float32), w], axis=1)
        else:
            w = w[:, -CLIP:]
        # лёгкий детерминированный шум: точные нули в пакетной мел-спектрограмме дают артефакты
        w = w + np.random.default_rng(len(w)).normal(0, 3e-4, w.shape).astype(np.float32)
        x = (np.clip(w, -1, 1) * 32767).astype(np.int16)
        e = feats.embed_clips(x, batch_size=64, ncpu=int(os.environ.get("OWW_NCPU", "4")))[:, -16:, :].astype(np.float32)
        return np.mean([run(s, n, bs, e) for s, (n, bs) in zip(sess, names)], axis=0)

    return detect

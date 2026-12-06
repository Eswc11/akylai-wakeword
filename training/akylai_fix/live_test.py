"""Живая проверка с микрофона: akylai_final и модель команды слушают одновременно.

Каждую строку печатает при срабатывании (скор >= порога, пауза 1.5 с между срабатываниями одной модели),
плюс живая полоска скоров. Ctrl+C — выход и итог: сколько раз сработала каждая модель.

    python training/akylai_fix/live_test.py                    # микрофон по умолчанию
    python training/akylai_fix/live_test.py --list             # список микрофонов
    python training/akylai_fix/live_test.py --device 2         # выбрать микрофон по номеру
    python training/akylai_fix/live_test.py --wav file.wav     # прогнать файл вместо микрофона
    python training/akylai_fix/live_test.py --save live_mic     # сохранять 2.5 с звука при срабатывании

Работает на Windows, macOS и Linux. Скрипт лежит в training/akylai_fix/ репозитория команды
openww-AkylAi: оттуда берётся openwakeword и модель команды training/akylai/models/akylai_real.onnx.
Нашу модель ищет рядом со скриптом (akylai_final.onnx), в models/ или берёт путь из --ours.
"""
from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from openwakeword.model import Model  # noqa: E402

SR, CH = 16000, 1280
HERE = Path(__file__).resolve().parent
OURS_CANDIDATES = [HERE / "akylai_final.onnx", REPO / "models" / "akylai_final.onnx",
                   Path("D:/akylai_fix/results/akylai_final.onnx")]
TEAM_DEFAULT = REPO / "training" / "akylai" / "models" / "akylai_real.onnx"


def ensure_feature_models() -> None:
    """melspectrogram/embedding модели openwakeword не лежат в git — скачать при первом запуске."""
    res = REPO / "openwakeword" / "resources" / "models"
    if not (res / "melspectrogram.onnx").exists() or not (res / "embedding_model.onnx").exists():
        print("Скачиваю базовые модели openwakeword (один раз)...", flush=True)
        import openwakeword.utils
        openwakeword.utils.download_models()


def bar(p: float, thr: float, w: int = 20) -> str:
    n = int(round(p * w))
    return ("#" * n).ljust(w) + ("|" if p < thr else "!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.95, help="порог (у команды 0.95)")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--wav")
    ap.add_argument("--save", help="папка: сохранять 2.5 с звука при каждом срабатывании")
    ap.add_argument("--ours", help="путь к akylai_final.onnx")
    ap.add_argument("--team", default=str(TEAM_DEFAULT), help="путь к модели команды")
    a = ap.parse_args()
    if a.list:
        import sounddevice as sd
        win = sys.platform == "win32"
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and (not win or sd.query_hostapis(d["hostapi"])["name"] == "MME"):
                print(f"{i:3d}  {d['name']}")
        return

    ours = Path(a.ours) if a.ours else next((p for p in OURS_CANDIDATES if p.exists()), None)
    if ours is None or not ours.exists():
        sys.exit("Не нашёл akylai_final.onnx: положите его рядом со скриптом или укажите --ours ПУТЬ")
    if not Path(a.team).exists():
        sys.exit(f"Не нашёл модель команды: {a.team} (укажите --team ПУТЬ)")
    MODELS = {"ваша (akylai_final)": ours, "команды (akylai_real)": Path(a.team)}
    ensure_feature_models()
    m = Model(wakeword_models=[str(p) for p in MODELS.values()], inference_framework="onnx")
    keys = {name: Path(p).stem for name, p in MODELS.items()}
    hits = {name: 0 for name in MODELS}
    last = {name: -9.0 for name in MODELS}
    t0 = time.time()

    short = {name: ("ВАША" if i == 0 else "КОМАНДА") for i, name in enumerate(MODELS)}
    ring = np.zeros(int(2.5 * SR), np.int16)
    peak = {name: 0.0 for name in MODELS}
    quiet = [0]
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)

    def step(chunk: np.ndarray, now: float) -> None:
        nonlocal ring
        ring = np.concatenate([ring[len(chunk):], chunk])
        pr = m.predict(chunk)
        line = []
        loud = False
        for name, k in keys.items():
            p = float(pr[k])
            peak[name] = max(peak[name], p)
            loud |= p >= 0.3
            line.append(f"{short[name]:7s} {bar(p, a.thr, 10)} {p:.2f}")
            if p >= a.thr and now - last[name] > 1.5:
                last[name] = now
                hits[name] += 1
                print(f"\r{' ' * 70}\r[{now:6.1f} c]  СРАБОТАЛА: {short[name]} ({name}), скор {p:.3f}", flush=True)
                if a.save:
                    import soundfile as sf
                    sf.write(str(Path(a.save) / f"{int(now * 10):06d}_{short[name]}_{p:.2f}.wav"), ring, SR)
        # после всплеска (любая модель >= 0.3) печатаем пики обеих моделей одной строкой
        if loud:
            quiet[0] = 0
        elif max(peak.values()) >= 0.3:
            quiet[0] += 1
            if quiet[0] == 5:
                s = "   ".join(f"{short[n]} {peak[n]:.2f}" for n in MODELS)
                print(f"\r{' ' * 70}\r[{now:6.1f} c]  пик слова:  {s}", flush=True)
                for n in peak:
                    peak[n] = 0.0
        print("\r" + "  ".join(line), end="", flush=True)

    if a.wav:
        import soundfile as sf
        x, sr = sf.read(a.wav, dtype="int16", always_2d=True)
        x = x[:, 0]
        assert sr == SR, f"нужен 16 кГц, а в файле {sr}"
        for i in range(0, len(x) - CH, CH):
            step(x[i:i + CH], i / SR)
    else:
        import sounddevice as sd
        q: queue.Queue = queue.Queue()
        dev = sd.query_devices(a.device, "input")
        print(f"Микрофон: {dev['name']}.  Порог {a.thr}.  Говорите «Акылай» и похожие слова. Ctrl+C — выход.\n")
        with sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=CH, device=a.device,
                            callback=lambda d, *_: q.put(d[:, 0].copy())):
            try:
                while True:
                    step(q.get(), time.time() - t0)
            except KeyboardInterrupt:
                pass
    print("\n\nИтог (сколько раз сработала):")
    for name, n in hits.items():
        print(f"  {short[name]} ({name}): {n}")


if __name__ == "__main__":
    main()

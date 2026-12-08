# «Акылай» — wake word с меньшим числом ложных срабатываний

Улучшенная модель openWakeWord для слова «Акылай». Главная цель — убрать ложные срабатывания
на похожие имена (Алтынай, Николай, Кулай…), обычную речь и шум, не потеряв recall.
Модель — прямая замена `training/akylai/models/akylai_real.onnx` из репозитория команды
[openww-AkylAi](https://github.com/thezholdoshbekov/openww-AkylAi): тот же вход (признаки openWakeWord, 16 кГц),
тот же выход (скор 0..1), **тот же порог 0.95**.

```
models/akylai_final.onnx          ← итоговая модель (один файл)
models/components/                ← три модели, из которых она собрана (r3, r4, r10)
models/previous/                  ← прежняя версия (r3+r4) для сравнения
results/compare_final.md          ← итоговое сравнение с моделью команды
results/arena_leaderboard.md      ← независимый бенчмарк Arena (kyrgyz-ai/ww-akylai-arena-evalset)
results/fuse_final.md             ← живые записи бота, голосовые Telegram, клоны команды
results/compare_r*.md, compare_ens.md  ← сравнения по раундам
training/akylai_fix/              ← сбор данных, обучение (Colab), оценка, живой тест
training/adelya/                  ← вспомогательные скрипты (TTS akylai.com, нарезка слов, признаки)
```

## Результаты

Тестовые группы не пересекаются с обучением: новые голоса, новые дикторы, отложенные 30% живых записей
(`training/akylai_fix/prepare_data.py`, `compare.py`). Обе модели при **пороге 0.95**.

| модель (порог 0.95) | recall новые голоса | recall живые записи | recall в шуме | FA двойники (новые голоса) | FA двойники (hard negatives) | FA живые двойники | FA живая речь | FA речь YouTube | FA FLEURS ky | FA Common Voice ky | FA шум | FA/час |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| команды `akylai_real` | 77.2% | 86.2% | 63.3% | 3.4% | 4.1% | 12.5% | 0.6% | 0.3% | 1.0% | 0.9% | 0.2% | 10.09 |
| **наша `akylai_final`** | **96.2%** | **87.8%** | **74.8%** | **0.6%** | 3.0% | **1.9%** | **0.0%** | **0.1%** | **0.1%** | **0.4%** | **0.0%** | **2.04** |
| прежняя версия (r3+r4) | 93.5% | 87.3% | 70.7% | 0.6% | 1.9% | 1.9% | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% | 0.53 |

Размер групп: 184 / 181 / 365 позитивов; 1632 / 270 / 104 двойника; 171 / 2100 / 977 / 1614 клипов речи; 615 клипов шума.
Полные таблицы, в том числе при пороге 0.5 и при равном recall: `results/`.

- **recall** — доля «Акылай», на которых модель сработала (больше — лучше);
- **FA** — доля клипов без «Акылай», на которых модель сработала (меньше — лучше);
- **FA/час** — ложные срабатывания в час на обычной речи и шуме.

Итог: при том же пороге 0.95 модель находит больше «Акылай» в каждой группе
и в 1.4–10 раз реже срабатывает на похожие слова, речь и шум (FA/час: 10.09 → 2.04).

### Arena (независимый бенчмарк)

[kyrgyz-ai/ww-akylai-arena-evalset](https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-arena-evalset):
1000 «Акылай» × 7 условий (чисто, шум, гул голосов, музыка, улица, телефон, дальнее поле),
1500 похожих слов на условие, 3.2 ч подкаста. Только оценка, в обучении не использовался.

| модель | EER ↓ | ROC AUC ↑ | FP/час при recall 90% ↓ | recall при ≤1 FP/час ↑ | FA похожие слова ↓ |
|---|---|---|---|---|---|
| команды `akylai_real` | 0.184 | 0.869 | 540 | 0.00 | 13.2% |
| прежняя (r3+r4) | 0.113 | 0.956 | 103 | 0.42 | 0.2% |
| **наша `akylai_final` (r3+r4+r10)** | **0.084** | **0.969** | **56** | **0.43** | **0.1%** |

Полная таблица: `results/arena_leaderboard.md` (`r3r4r10` = итоговая модель, `final` = прежняя версия).

Голоса, которых не было в обучении (клоны команды `cloned_eval`, порог 0.95):
«Акылай» 84% (прежняя версия 78%), похожие слова 6% против 18% у модели команды (`results/fuse_final.md`).

## Быстрый старт: живой тест с микрофона

Скрипт `live_test.py` слушает микрофон и одновременно показывает скоры нашей модели и модели команды.
Он работает внутри репозитория команды (берёт оттуда `openwakeword` и `akylai_real.onnx`), на Windows, macOS и Linux.

```bash
git clone https://github.com/thezholdoshbekov/openww-AkylAi.git
git clone https://github.com/Eswc11/akylai-wakeword.git
mkdir -p openww-AkylAi/training/akylai_fix
cp akylai-wakeword/training/akylai_fix/live_test.py akylai-wakeword/models/akylai_final.onnx openww-AkylAi/training/akylai_fix/
cd openww-AkylAi
python3 -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r ../akylai-wakeword/requirements.txt
python training/akylai_fix/live_test.py              # Ctrl+C — выход и итог
```

Опции: `--list` — список микрофонов, `--device N` — выбрать микрофон, `--thr 0.95` — порог,
`--save папка` — сохранять 2.5 с звука при каждом срабатывании, `--wav файл.wav` — прогнать файл (16 кГц).
На macOS при первом запуске разрешите Терминалу доступ к микрофону.

Использование в своём коде — как любой модели openWakeWord:

```python
from openwakeword.model import Model
m = Model(wakeword_models=["models/akylai_final.onnx"], inference_framework="onnx")
score = m.predict(chunk_int16_1280)["akylai_final"]   # сработка при score >= 0.95
```

## Что сделано

1. **Аудит позитивов.** Распознавание kyrgyz-whisper показало, что лишь ~41% TTS-позитивов исходного датасета
   звучат как «Акылай», ~26% — как «Аккулай / Ах лай». Это вероятная причина срабатываний на «-кулай»
   (`audit_positives.py`). В обучение пошли только проверенные позитивы.
2. **Похожие слова как негативы.** Список двойников (`words.py`: Алтынай, Николай, Кулай, Акылбек…),
   синтез их голосами akylai.com TTS и KaniTTS, плюс hard negatives команды. Тестовые голоса и имена отложены.
3. **Большой пул обычной речи.** Признаки ACAV100M (~2000 ч) из openWakeWord + обучение в Colab
   (`colab_train.ipynb`, `colab_r5.py`). Подбор `max_negative_weight`: лучший 10.
4. **Поиск собственных ложных срабатываний** на кыргызской речи FLEURS и Common Voice (`mine_fleurs.py`, `mine_cv.py`):
   найденные окна добавлены в негативы с повтором ×4.
5. **Позитивы в шуме** (SNR 0–10 дБ, MUSAN; `build_noisy.py`) — чтобы не терять recall в шуме.
6. **Новые голоса (раунд 10).** Две техники, чтобы модель не привыкала к одним и тем же TTS-голосам:
   клоны ~120 голосов из Emolia через akylai.com voice cloning (`emolia_refs.py`, `akylai_clone.py`) и
   перенос голоса kNN-VC в дикторов Common Voice ky (`knnvc_convert.py`). Обучение локально (`local_r10.py`).
7. **Ансамбль и калибровка.** Итоговая модель — среднее трёх моделей (раунды 3, 4 и 10, слой 64),
   слитое в один onnx (`merge_ensemble.py`). Выход откалиброван (`calibrate_onnx.py`: `p' = sigmoid(logit(p) + b)`),
   чтобы рабочий порог был 0.95, как у модели команды; решения при 0.95 совпадают с ансамблем при 0.5.

Раунды 5–9 (KaniTTS, живые записи бота, YouTube, имитация микрофонов, клоны команды) по отдельности
делали модель строже на живой речи и в итог не вошли (`results/compare_r5.md`, `compare_r9.md`).
Раунд 10 один тоже хуже, но в ансамбле с r3 и r4 улучшил Arena и новые голоса (`results/compare_r10.md`).
Arena считается скриптами `training/akylai_fix/arena/` (адаптер `oww_det.py`).

Проверено и не вошло в итог:
- **Раунд 11** — позитивы с эхом комнаты (OpenSLR RIR) и гулом голосов, прицел на дальнее поле (`colab_r11.py`).
  Модель стала чаще срабатывать на обычную речь (41.9 FA/час одна), в ансамбле хуже на живых записях
  и на Arena при ≤1 FP/час (`results/compare_r11.md`).
- **Patience** (срабатывание только если скор выше порога N кадров подряд, `patience_eval.py`):
  при равном recall ложные не уменьшаются, при пороге 0.95 теряется recall на живых записях (`results/patience.md`).

## Воспроизведение

Скрипты рассчитаны на то, что этот репозиторий скопирован поверх openww-AkylAi
(`training/akylai_fix`, `training/adelya`), а данные лежат в `D:/akylai_fix` — пути зашиты в скриптах, поправьте под себя.
Зависимости: `requirements-train.txt`. Порядок:
`prepare_data.py` (тестовые группы) → `build_features.py`, `build_noisy.py`, `mine_*.py`, `build_mined.py`, `build_extra.py`
(признаки) → `pack_for_colab.sh` + `colab_train.ipynb` / `colab_r5.py` (обучение) →
`compare.py` (сравнение) → `merge_ensemble.py`, `calibrate_onnx.py` (итоговая модель).
Ключ akylai.com TTS читается из переменной `AKYLAI_API_KEY` и в репозитории не хранится.

## Данные и лицензии

Код — Apache-2.0 (как openWakeWord). Использованы: датасет и hard negatives команды, признаки ACAV100M
из openWakeWord, MUSAN, FLEURS (CC BY 4.0), Common Voice kyrgyz (CC0), KaniTTS (`nineninesix/kani-tts-400m-ky`),
синтез akylai.com. Сами аудиоданные в репозиторий не входят.

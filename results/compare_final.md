
группы: {'pos_api': 184, 'pos_real': 181, 'pos_noisy': 365, 'conf_api': 1632, 'conf_hn': 270, 'conf_real': 104, 'speech_real': 171, 'speech_yt': 2100, 'speech_ky': 977, 'speech_cv': 1614, 'noise': 615}
  pos_api: «Акылай», новые голоса akylai.com
  pos_real: «Акылай», живые записи (30%)
  pos_noisy: «Акылай» в шуме, SNR 0-10 дБ
  conf_api: двойники (Алтынай, Николай...), новые голоса+имена
  conf_hn: двойники из hard_negatives.parquet (test + слова из holdout)
  conf_real: живые двойники (30%)
  speech_real: живая обычная речь (30%)
  speech_yt: обычная речь YouTube (20% роликов, не в обучении)
  speech_ky: кыргызская речь FLEURS test (новые дикторы, не в обучении)
  speech_cv: кыргызская речь Common Voice test (новые дикторы, не в обучении)
  noise: шум/музыка MUSAN, клипы по 10 с

### Порог 0.95

| модель | порог | recall pos_api | recall pos_real | recall pos_noisy | FA conf_api | FA conf_hn | FA conf_real | FA speech_real | FA speech_yt | FA speech_ky | FA speech_cv | FA noise | FA/час |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akylai_real (команда) | 0.95 | 77.2% | 86.2% | 63.3% | 3.4% | 4.1% | 12.5% | 0.6% | 0.3% | 1.0% | 0.9% | 0.2% | 10.09 |
| akylai_final_r3r4 (прежняя) | 0.95 | 93.5% | 87.3% | 70.7% | 0.6% | 1.9% | 1.9% | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% | 0.53 |
| **akylai_final (r3+r4+r10)** | 0.95 | 96.2% | 87.8% | 74.8% | 0.6% | 3.0% | 1.9% | 0.0% | 0.1% | 0.1% | 0.4% | 0.0% | 2.04 |

### Равный recall = 81.6% (как у базовой при 0.95)

| модель | порог | recall pos_api | recall pos_real | recall pos_noisy | FA conf_api | FA conf_hn | FA conf_real | FA speech_real | FA speech_yt | FA speech_ky | FA speech_cv | FA noise | FA/час |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akylai_real (команда) | 0.95 | 77.2% | 86.2% | 63.3% | 3.4% | 4.1% | 12.5% | 0.6% | 0.3% | 1.0% | 0.9% | 0.2% | 10.00 |
| akylai_final_r3r4 (прежняя) | 0.99 | 90.2% | 72.9% | 57.5% | 0.1% | 0.7% | 1.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 0.18 |
| **akylai_final (r3+r4+r10)** | 0.99 | 91.8% | 71.3% | 60.8% | 0.1% | 0.7% | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.27 |

### Порог 0.5

| модель | порог | recall pos_api | recall pos_real | recall pos_noisy | FA conf_api | FA conf_hn | FA conf_real | FA speech_real | FA speech_yt | FA speech_ky | FA speech_cv | FA noise | FA/час |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akylai_real (команда) | 0.50 | 93.5% | 96.1% | 85.2% | 14.4% | 10.0% | 40.4% | 2.9% | 1.7% | 4.3% | 5.5% | 5.2% | 57.61 |
| akylai_final_r3r4 (прежняя) | 0.50 | 98.4% | 95.0% | 88.8% | 5.6% | 11.5% | 7.7% | 0.0% | 0.6% | 3.0% | 3.9% | 1.6% | 20.80 |
| **akylai_final (r3+r4+r10)** | 0.50 | 100.0% | 96.7% | 92.9% | 9.8% | 16.3% | 15.4% | 0.0% | 1.8% | 5.6% | 7.3% | 4.6% | 51.06 |

### Равный recall = 94.8% (как у базовой при 0.5)

| модель | порог | recall pos_api | recall pos_real | recall pos_noisy | FA conf_api | FA conf_hn | FA conf_real | FA speech_real | FA speech_yt | FA speech_ky | FA speech_cv | FA noise | FA/час |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| akylai_real (команда) | 0.53 | 93.5% | 96.1% | 84.4% | 14.0% | 9.3% | 40.4% | 2.9% | 1.6% | 3.9% | 5.0% | 5.2% | 53.89 |
| akylai_final_r3r4 (прежняя) | 0.79 | 97.3% | 92.3% | 83.6% | 2.6% | 8.5% | 3.8% | 0.0% | 0.3% | 1.1% | 1.4% | 0.3% | 6.90 |
| **akylai_final (r3+r4+r10)** | 0.87 | 97.8% | 91.7% | 84.7% | 1.9% | 8.5% | 4.8% | 0.0% | 0.1% | 0.7% | 1.5% | 0.5% | 9.12 |

recall — больше лучше; FA — меньше лучше. Живые записи модель команды, вероятно, видела в обучении.

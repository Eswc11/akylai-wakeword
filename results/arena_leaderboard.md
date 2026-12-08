# Arena leaderboard - akylai wake word

Rank = **average of per-metric ranks** across all metrics (lower = better). Each cell shows `value (rank)`. Ties break by recall@≤budget FP/hour.

## Overall

| # | system | avg rank | rec@FP | FP/h@R | EER | ROC | AUPRC | F1 | FAR | wcRec |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 🥇 r3r4r10 | 1.75 | 0.433 (1.0) | 56.159 (2.0) | 0.084 (1.0) | 0.969 (1.0) | 0.963 (2.0) | 0.865 (2.0) | 0.001 (2.0) | 0.396 (3.0) |
| 2 | 🥈 r3r4r10vc | 2.38 | 0.423 (2.0) | 52.148 (1.0) | 0.088 (2.0) | 0.967 (2.0) | 0.960 (3.0) | 0.854 (3.0) | 0.001 (1.0) | 0.387 (5.0) |
| 3 | 🥉 final | 3.00 | 0.420 (3.0) | 103.061 (3.0) | 0.113 (3.0) | 0.956 (3.0) | 0.947 (4.0) | 0.871 (1.0) | 0.002 (3.0) | 0.389 (4.0) |
| 4 | energy | 3.81 | 0.000 (4.5) | 216.000 (4.0) | 0.500 (5.0) | 0.500 (5.0) | 0.998 (1.0) | 0.571 (5.0) | 1.000 (5.0) | 1.000 (1.0) |
| 5 | team | 4.06 | 0.000 (4.5) | 540.300 (5.0) | 0.184 (4.0) | 0.869 (4.0) | 0.878 (5.0) | 0.808 (4.0) | 0.132 (4.0) | 0.680 (2.0) |

## FP/hour view (field priority: fewer self-wakes at fixed recall)

| # | system | FP/h @ recall | recall @ ≤budget FP/h | target recall |
|---|---|---|---|---|
| 1 | r3r4r10vc | 52.148 | 0.423 | 0.9 |
| 2 | r3r4r10 | 56.159 | 0.433 | 0.9 |
| 3 | final | 103.061 | 0.420 | 0.9 |
| 4 | energy | 216.000 | 0.000 | 0.9 |
| 5 | team | 540.300 | 0.000 | 0.9 |

### Metrics

- **rec@FP** recall at ≤budget FP/hour · **FP/h@R** FP/hour at fixed recall · **EER** equal error rate · **ROC**/**AUPRC** ranking quality · **F1** max balanced F1 · **FAR** false-accept on confusables · **wcRec** worst-condition recall.
- DET curve and per-word FAR are in each `results/<tag>.json` (detail, not ranked).

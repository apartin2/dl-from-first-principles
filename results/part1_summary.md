# Part 1 — Tabular Deep Learning Ablation Summary (UCI Adult, 48,842 Rows)

| Model | ROC-AUC | PR-AUC | Log-Loss | Brier | 10-Bin ECE | Train (s) | Inf ms/1k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (One-Hot) | 0.9037 | 0.7642 | 0.3209 | 0.1028 | 0.0084 | 0.4 | 2.21 |
| 8-Layer Plain MLP (ReLU, No Norm) | 0.9066 | 0.7626 | 0.3195 | 0.1020 | 0.0119 | 26.8 | 1.89 |
| 8-Layer TabularResNet (Raw) | 0.9109 | 0.7814 | 0.3103 | 0.0990 | 0.0111 | 23.6 | 2.22 |
| 8-Layer TabularResNet (Temp-Scaled) | 0.9109 | 0.7814 | 0.3098 | 0.0989 | 0.0077 | 23.6 | 2.22 |
| LightGBM (Raw) | 0.9289 | 0.8321 | 0.2749 | 0.0874 | 0.0108 | 0.4 | 3.83 |
| LightGBM (Temp-Scaled) | 0.9289 | 0.8321 | 0.2749 | 0.0874 | 0.0107 | 0.4 | 3.83 |

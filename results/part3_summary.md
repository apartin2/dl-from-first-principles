# Part 3 Transformer & Mini-ViT Lab Summary

Total runtime: 405.1s (CPU)

| Model | Params | Clean KP (px) | Hard KP (px) | Hard MAE (in) | OOD Shift KP (px) | CPU ms/crop |
|---|---:|---:|---:|---:|---:|---:|
| No Pos Emb | 94,608 | 0.54 | 1.25 | 0.181 | 0.94 | 2.33 |
| Learned Pos (Ref) | 97,680 | 0.33 | 0.50 | 0.077 | 1.48 | 2.59 |
| 2D SinCos Pos | 94,608 | 0.30 | 0.49 | 0.080 | 1.37 | 2.08 |
| Unscaled QK (d_k=64) | 162,944 | 0.67 | 1.01 | 0.155 | 1.95 | 2.39 |
| Scaled QK (d_k=64) | 162,944 | 0.37 | 0.55 | 0.091 | 1.47 | 2.02 |
| Pre-Norm (d=6) | 135,600 | 0.33 | 0.53 | 0.077 | 1.59 | 3.15 |
| Post-Norm (d=6) | 135,504 | 0.52 | 0.77 | 0.105 | 1.66 | 3.24 |

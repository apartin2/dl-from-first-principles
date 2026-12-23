# Part 4 Generative Deep Learning Summary

Total runtime: 489.7s (CPU)

| Model | PSNR (dB) | KL (nats) | Active Dims | FD_spatial | Sharpness | Diversity | Ball Presence |
|---|---:|---:|---:|---:|---:|---:|---:|
| ConvAE (β=0) | 29.94 | — | 16/16 | 3.40 | 0.01 | 0.09 | 0.0% |
| ConvVAE (β=0.25) | 29.27 | 22.6 | 14/16 | 0.71 | 0.15 | 0.62 | 54.5% |
| ConvVAE (β=1.0) | 27.13 | 11.9 | 8/16 | 0.41 | 0.23 | 0.75 | 75.5% |
| ConvVAE (β=25.0) | 22.19 | 3.0 | 3/16 | 0.21 | 0.10 | 0.74 | 96.5% |
| DCGAN (BCE) | — | — | — | 0.25 | 0.72 | 1.09 | 95.0% |
| WGAN-GP (λ=10) | — | — | — | 0.08 | 0.55 | 0.98 | 97.5% |

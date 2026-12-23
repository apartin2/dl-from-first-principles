# Part 2 Vision CNN Lab Summary

Total runtime: 246.1s (CPU)

| Model | Params | RF (px) | Clean KP (px) | Clean H MAE (in) | Hard KP (px) | Hard H MAE (in) | OOD Shift KP (px) | CPU ms/crop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical OpenCV Sub-Pixel | 0 | — | 0.60 | 0.056 | 2.27 | 0.473 | 1.42 | 4.78 |
| FlattenedMLP (12,288 -> 128 -> 128) | 1,590,790 | — | 1.40 | 0.313 | 1.90 | 0.322 | 8.13 | 0.49 |
| DirectCoordCNN (ConvRes + GlobalAvgPool) | 26,718 | 41 | 0.79 | 0.082 | 1.05 | 0.128 | 6.67 | 2.26 |
| ShallowHeatmapCNN (2-Conv + Soft-Argmax) | 851 | 5 | 0.73 | 0.077 | 2.63 | 0.339 | 1.97 | 0.80 |
| EncoderDecoderHeatmapCNN (No Skips) | 32,899 | 41 | 0.10 | 0.014 | 0.21 | 0.039 | 0.16 | 4.45 |
| UNetHeatmapCNN (ResBlocks + Skips + Soft-Argmax) | 36,099 | 41 | 0.10 | 0.015 | 0.21 | 0.039 | 0.16 | 4.30 |

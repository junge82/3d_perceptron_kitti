# KITTI Perception Benchmark

Created: 2026-12-02T16:57:51+00:00
Bag: `/home/gergo/work/3d_perceptron_kitti/2011_09_29_drive_0071_sync` (5,012,821,546 bytes)
Playback rate: 1.0x; startup delay: 8.0 s
Requested repetitions: 3
Git revision: `cb74817`; worktree dirty: True
Hardware: 12th Gen Intel(R) Core(TM) i5-12400; NVIDIA GeForce RTX 4060

Resource percentages are sampled once per configured interval. Pipeline CPU is normalized to total logical CPU capacity; GPU utilization is device-wide.

| Run | Status | Playback (s) | System CPU (%) | Pipeline CPU (%) | GPU mean / peak (%) | VRAM peak (MiB) | LiDAR callback mean/p95/p99 (ms) | Camera inference mean/p95/p99 (ms) | Fusion compute mean/p95/p99 (ms) | Fusion callback mean/p95/p99 (ms) | BEV render mean/p95/p99 (ms) |
| ---: | :--- | ---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| 1 | completed | 110.70 | 99.1 | 0.1 | 9.7 / 14.0 | 1391 | 31.90/46.05/64.94 | 4.93/7.81/10.19 | 3.30/5.34/43.23 | 4.20/6.79/43.88 | 2.59/5.31/5.90 |
| 2 | completed | 110.77 | 99.1 | 0.1 | 9.4 / 13.0 | 1392 | 33.10/48.70/100.18 | 4.93/7.92/12.12 | 2.49/4.45/14.16 | 3.36/6.27/14.56 | 2.76/5.32/13.41 |
| 3 | completed | 110.68 | 98.9 | 0.1 | 9.8 / 14.0 | 1360 | 31.85/46.03/100.06 | 4.89/7.70/10.26 | 2.54/5.34/13.62 | 3.38/6.47/14.12 | 2.86/5.65/6.81 |

## Cross-run timing summary
Mean, p95 and p99 values are summarized per completed run; cross-run values are medians across 3 completed runs. This is an observational summary, not a confidence interval.

| Metric | Runs with samples | Median run mean (ms) | P95 (ms) | Min run p95 (ms) | Max run p95 (ms) | P99 (ms) | Min run p99 (ms) | Max run p99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LiDAR Pre-Callback Age | 3 | 6.75 | 31.44 | 30.77 | 31.60 | 39.62 | 38.51 | 40.98 |
| Camera Pre-Callback Age | 3 | -5.29 | 16.49 | 16.07 | 17.36 | 20.54 | 20.15 | 20.74 |
| Numpy Byte Slice | 3 | 0.02 | 0.02 | 0.02 | 0.02 | 0.03 | 0.03 | 0.03 |
| NumPy ROI Filter | 3 | 1.62 | 2.10 | 1.99 | 2.12 | 4.57 | 3.90 | 4.65 |
| GPU VRAM Upload Cost | 3 | 0.33 | 0.45 | 0.41 | 0.45 | 0.95 | 0.89 | 1.28 |
| GPU CUDA RANSAC Cost | 3 | 2.62 | 5.84 | 5.66 | 6.03 | 8.60 | 8.44 | 8.65 |
| GPU CUDA DBSCAN Cost | 3 | 20.73 | 31.13 | 30.79 | 31.98 | 84.15 | 53.49 | 89.65 |
| ROS Message Loop | 3 | 3.81 | 6.82 | 6.71 | 7.33 | 10.22 | 8.72 | 10.44 |
| LiDAR Total Callback Cost | 3 | 31.90 | 46.05 | 46.03 | 48.70 | 100.06 | 64.94 | 100.18 |
| Camera Total Callback Cost | 3 | 11.50 | 19.94 | 19.13 | 20.50 | 24.57 | 24.24 | 27.70 |
| Pure ONNX Inference | 3 | 4.93 | 7.81 | 7.70 | 7.92 | 10.26 | 10.19 | 12.12 |
| Fusion Compute Interval | 3 | 2.54 | 5.34 | 4.45 | 5.34 | 14.16 | 13.62 | 43.23 |
| Fusion Total Callback | 3 | 3.38 | 6.47 | 6.27 | 6.79 | 14.56 | 14.12 | 43.88 |
| Fusion Timestamp Difference | 3 | 1.15 | 1.57 | 1.57 | 1.57 | 1.60 | 1.59 | 1.60 |
| BEV Total Callback Cost | 3 | 2.76 | 5.32 | 5.31 | 5.65 | 6.81 | 5.90 | 13.41 |

## Artifacts
Each run directory contains `pipeline.log` and `resource_usage.csv`; `build.log` records the one-time build.

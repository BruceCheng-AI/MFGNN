# MFGNN on StreetSZ

Code and data for *Multi-source Graph Meta-learning for Few-Shot Traffic Forecasting under Anomalous Events*.

## Quick start

Install the dependencies with Python 3.10 or later and check the saved predictions against the reported scores.

```sh
python -m pip install -r requirements.txt
python verify_release.py
```

Start training from the repository root:

```sh
python run_mfgnn.py
```

Results are saved in `paper_runs/`. For a one-epoch run, see the [short test command](docs/training.md).

## Default training settings

| Setting | Command-line option | Default |
| --- | --- | --- |
| Input history | `--sequence-length` | 8 steps (24 h) |
| Forecast horizons and hidden size | `--configs` | `h4_hd64,h8_hd64` (12 h and 24 h, 64 hidden units each) |
| Random seeds | `--seeds` | `0,1,2` |
| Meta-training epochs | `--meta-epochs` | 400 |
| Inner and outer AdamW learning rate | `--meta-lr` | 0.001 |
| Inner adaptation steps per task | `--adapt-steps` | 2 |
| Fine-tuning epochs | `--fine-tune-epochs` | 3 |
| Peak fine-tuning learning rate | `--fast-lr` | 0.0005 |

Fine-tuning uses Lion with a OneCycleLR schedule and L1 loss.

## StreetSZ

![StreetSZ coverage, data sources and event-day counts](assets/streetsz_dataset_overview.png)

StreetSZ covers 74 Shenzhen sub-districts. Each has 2,153 observations at three-hour intervals from 00:00 UTC on 1 March to 00:00 UTC on 25 November 2018. The figure counts events over the 269 complete UTC days. The final midnight observation is included in the forecasts.

| Forecast horizon | Test windows | Any event | Abnormal weather | Public holiday | Major event |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 h (4 steps) | 643 | 386 | 114 | 86 | 257 |
| 24 h (8 steps) | 643 | 442 | 172 | 94 | 289 |

The pipeline computes normalization statistics over all windows before the chronological split. It uses the first `floor(0.7 × N)` windows for fitting. Testing starts at index `floor(0.6 × N) + floor(0.1 × N)` (zero-based). At 24 h these rounding rules place one window in both sets.

## Saved outputs

The [12 h runs](reference/h4/) and [24 h runs](reference/h8/) include per-seed settings, input hashes, test targets, predictions and metrics. The [MAE summary](reference/MAE_summary.csv) reports means and sample standard deviations across seeds. In `scenario_metrics.csv`, event rows for MFGNN(M) use the mixed-event model filtered by category. Rows ending in `_specific` use a model fine-tuned on that category.

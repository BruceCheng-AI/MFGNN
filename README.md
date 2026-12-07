# MFGNN on StreetSZ

Code and data for *Multi-source Graph Meta-learning for Few-Shot Traffic Forecasting under Anomalous Events*.

## Reproduce the results

Install the dependencies with Python 3.10 or later and check the saved predictions against the reported scores.

```sh
python -m pip install -r requirements.txt
python verify_release.py
```

To rerun the paper experiments from the repository root, use:

```sh
python run_mfgnn.py
```

The runner uses `mfgnn/preprocessing.py` to build the StreetSZ windows and `mfgnn/train.py` for meta-training and fine-tuning. Results are saved in `paper_runs/`. See the [training settings](docs/training.md) for optional configurations and a short test run.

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

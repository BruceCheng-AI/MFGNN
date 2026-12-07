# MFGNN on StreetSZ

Code and data for *Multi-source Graph Meta-learning for Few-Shot Traffic Forecasting under Anomalous Events*.

## Reproduce the results

From the repository root, install the dependencies with Python 3.10 or later. To check the published scores against the saved predictions, run:

```sh
python -m pip install -r requirements.txt
python verify_release.py
```

To train the six models (12 h and 24 h, seeds 0, 1 and 2):

```sh
python run_mfgnn.py --configs h4_hd64,h8_hd64 --seeds 0,1,2
```

Each run uses eight input steps, 64 hidden units, 400 meta-training epochs and three epochs of Lion fine-tuning with L1 loss. In the reported runs, the outer AdamW learning rate was fixed at 0.001 for all parameter groups. Add `--gcacs` to train with gradient-cosine scaling (default threshold 0.2, factor 0.6). Outputs go to `paper_runs/`, or `paper_runs/gcacs/` with scaling.

For a short training run:

```sh
python run_mfgnn.py --configs h4_hd64 --seeds 0 --meta-epochs 1 --fine-tune-epochs 1 --output-root paper_smoke
```

On Windows, `run_full.bat` calls the same training script. `run_smoke_test.bat` runs the earlier implementation in `run_legacy.py`.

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

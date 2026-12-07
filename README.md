# MFGNN on StreetSZ

Reproduction materials for *Multi-source Graph Meta-learning for Few-Shot Traffic Forecasting under Anomalous Events* (IJTST-D-26-00162). The default entry point uses the source training and evaluation modules from the archived MFGNN experiments.

![StreetSZ coverage and event-day counts](assets/streetsz_dataset_overview.png)

## Reproduce the experiments

Use Python 3.10+ in a fresh environment. Install PyTorch for the desired hardware, then run these commands from the repository root. A CUDA GPU is recommended for training.

```sh
python -m pip install -r requirements.txt
python verify_release.py
python run_mfgnn.py --dry-run
python run_mfgnn.py --configs h4_hd64,h8_hd64 --seeds 0,1,2
```

The last command runs the six reported 64-hidden-unit configurations. On Windows, `run_full.bat` forwards arguments to the same runner. Each run writes its manifest, full-test predictions and targets, event indices and scenario metrics under `paper_runs/`. To repeat one run in a new output directory:

```sh
python run_mfgnn.py --configs h4_hd64 --seeds 0 --output-root repeat_12h
```

## Archived protocol

Each of 74 sub-districts has 2,153 timestamps at three-hour intervals from 00:00 UTC on 1 March to 00:00 UTC on 25 November 2018. Daily event counts use the 269 complete UTC days through 24 November. Any nonzero forecast-time indicator at any sub-district marks a day. There are 108 abnormal-weather days, 19 public holidays and 66 major-event days, with 166 distinct anomalous days. The final midnight observation is retained for forecasting. The five experiment inputs are the .dyna, .ext, .fut, .geo and .rel files listed in each reference manifest. The auxiliary .his file supplied with earlier releases covers a shorter interval and is unused by the paper runner.

| Horizon | Full test windows | Any event | Weather | Holiday | Major event |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 h (4 steps) | 643 | 386 | 114 | 86 | 257 |
| 24 h (8 steps) | 643 | 442 | 172 | 94 | 289 |

All runs used an 8-step input, a hidden dimension of 64, 400 meta-training epochs and 3 epochs of Lion fine-tuning with L1 loss. The archived settings record a GCACS threshold of 0.2 and scale of 0.6. The archived training loop does not call the GCACS adjustment function. The outer AdamW update uses the final selected task's parameter difference after gradient clipping. Reported metrics therefore do not measure a GCACS effect.

The source pipeline computed normalization statistics across all windows before splitting. The fitting pool takes the first floor(0.7 N) windows, and testing starts after floor(0.6 N) + floor(0.1 N) windows, where N is the number of sliding windows. One 24-h window is included in both pools due to rounding. Adjacent overlapping windows can also share timestamps. Fitting windows are shuffled before grouping into ten tasks. These details matter when interpreting the archived scores or comparing against a leakage-controlled evaluation.

## Reference results

`reference/h4/` and `reference/h8/` contain the archived per-seed parameters, SHA-256 digests, sample counts and metrics. The target and prediction NPZ files contain the original full-test and mixed-event evaluation outputs. Running `verify_release.py` reconstructs the test windows from the CSV inputs, compares the saved targets, and recomputes MAE, RMSE, MSE and Macro-sWAPE from the archived predictions for all six runs. Machine-specific paths were omitted from the public manifests. `reference/MAE_summary.csv` lists means and sample standard deviations. The MFGNN(M) category rows use predictions from the mixed-event adaptation filtered by category. The rows with a `_specific` suffix use category-specific adaptation. Numerical results from fresh training can depend on the PyTorch environment and hardware.

The earlier modular implementation remains available as `run_legacy.py`. The existing `run_smoke_test.bat` exercises that implementation. For a short check of the paper training path, use `python run_mfgnn.py --configs h4_hd64 --seeds 0 --meta-epochs 1 --fine-tune-epochs 1 --output-root paper_smoke`.

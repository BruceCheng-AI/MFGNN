# Training settings

Each run uses eight input steps, 64 hidden units, 400 meta-training epochs and three epochs of Lion fine-tuning with L1 loss. In the reported runs, the outer AdamW learning rate was fixed at 0.001 for all parameter groups. Add `--gcacs` to train with gradient-cosine scaling (default threshold 0.2, factor 0.6). Outputs go to `paper_runs/`, or `paper_runs/gcacs/` with scaling.

For a short training run:

```sh
python run_mfgnn.py --configs h4_hd64 --seeds 0 --meta-epochs 1 --fine-tune-epochs 1 --output-root paper_smoke
```

On Windows, `run_full.bat` calls the same training script. `run_smoke_test.bat` runs the earlier implementation in `run_legacy.py`.

# Training settings

Each run uses eight input steps, 64 hidden units, 400 meta-training epochs and three epochs of Lion fine-tuning with L1 loss. In the reported runs, the outer AdamW learning rate was fixed at 0.001 for all parameter groups. Outputs go to `paper_runs/`.

For a short training run:

```sh
python run_mfgnn.py --configs h4_hd64 --seeds 0 --meta-epochs 1 --fine-tune-epochs 1 --output-root paper_smoke
```

On Windows, `run_full.bat` starts the paper experiments and `run_smoke_test.bat` runs the short test above. Both call `run_mfgnn.py`, which uses `mfgnn/train.py` for meta-training and fine-tuning. The earlier implementation is available separately through `run_legacy.py`.

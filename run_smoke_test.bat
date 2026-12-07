@echo off
python "%~dp0run_mfgnn.py" --configs h4_hd64 --seeds 0 --meta-epochs 1 --fine-tune-epochs 1 --output-root "%~dp0paper_smoke" %*
exit /b %errorlevel%

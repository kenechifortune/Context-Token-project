# Environment setup

The maintained workflow uses Python 3.11 and the packages in `requirements_core.txt`. JAX, Equinox, and Optax are no longer needed for the active code.

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements_core.txt
python code/run_experiment.py demo
python code/test_sr.py
```

For PDFs, install `requirements_report.txt`. `python code/make_report.py --run <run-folder>` creates the report. Poppler is needed only when requesting page previews with `--render` or `--render-report`.

The tested computation path is CPU PyTorch with exact Hilbert-space enumeration. The main launcher limits CPU thread counts and trains contexts in bounded batches. `--threads` and `--context-batch-size` adjust those runtime choices.

No Codex runtime, bundled Python, shell script, or absolute machine-specific path is required. Advanced users can supply `--report-python` when PDF packages live in a separate environment.

See `README.md` for the full training/SR/refinement commands.

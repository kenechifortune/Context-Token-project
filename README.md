# Context-space SR for neural quantum states

Compare trajectory, anchor, and neighborhood-walk pretraining for a context-conditioned transformer quantum state. During rollout, the decoder is frozen and only context tokens evolve. The maintained implementation uses PyTorch and exact enumeration of a small driven Ising lattice.

## Install

Use Python 3.11, the tested version. From this repository's root:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements_core.txt
```

The CPU implementation is the tested path. Exact enumeration costs grow exponentially with the number of spins.

## Parameter sensitivity: pretraining and SR

The parameter sweep includes initial pretraining and SR by default:

```sh
python code/sweep_fidelity.py --out runs/sensitivity_all
```

This previews 51 newly pretrained models and 72 SR evaluations across the three
methods. The baseline uses 350 initial training points, 2,000 pretraining updates,
and 350 rollout points. Add `--execute` to run. Use `--suite training` to focus on
pretraining parameters, or `--suite sr --checkpoints <run>` for SR-only comparisons
using existing weights. See [SENSITIVITY.md](SENSITIVITY.md) for ranges, runtime
considerations, resumability, and ranking definitions.

## Start with a small demo

```sh
python code/run_experiment.py demo
python code/run_experiment.py status --out runs/demo
```

The demo runs all three methods on two spins, width 8, two context tokens, 20 pretraining updates, and 12 rollout points. It is a plumbing check, not the full research experiment. Results and plots are written under `runs/demo/`.

## Run the research comparison

These commands separate the two optimizer budgets explicitly. Full settings can take hours or days on a CPU.

### 1. Pretrain the three decoders

```sh
python code/run_experiment.py train --out runs/pretrained
```

Defaults: a 3 x 2 lattice, width 96, eight context tokens, eight heads, four layers, one training protocol, 70 training time points in `[0, 0.1]`, and 2,000 Adam updates. This stage trains decoder weights and the training context paths, then stops. To use the earlier four-protocol pretraining configuration, add `--train-protocols 4`.

### 2. Run direct SR with frozen decoders

```sh
python code/run_experiment.py sr --checkpoints runs/pretrained --time-points 350 --out runs/sr350
```

Architecture and original pretraining settings are inferred from the checkpoints. No new decoder training occurs. Each method uses learned path 0 through `t = 0.1`, followed by context-only SR to `t = 1` on one Gaussian-pulse OOD test.

### 3. Add context-only optimizer refinement

```sh
python code/run_experiment.py refine --checkpoints runs/pretrained --time-points 350 --context-updates 5000 --baseline runs/sr350 --out runs/refined
```

At every active interval, Heun SR supplies an initial proposal. Adam then updates only the context to match the previous variational state evolved over that interval. The exact reference trajectory is used only for evaluation. The best context iterate is retained; there is no early stopping.

The 350-point grid gains an exact `t = 0.1` switch, giving 351 saved states and 315 SR intervals. With 5,000 updates per interval, that is 1,575,000 context updates per method. `--train-updates` applies only to pretraining; `--context-updates` applies only to `refine`.

## Resume and inspect

Repeat the same command and output folder to resume. Settings are checked before reuse, and the computation source is captured in each run. Pretraining checkpoints save every 25 updates; context-refinement checkpoints save every 500 updates by default. Partial interval checkpoints include the Adam state.

`status` reads saved progress and its timestamp. After a reboot or a stopped worker, rerun the original command to continue computation.

```sh
python code/run_experiment.py status --out runs/refined
python code/analyze_results.py --run runs/refined --baseline runs/sr350
```

Each method has a `run.log`, `model.pt`, `summary.json`, and `results.npz`. Analysis produces `report_data.json`, a fidelity comparison, and diagnostic figures. Models, data, and generated reports stay local by default.

## Optional PDF report

```sh
python -m pip install -r requirements_report.txt
python code/make_report.py --run runs/refined
```

Alternatively, add `--pdf` to a `demo`, `sr`, or `refine` command. PDFs go to `output/pdf/`. Add `--render` to `make_report.py`, or `--render-report` to the launcher, to create page previews; this optional step requires Poppler's `pdftoppm` on PATH. Ordinary PDF creation does not require Poppler.

## Maintained code

| File | Purpose |
|---|---|
| `code/run_experiment.py` | Main launcher: `demo`, `train`, `sr`, `refine`, and `status`. |
| `code/sweep_fidelity.py` | Plan/run controlled parameter sweeps and rank paired fidelity changes. See [SENSITIVITY.md](SENSITIVITY.md). |
| `code/context_sr.py` | Model, Hamiltonian, training, SR, context refinement, and checkpoint recovery. Advanced single-method CLI. |
| `code/analyze_results.py` | Validate saved results, compare an explicitly supplied baseline, and create plots. |
| `code/make_report.py` | Create a PDF from validated analysis data. |
| `code/test_sr.py` | Regression checks for SR, warmup, optimizer counts, recovery, and launcher stage selection. |
| `code/check_checkpoint.py` | Additional direction, control-affine, and finite-difference checks on a saved model. |

```sh
python code/test_sr.py
python code/check_checkpoint.py --model runs/demo/d_model_08/trajectory/model.pt
```

Every script supports `--help`. The files listed above form the maintained workflow. Older JAX/FNO implementations, shell wrappers, and one-off scripts in historical repository revisions are outside this workflow. A pre-cleanup backup may also exist locally in `local_archive/`, which is ignored by Git.

## Interpretation and project notes

Training targets for trajectory/walk are normalized first-order states `(I - i t H(0)) psi0`; anchor fits the initial state. A test's learned warmup is a replay of a training path, not a fit to the unseen test field. Neighborhood radius and training penalties apply during pretraining only. Numerical ranks depend on precision and cutoff. One seed and one test do not establish generalization.

Background and historical results remain in `RESEARCH_GOAL.md`, `notes/`, and `results/preliminary/`. See `EXPERIMENT_ROADMAP.md` for further research questions.

## Before committing

Run the tests and inspect `git status --short`. `.gitignore` excludes new run outputs, temporary files, local backups, environments, and bytecode. Files already tracked by Git remain tracked; stage source and documentation explicitly to exclude unrelated existing result changes.

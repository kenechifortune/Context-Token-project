# Agent instructions

These instructions apply to this repository and its subdirectories. Follow the
user's current request when it changes experiment settings or scope. Work from
the directory containing this file, `README.md`, and `code/`.

## Read before changing experiments

- Read `README.md` for the maintained workflow and CLI commands.
- Read `SENSITIVITY.md` for parameter sweeps and ranking definitions.
- Read `TEST_STATUS.md` for validation evidence and its limitations.
- Consult `ENVIRONMENT.md` and `notes/` when relevant. Historical scripts, notes,
  and old GitHub revisions can differ from the maintained implementation; verify
  assumptions against the current CLI and source.

## Maintained files

| File | Responsibility |
|---|---|
| `code/run_experiment.py` | Guided `demo`, `train`, `sr`, `refine`, and `status` stages. |
| `code/context_sr.py` | Transformer state, Hamiltonian, pretraining, SR, refinement, checkpoint recovery. |
| `code/sweep_fidelity.py` | Controlled parameter sweeps, training reuse, fidelity effects, rankings. |
| `code/analyze_results.py` | Validate completed results and produce figures and baseline comparisons. |
| `code/make_report.py` | Optional PDF reports from saved analysis. |
| `code/test_sr.py` | Numerical, recovery, launcher, and sensitivity checks. |
| `code/check_checkpoint.py` | Additional direction and finite-difference checks on a saved model. |

Keep this small set of entry points easy to run. Extend an existing maintained
script when appropriate instead of adding duplicate launchers or one-off copies.
Update the relevant documentation when flags, defaults, or file layout change.
Keep `FILE_LIST.txt` and `MANIFEST.txt` consistent with maintained source and docs.

## Environment and quick commands

Python 3.11 and CPU PyTorch are the tested environment. Install core dependencies
with `python -m pip install -r requirements_core.txt`. PDF dependencies are
separate: `requirements_report.txt`. Ordinary training and analysis must not
require PDF packages. PDF page rendering additionally requires Poppler.

Run commands from the repository root:

```sh
python code/run_experiment.py demo --out runs/agent_demo
python code/run_experiment.py status --out runs/agent_demo
python code/test_sr.py
python code/test_sr.py FidelitySweepTests -v
python code/check_checkpoint.py --model runs/agent_demo/d_model_08/trajectory/model.pt
python code/sweep_fidelity.py --smoke --out runs/agent_sweep_smoke --execute
```

Use a fresh output folder for a different configuration. An identical command
and output folder resumes an existing run. Check `--help` before inventing flags.
The numerical core parses arguments and creates state at module load; prefer
its CLI to importing it casually. Tests load definitions before its `Main`
section marker, so preserve that boundary or update the tests with any refactor.

## Pretraining methods

Select a method with core `--fit-mode trajectory`, `anchor`, or
`neighborhood_walk`. All three use the same context-conditioned decoder
`psi_theta(M)`. Here `theta` denotes trainable decoder weights, `M` is a matrix
of context tokens, and `M0` is the fixed initial-context buffer. The physical
initial state `psi0` has equal amplitudes over every computational-basis state.
Pretraining shapes the decoder manifold before its weights are frozen for SR.

### Trajectory (`trajectory`)

For each training protocol and training time, learn a context `M[p,k]` jointly
with the shared decoder weights. Initialize each context path as a small
Gaussian random walk around `M0`, with the first context reset to `M0` after
each optimizer update. The later contexts can move freely during fitting.

By default, the target at time `t` is the normalized state
`(I - i*t*H_p(0))*psi0`. Each target is expanded about the same initial state
using that protocol's initial Hamiltonian. Fit these targets over
`[0, min(fit_t_max, t_max)]` by minimizing mean infidelity, plus
`smooth_weight * mean((M[p,k+1] - M[p,k])**2)` and optional
`ctx_l2_weight * mean(M**2)`. Smoothness penalizes adjacent context differences;
it is not divided by the time interval. Save the decoder and learned paths
from the best recorded total objective. This method learns time-dependent
contexts without the neighborhood method's radius bound.

### Anchor (`anchor`)

Train only the decoder weights at the fixed context `M0` to reproduce `psi0`.
The objective is `1 - |<psi0|psi_theta(M0)>|**2`, using a normalized model state.
There are no learned time-dependent contexts in this pretraining method.
After fitting, save a constant path `M[p,k] = M0` for every declared protocol
and time sample, with zero-valued training times. Repeating the anchor in the
saved array does not create additional training targets or protocol diversity.
Learned-path warmup therefore holds the variational state constant until SR
starts. Anchor does not pretrain the decoder along the driven trajectory.

### Neighborhood walk (`neighborhood_walk`)

Use the same targets, learned context paths, joint decoder/context optimizer,
and smoothness/L2 terms as trajectory pretraining, with two locality controls:

- Add `ctx_local_weight * mean((M - M0)**2)` to the training objective.
- Project every context onto `||M[p,k] - M0||_F <= neighborhood_radius` at
  initialization and after each optimizer update; reset the first context to
  `M0` as well. The radius is a Frobenius norm over the entire context matrix,
  not an RMS distance per coordinate.

The random walk supplies the initial path; Adam subsequently learns that path.
The purpose is to fit the short-time targets using a local region of context
space. The commonly used radius is `0.5` and local penalty weight is `0.01`.
Both apply during pretraining only. During SR, the context can leave this ball.
Whether locality helps fidelity is an experimental question.

For trajectory and neighborhood walk, the core also supports explicitly
requested `--training-target-method exact_trajectory`; its current validation
requires the fitting horizon to cover `t_max`. Keep target type and checkpoint
provenance explicit when comparing runs. The optional `--hard-initial-anchor`
architectural flag is separate from the `anchor` pretraining method; keep its
value consistent with checkpoint metadata and label comparisons that change it.

The SR update rule is shared across methods, but their learned decoder weights
and starting paths differ. Those differences change the tangent geometry and
can affect fidelity after the pretraining penalties are no longer active.

## Preserve the scientific meaning

1. **Separate the budgets.** Training time samples, SR rollout time samples,
   pretraining optimizer updates, and context optimizer updates are distinct.
   In the launcher, `--time-points` means training samples in `train` and rollout
   samples in `sr`/`refine`. In the sweep, use `train_points` and `sr_points`.
   Core `--steps` and launcher `--train-updates` mean pretraining updates.
2. **Respect checkpoint reuse.** SR/refinement freezes the decoder and updates
   only contexts. Reusing pretrained models must preserve weights, learned
   paths, training grids, and original provenance. Changing a rollout grid does
   not retrain the model or change its recorded training sample count.
3. **Use the requested warmup.** The maintained comparison replays the learned
   training-context path through physical time `t=0.1`, then runs SR to `t=1`.
   Test protocol `q` uses training path `q % number_of_training_paths`. This is
   replay of training data, not a fit to the unseen test drive. Anchor uses its
   constant path. Do not replace this prefix with early SR or extrapolate paths.
4. **Count the actual grid.** With the maintained uniform 350-point rollout to
   `t=1` and switch at `0.1`, inserting the exact switch yields 351 saved states
   and 315 active SR intervals. Recompute these counts for other settings.
5. **Distinguish direct SR and refinement.** Direct SR has no iterative Adam
   loop. Refinement starts from the SR proposal and applies context-only Adam
   at every active interval. A request for 5,000 context updates means 5,000
   per interval: 1,575,000 per method on the grid above. Keep the best iterate;
   do not silently reduce the budget or introduce early stopping.
6. **Keep evaluation independent.** Refinement targets the previous variational
   state evolved over one interval. The exact reference trajectory is for
   evaluation and must not enter the refinement loss.
7. **Describe pretraining accurately.** Trajectory and neighborhood-walk targets
   default to normalized first-order states `(I - i*t*H(0))*psi0`. Anchor fits
   the initial state. These are not exact full-horizon training trajectories.
   Neighborhood radius and training penalties act during pretraining, not SR.
8. **Keep protocol counts explicit.** The recent controlled comparison uses one
   training protocol for new training and one OOD SR test per method, unless
   requested otherwise. Older checkpoints can contain four training protocols;
   retain that history when reusing them. One SR test uses learned path zero.

The commonly used large architecture is a 3 x 2 lattice, width 96, eight context
tokens, eight heads, and four layers. Infer settings from reused checkpoints.
Defaults differ by entry point: launcher `train` currently uses 70 training
points; the parameter sweep baseline uses 350. Do not assume they are equivalent.
For a request to train on 350 points, set the training grid explicitly.

## Running and resuming experiments

- A request to write a script, inspect code, or estimate runtime does not start
  a full research experiment. Use small checks to validate implementation. When
  execution is requested, carry it out within the authorized scope without
  adding repeated confirmation steps.
- Preview a sweep without `--execute` to inspect its cases and optimizer
  budgets. With no supplied checkpoints, the default is `all`: initial
  pretraining must be included when assessing architecture/training effects.
  The `all` suite includes model, training, and direct SR settings;
  context refinement is a separate suite. Architecture/training sweeps require
  new pretraining. SR sweeps can reuse existing checkpoints.
- Prefer serial execution with bounded context batches on this memory-limited
  CPU setup. The current launcher/sweep defaults are four threads (or fewer
  when unavailable) and context batches of eight. Check resources before
  increasing concurrency or launching large configurations.
- Preserve captured computation source, configuration manifests, source hashes,
  optimizer state, RNG state, best iterates, and completed rollout caches.
  Never edit a running experiment's captured source to change its behavior.
  Use a new output folder for changed settings or computation source.
- Resume partial training/refinement through the existing recovery paths. Do
  not substitute an earlier completed trajectory for a requested fresh test.
- For progress reports, check actual worker liveness, logs, checkpoint times,
  and completed work. A saved `state: running` value alone is not proof of a
  live process. Report measured progress and distinguish active runtime from
  sleep, reboot, or downtime. Base ETAs on observed throughput and remaining
  work; label estimates as estimates.

## Validation and interpretation

- For numerical, training, SR, or checkpoint changes, run the relevant checks
  and the full `python code/test_sr.py` suite. For sweep changes, run
  `FidelitySweepTests` and a tiny end-to-end sweep that exercises the changed
  path. Documentation-only edits need path/command review, not model training.
- Use fresh temporary or ignored output folders for checks. Never overwrite
  research checkpoints or published evidence to run tests.
- Preserve tests for frozen weights, warmup timing, optimizer counts, resume
  equivalence, Jacobian correctness, and separation from reference targets.
- Compare matched methods, fields, seeds, checkpoints, and protocol indices.
  Do not compare a single test against an aggregate of different protocols and
  present that as a controlled improvement.
- Report global fidelity as squared overlap. Use physical-time integration for
  mean fidelity across different rollout grids. A grid change also changes the
  core's midpoint reference/drive discretization; check convergence before
  attributing all differences to the variational model.
- Sweep ranking is local one-parameter-at-a-time sensitivity over selected
  ranges, not universal parameter importance. Keep signed effects, paired-seed
  variability, and incomplete-case counts visible. Multiple seeds and held-out
  fields are needed to support generalization claims.
- Float32 numerical rank can be sensitive to the eigenvalue cutoff. Do not
  equate a numerical rank count with independently verified physical dimension.
- State which checks actually ran. Tiny smoke results validate the pipeline,
  not the performance of the large research models.

## Files and Git

Keep new runs in `runs/`, generated reports in `output/`, scratch work in `tmp/`,
and local backups in `local_archive/`. These are ignored by Git. Some historical
generated files are already tracked; ignore rules do not untrack them.

Inspect `git status --short` before editing and before handoff. Preserve existing
user changes, checkpoints, results, and local archives. Stage only relevant
files when staging is requested. Do not use broad reset/clean commands, delete
research evidence, or commit/push unless the user requests it. On Windows,
verify resolved targets remain inside the intended workspace before recursive
file operations and use one shell throughout those operations.

When handing off, give the changed files, exact runnable commands, checks run,
and any remaining limitations. Link to generated artifacts. Keep long numerical
logs in files and summarize the useful findings in chat.

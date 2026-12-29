# Which parameters affect fidelity?

`code/sweep_fidelity.py` runs a paired, one-parameter-at-a-time experiment. Each
variant changes one setting from a shared baseline. Results are ranked separately
for trajectory, anchor, and neighborhood-walk pretraining. No expensive work starts
until you add `--execute`.

Run commands from the repository root, with `requirements_core.txt` installed.

## Full experiment: initial pretraining and SR

The default experiment includes model architecture, initial pretraining, and SR
parameters. Preview it with:

```sh
python code/sweep_fidelity.py --out runs/sensitivity_all
```

Add `--execute` to run the plan. `--suite all` explicitly selects the same
experiment. With the default ranges and one seed, it plans **51 newly pretrained
models and 72 SR evaluations** across trajectory, anchor, and neighborhood walk.
Each distinct model is pretrained with its selected settings before evaluation;
the decoder is then frozen for SR. The baseline has 350 initial training points,
2,000 pretraining updates, and 350 SR rollout points. Sweeps deliberately vary
the selected training settings around that baseline.

Architecture and pretraining effects therefore include their effect on the
learned decoder and training-context path. SR-only variants share the same
pretrained model. Supplying `--checkpoints` without a suite instead selects the
SR-only experiment described below. Changing pretraining parameters requires
new training; existing weights cannot measure the effect of retraining at a
different learning rate or architecture.

## Check the runner first

```sh
python code/sweep_fidelity.py --smoke --out runs/sensitivity_smoke --execute
```

This trains two tiny two-spin models for two optimizer updates each, varying the
initial training learning rate, and evaluates an SR damping variant as well.
There are three rollout cases. It checks both pretraining and SR stages; it does
not answer the research question. Repeat the command to check completed-run reuse.

## Reuse the existing large pretrained models

This is the starting point for studying SR settings without repeating pretraining:

```sh
python code/sweep_fidelity.py --suite sr --checkpoints runs/delayed_sr_t0p1_d96_ctx8 --out runs/sensitivity_sr
```

Inspect `sweep_plan.json`, then run the same command with `--execute`:

```sh
python code/sweep_fidelity.py --suite sr --checkpoints runs/delayed_sr_t0p1_d96_ctx8 --out runs/sensitivity_sr --execute
```

The example uses the existing local checkpoint folder. On another computer, pass
the folder containing your `d_model_96/trajectory`, `anchor`, and
`neighborhood_walk` models and their `summary.json` files. You can select fewer
methods with `--methods trajectory neighborhood_walk`.

With the original large checkpoints, this plans **24 rollout cases and zero new
pretrained models**. It varies `sr_reg`, `sr_rcond`, `sr_points`, and `integrator`.
The baseline uses 350 rollout points, Heun, damping 0.03, and cutoff 1e-8. Original
training data, weights, architecture, precision, and seed come from each
checkpoint. In particular, reusing a checkpoint trained on 70 points keeps that
70-point training history. It does not become 350-point pretraining.

Each invocation runs sequentially to limit memory use. Add `--max-runs 1` to run
only the next unfinished case, then repeat the command to continue. This limit
does not change the saved experiment plan. On this project's CPU, a 350-point
large-model SR test previously took roughly 20 minutes; a complete SR sweep can
take several hours, especially with 700-point cases. The runner records measured
elapsed time in `results.csv`.

## Study model and pretraining parameters

Architecture and training parameters require new pretrained models. The runner
trains each distinct configuration once, saves it, and uses a separate evaluation
call with a fixed rollout grid. `train_points` always means training samples;
`sr_points` always means evaluation-grid samples.

```sh
python code/sweep_fidelity.py --suite model --out runs/sensitivity_model
python code/sweep_fidelity.py --suite training --out runs/sensitivity_training
```

These commands only write plans. Add `--execute` after inspecting the case counts
and optimizer budgets. The large default baseline is: 3 x 2 lattice, width 96,
eight context tokens, eight heads, four layers, one training protocol, **350
training samples**, 2,000 pretraining updates, and one OOD evaluation protocol.
The core uses normalized first-order training targets through t=0.1. Each model
is compared at the same number of optimizer updates unless updates are the
parameter being varied; compute time therefore differs across model sizes.

| Suite | Parameters and tested values |
|---|---|
| `model` | Width 48/96/192; context tokens 4/8/16; heads 4/8/16; layers 2/4/6 |
| `training` | Training points 70/350/700; updates 500/2000/5000; learning rate 0.0005/0.002/0.008; smoothness 0/0.001/0.01; neighborhood radius 0.25/0.5/1; neighborhood penalty 0/0.01/0.1 |
| `sr` | Damping 0.003/0.03/0.3; cutoff 1e-8/1e-6/1e-4; rollout points 70/350/700; Euler/Heun |
| `refinement` | Context updates per active interval 0/500/5000; context learning rate 0.0005/0.002/0.008 |
| `all` | Model, training, and direct SR settings; excludes the expensive refinement suite |

Neighborhood radius and its penalty are tested only for `neighborhood_walk`.
Smoothness and training-point sweeps omit anchor because anchor fits one constant
target. Neighborhood constraints are pretraining settings; changing them requires
retraining and does not directly constrain SR.

For a smaller, focused experiment, choose parameters and override the baseline
and their ranges. For example:

```sh
python code/sweep_fidelity.py --params d_model ctx_tokens --methods trajectory --set d_model=32 --set ctx_tokens=4 --set num_heads=4 --set num_layers=2 --set train_points=70 --set train_updates=300 --set sr_points=70 --values d_model=16,32,64 --values ctx_tokens=2,4,8 --seeds 42 43 44 --out runs/sensitivity_small
```

This example deliberately uses smaller settings. Use `--help` for every baseline
setting name. `--values` changes ranges; `--params` selects which parameters to
test. Baseline levels are shared rather than rerun for every parameter. Seeds
are paired between a baseline and its variants. Training and test field seeds
stay fixed, so changing an initialization seed does not change the field family.

## Optional context optimizer sweep

The newer `context_sr.py` supports context-only Adam after each SR proposal:

```sh
python code/sweep_fidelity.py --suite refinement --checkpoints runs/delayed_sr_t0p1_d96_ctx8 --set context_updates=500 --out runs/sensitivity_refinement
```

The positive baseline makes a context-learning-rate comparison meaningful.
Updates are **per active SR interval**. At 350 requested points and an exact
t=0.1 switch, there are 315 active intervals. A single 5,000-update case performs
1,575,000 context updates and can take many hours. The plan prints the total
context optimizer budget. No exact reference states enter this optimizer's loss.

## Read the results

Outputs appear in the chosen folder after each completed case:

- `results.csv`: absolute final fidelity, physical-time mean SR fidelity, initial
  and switch fidelity, minimum fidelity, and elapsed seconds for each case/seed.
- `effects.csv`: signed change versus the matching method/seed baseline, in
  percentage points, with paired-seed standard deviation when available.
- `ranking.csv`: parameters ranked by **mean absolute paired change**, averaging
  over the tested nonbaseline levels after averaging paired seeds. Positive and
  negative changes both indicate sensitivity. `best_delta_pp` is signed and may
  be negative when every tested change hurts fidelity.
- `sensitivity_report.md` and `sensitivity.png`: readable ranking and bar chart.
- `sweep_plan.json`, `code_snapshot/`, `status.json`, and per-case `run.log` files:
  configuration, captured computation source, saved progress, and detailed logs.

Default rankings use final global fidelity. To rank by time-averaged fidelity
over the SR portion, rebuild the summaries:

```sh
python code/sweep_fidelity.py --out runs/sensitivity_sr --summarize --metric mean_sr_fidelity
```

Changing this metric rebuilds the tables and plot without recomputing trajectories.
An incomplete ranking is marked provisional and reports completed/planned pairs.
Wait for equal coverage before comparing parameters. If a case fails, inspect
its log and repeat the same command. Completed cases and pretrained models are
reused after hash checks. Newer-core training and context-refinement checkpoints
also support partial recovery; the older core restarts an unfinished stage.
Changing configuration or computation source requires a different output folder.

## What the ranking establishes

This is sensitivity around the selected baseline **over the specified ranges**.
It does not establish a universal most important parameter, discover interactions,
or optimize all settings jointly. Use multiple initialization seeds and multiple
test protocols before making a general claim; the one-seed, one-test defaults
match the recent comparison. Confirm promising settings on additional fields
not used to select them. A learning curve or a small crossed sweep of the top two
parameters is a useful follow-up.

Global fidelity is the squared overlap with the exact-enumeration reference.
Time means use trapezoidal integration, so adding grid points does not simply
give part of a trajectory more weight. Varying `sr_points` changes both the SR
discretization and the core's midpoint reference/drive discretization. Interpret
that comparison as overall grid sensitivity and check convergence at finer grids.
Numerical cutoff effects can depend strongly on float32 roundoff.

The maintained core uses the learned training-context path until t=0.1, then SR.
The 350-point grid receives an exact switch if needed. The script also supports
the older `context_sr_explore_torch.py` from Git history: that version starts SR at
t=0 and has no context-refinement option. The plan explicitly records/prints this
legacy behavior; requesting delayed SR or refinement with an unsupported core
produces an error. Pass `--core PATH` to select a particular implementation.

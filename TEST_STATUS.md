# Validation

The portable pretraining/SR publication bundle passed all 19 tests with Python
3.11 and CPU PyTorch. Its seven `FidelitySweepTests` include the default full
experiment (51 newly pretrained models, 72 rollout cases). The updated tiny
end-to-end sweep trained two models with different initial learning rates,
completed three SR cases, and reused all completed work on repetition. The full
large-model sweep was planned but was not executed during validation.

The fidelity sensitivity checks in `FidelitySweepTests` cover:
one-parameter isolation and training-cache reuse, independent training/rollout
grids, checkpoint provenance and rejection of conflicting training settings,
physical-time integration, paired-seed ranking and evidence-tampering detection,
correct application of walk-only parameters, and inclusion of initial pretraining
in the default sweep. Run these checks with:

```sh
python code/test_sr.py FidelitySweepTests -v
```

Tiny end-to-end sweeps also passed with both the maintained core and the exact
GitHub `context_sr_explore_torch.py` source. Completed-run reuse and the optional
context-refinement path were checked. These checks do not run the full
large-model sensitivity experiment.

After the code-folder cleanup, `python code/test_sr.py` passed all 12 tests on Python 3.11 with CPU PyTorch. The tests use temporary output folders and cover:

- Physical-time warmup interpolation and rejection of extrapolation.
- Constant anchor warmup and the exact SR switch for Euler/Heun.
- Context Jacobians against finite differences, without retained higher-order graphs.
- Exact optimizer-update counts and frozen decoder weights.
- Exact training recovery and partial SR/Adam checkpoint recovery.
- No use of exact reference states as context-optimization targets.
- Three-method rollouts, 350-point checkpoint reuse, and completed-rollout cache reuse.
- Launcher defaults, inherited checkpoint settings, and separation of pretraining/context optimizer budgets.

The demo, pretraining-only, frozen-decoder SR, context-refinement, matched-baseline analysis, status, and PDF paths completed successfully on small models during cleanup. Repeating the demo skipped all three completed models and preserved their model/data hashes. All six scripts passed their help-command checks, and the checkpoint-level direction/control-affine/coverage checks passed.

The cleaned core was compared against the local pre-cleanup backup: only its CLI description changed. All 15 saved evidence files for the completed 5,000-update research experiment retained their recorded hashes.

Run the maintained checks:

```sh
python code/test_sr.py
python code/run_experiment.py demo
python code/check_checkpoint.py --model runs/demo/d_model_08/trajectory/model.pt
```

`check_checkpoint.py` provides additional SR-direction, control-affine, and finite-difference coverage checks. Numerical tolerances remain relevant for float32 and small regularization cutoffs. Passing these checks does not establish physical generalization across seeds, fields, or lattice sizes.

Historical test logs under `results/preliminary/` describe the earlier package and are retained as records.

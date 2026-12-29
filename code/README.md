# Running the code

Start from the repository root:

```sh
python code/run_experiment.py demo
```

Use `train` to create pretrained decoders, `sr --checkpoints <run>` for direct frozen-decoder SR, and `refine --checkpoints <run> --context-updates 5000` for context-only Adam refinement at every active SR interval. Use `status --out <run>` to read progress.

The launcher infers model settings from reused checkpoints. SR commands do not retrain decoder weights. Repeat an identical command to resume its output folder.

Use `python code/sweep_fidelity.py --smoke --execute` to check the parameter-sweep runner.
See [SENSITIVITY.md](../SENSITIVITY.md) for checkpoint reuse, parameter ranges, ranking, and focused experiments.

See the root [README](../README.md) for installation, research settings, PDF reports, and the maintained code map.

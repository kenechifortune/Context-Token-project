"""Run a demo, pretrain decoders, or evolve frozen decoders with context-only SR."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('trajectory', 'anchor', 'neighborhood_walk')
MODEL_KEYS = ('Lx', 'Ly', 'd_model', 'ctx_tokens', 'num_heads', 'num_layers', 'steps', 'train_protocols', 'dtype')
LARGE = dict(Lx=3, Ly=2, d_model=96, ctx_tokens=8, num_heads=8, num_layers=4,
             steps=2000, train_protocols=1, dtype='float32')
DEMO = dict(Lx=2, Ly=1, d_model=8, ctx_tokens=2, num_heads=2, num_layers=1,
            steps=20, train_protocols=1, dtype='float32')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_settings(root):
    """Read architecture/provenance without loading torch in the parent process."""
    widths = sorted(root.glob('d_model_*'))
    if len(widths) != 1:
        raise ValueError('--checkpoints must contain exactly one d_model_* directory.')
    settings = None
    for method in METHODS:
        folder = widths[0] / method
        if not (folder / 'summary.json').is_file() or not (folder / 'model.pt').is_file():
            raise ValueError(f'Missing pretrained model or summary: {folder}')
        saved = read_json(folder / 'summary.json')
        cfg = saved.get('training_config', saved['config'])
        current = {key: cfg[key] for key in MODEL_KEYS}
        if settings is not None and settings != current:
            raise ValueError('The three pretrained models have different architectures or training settings.')
        settings = current
    evidence = root / 'report_data.json'
    if evidence.exists():
        for item in read_json(evidence).get('evidence', []):
            path = ROOT / item['path']
            if path.name == 'model.pt' and path.is_file() and digest(path) != item['sha256']:
                raise ValueError(f'Checkpoint changed since its saved analysis: {path}')
    return settings


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog='Start with: python code/run_experiment.py demo')
    parser.add_argument('stage', nargs='?', choices=('demo', 'train', 'sr', 'refine', 'status'), default='demo',
        help='demo: small full run; train: pretraining only; sr: frozen-decoder SR; refine: SR plus context Adam; status: inspect progress.')
    parser.add_argument('--checkpoints', '--reuse-trained-from', dest='reuse_trained_from', type=Path,
        help='Existing three-method run. Required for sr/refine; no new decoder training occurs.')
    parser.add_argument('--out', '--out-root', dest='out_root', type=Path, help='Output folder; repeat the same command to resume.')
    parser.add_argument('--time-points', '--t-steps', dest='t_steps', type=int,
        help='Training samples for train; rollout samples for sr/refine. The exact SR switch is inserted if needed.')
    parser.add_argument('--train-updates', '--steps', dest='steps', type=int,
        help='Pretraining Adam updates. Frozen-decoder runs inherit this history from checkpoints.')
    parser.add_argument('--context-updates', '--sr-optimizer-steps', dest='sr_optimizer_steps', type=int,
        help='Context-only Adam updates per active interval, for refine only (default 5000).')
    parser.add_argument('--context-lr', '--sr-optimizer-lr', dest='sr_optimizer_lr', type=float, default=2e-3)
    parser.add_argument('--sr-optimizer-checkpoint-every', type=int, default=500)
    parser.add_argument('--test-protocols', type=int, default=1, help='One test uses learned path 0.')
    for flag in ('Lx', 'Ly', 'd-model', 'ctx-tokens', 'num-heads', 'num-layers', 'train-protocols'):
        parser.add_argument('--' + flag, type=int, default=None)
    parser.add_argument('--dtype', choices=('float32', 'float64'), default=None)
    parser.add_argument('--context-batch-size', type=int, default=8)
    parser.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--checkpoint-every', type=int, default=25)
    parser.add_argument('--baseline', type=Path, help='Optional matched baseline run folder.')
    parser.add_argument('--pdf', action='store_true', help='Create a PDF; install requirements_report.txt first.')
    parser.add_argument('--report-python', help='Optional separate Python with PDF dependencies installed.')
    parser.add_argument('--render-report', action='store_true', help='Render PDF pages; requires Poppler pdftoppm.')
    args = parser.parse_args(argv)
    if args.stage == 'status':
        args.out_root = (args.out_root or ROOT / 'runs' / 'demo').resolve()
        return args
    reusing = args.stage in ('sr', 'refine')
    if reusing != bool(args.reuse_trained_from):
        parser.error('sr/refine require --checkpoints; demo/train create new pretrained models.')
    saved = {}
    if reusing:
        args.reuse_trained_from = args.reuse_trained_from.resolve()
        try:
            saved = checkpoint_settings(args.reuse_trained_from)
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
    defaults = DEMO if args.stage == 'demo' else LARGE
    for key in MODEL_KEYS:
        value = getattr(args, key)
        if key in saved and value is not None and value != saved[key]:
            parser.error(f'--{key.replace("_", "-")} disagrees with the frozen checkpoint ({saved[key]}).')
        setattr(args, key, saved.get(key, defaults[key]) if value is None else value)
    args.t_steps = args.t_steps if args.t_steps is not None else (12 if args.stage == 'demo' else 70 if args.stage == 'train' else 350)
    args.sr_optimizer_steps = args.sr_optimizer_steps if args.sr_optimizer_steps is not None else (5000 if args.stage == 'refine' else 0)
    if args.sr_optimizer_steps < 0:
        parser.error('--context-updates must be nonnegative.')
    if (args.stage == 'refine') != (args.sr_optimizer_steps > 0):
        parser.error('Use refine with positive --context-updates; demo/train/sr use no context optimizer.')
    if min(args.Lx, args.Ly, args.d_model, args.ctx_tokens, args.num_heads, args.num_layers,
           args.steps, args.train_protocols, args.test_protocols, args.threads) < 1:
        parser.error('Sizes, protocols, updates, and thread count must be positive.')
    if args.d_model % args.num_heads or args.t_steps < 2:
        parser.error('Width must be divisible by head count; --time-points must be at least 2.')
    if min(args.context_batch_size, args.checkpoint_every, args.sr_optimizer_checkpoint_every) < 0:
        parser.error('Batch and checkpoint counts must be nonnegative.')
    if not math.isfinite(args.sr_optimizer_lr) or args.sr_optimizer_lr <= 0:
        parser.error('--context-lr must be finite and positive.')
    name = {'demo': 'demo', 'train': 'pretrained', 'sr': f'sr_{args.t_steps}',
            'refine': f'refined_{args.t_steps}_opt{args.sr_optimizer_steps}'}[args.stage]
    args.out_root = (args.out_root or ROOT / 'runs' / name).resolve()
    if args.reuse_trained_from == args.out_root:
        parser.error('Use a separate --out folder; source checkpoints are preserved.')
    args.pdf = args.pdf or bool(args.report_python) or args.render_report
    if args.pdf and args.stage == 'train':
        parser.error('PDF reports require SR results; use --pdf with demo, sr, or refine.')
    return args


def show_status(root):
    manifest_path = root / 'run_manifest.json'
    if not manifest_path.exists():
        raise SystemExit(f'No run found: {root}')
    manifest = read_json(manifest_path)
    state = read_json(root / 'status.json') if (root / 'status.json').exists() else {}
    print(f'Run: {root}\nRecorded state: {state.get("state", "unknown")}')
    for method in METHODS:
        folder = root / f'd_model_{manifest["d_model"]:02d}' / method
        if (folder / 'summary.json').exists():
            summary = read_json(folder / 'summary.json')
            value = summary['avg_test_final_global']
            label = f'complete; final fidelity {value:.2%}' if value is not None else 'pretraining complete'
        elif (folder / 'rollout_progress_test_0.json').exists():
            p = read_json(folder / 'rollout_progress_test_0.json')
            label = (f'{p["completed_sr_intervals"]}/{p["total_sr_intervals"]} SR intervals; '
                     f'inner {p["optimizer_updates_in_interval"]}/{p["optimizer_updates_per_interval"]}; '
                     f't={p["physical_time"]:.6g}; checkpoint {p["updated_at"]}')
        elif (folder / 'run.log').exists():
            lines = (folder / 'run.log').read_text(encoding='utf-8').splitlines()
            label = lines[-1] if lines else 'starting'
        else:
            label = 'queued'
        print(f'{method}: {label}')


def main(argv=None):
    args = parse_args(argv)
    if args.stage == 'status':
        show_status(args.out_root)
        return
    pdf_python = args.report_python or sys.executable
    if args.pdf:
        check = subprocess.run([pdf_python, '-c', 'import reportlab, pypdf; from zoneinfo import ZoneInfo; ZoneInfo("America/Los_Angeles")'], capture_output=True, text=True)
        if check.returncode:
            raise SystemExit('PDF dependencies missing. Install requirements_report.txt or omit --pdf.')
        if args.render_report and not shutil.which('pdftoppm'):
            raise SystemExit('--render-report requires Poppler pdftoppm on PATH.')
    root = args.out_root
    root.mkdir(parents=True, exist_ok=True)
    config = {key: getattr(args, key) for key in ('stage', *MODEL_KEYS, 't_steps', 'test_protocols',
              'context_batch_size', 'threads', 'checkpoint_every', 'sr_optimizer_steps',
              'sr_optimizer_lr', 'sr_optimizer_checkpoint_every')}
    config['reuse_trained_from'] = str(args.reuse_trained_from) if args.reuse_trained_from else None
    manifest = root / 'run_manifest.json'
    if manifest.exists() and read_json(manifest) != config:
        raise SystemExit('Output folder contains different settings. Choose another --out folder.')
    manifest.write_text(json.dumps(config, indent=2), encoding='utf-8')
    snapshot = root / 'code_snapshot' / 'context_sr.py'
    snapshot.parent.mkdir(exist_ok=True)
    record = root / 'execution_code.json'
    if snapshot.exists() and record.exists() and digest(snapshot) != read_json(record)['sha256']:
        raise SystemExit('Captured computation code changed; restore it before resuming.')
    if not snapshot.exists():
        snapshot.write_bytes((ROOT / 'code' / 'context_sr.py').read_bytes())
    record.write_text(json.dumps(dict(path=str(snapshot), sha256=digest(snapshot)), indent=2), encoding='utf-8')

    def status(state, **details):
        temporary = root / 'status.tmp'
        temporary.write_text(json.dumps(dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(), **details), indent=2), encoding='utf-8')
        temporary.replace(root / 'status.json')

    env = os.environ.copy()
    env.update({key: str(args.threads) for key in ('TORCH_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env['MPLBACKEND'] = 'Agg'
    results = []
    for method in METHODS:
        folder = root / f'd_model_{args.d_model:02d}' / method
        folder.mkdir(parents=True, exist_ok=True)
        complete = False
        if all((folder / name).exists() for name in ('summary.json', 'results.npz', 'model.pt')):
            saved = read_json(folder / 'summary.json')
            complete = saved['oracle_mean'] is not None if args.stage == 'train' else len(saved['tests']) == args.test_protocols
        if not complete:
            command = [sys.executable, '-u', str(snapshot), '--Lx', str(args.Lx), '--Ly', str(args.Ly),
                '--t-steps', str(args.t_steps), '--t-max', '1', '--fit-t-max', '0.1', '--sr-start-time', '0.1',
                '--d-model', str(args.d_model), '--num-heads', str(args.num_heads), '--num-layers', str(args.num_layers),
                '--ctx-tokens', str(args.ctx_tokens), '--train-protocols', str(args.train_protocols),
                '--test-protocols', str(args.test_protocols), '--steps', str(args.steps), '--lr', '0.002',
                '--dtype', args.dtype, '--test-family', 'ood', '--sr-reg', '0.03', '--fit-mode', method,
                '--training-target-method', 'first_order_initial', '--ctx-local-weight', '0.01', '--neighborhood-radius', '0.5',
                '--context-batch-size', str(args.context_batch_size), '--checkpoint-every', str(args.checkpoint_every),
                '--sr-optimizer-steps', str(args.sr_optimizer_steps), '--sr-optimizer-lr', str(args.sr_optimizer_lr),
                '--sr-optimizer-checkpoint-every', str(args.sr_optimizer_checkpoint_every),
                '--print-every', '10', '--save-model', '--resume-rollouts', '--out', str(folder)]
            if args.stage == 'train':
                command.append('--skip-rollout')
            resuming = False
            if (folder / 'model.pt').exists():
                command += ['--load-model', str(folder / 'model.pt')]
                resuming = True
            elif (folder / 'training_checkpoint.pt').exists():
                command += ['--resume-training', str(folder / 'training_checkpoint.pt')]
                resuming = True
            elif args.reuse_trained_from:
                command += ['--load-model', str(args.reuse_trained_from / f'd_model_{args.d_model:02d}' / method / 'model.pt')]
                resuming = True
            command_name = 'resume_command.json' if (folder / 'command.json').exists() else 'command.json'
            (folder / command_name).write_text(json.dumps(command, indent=2), encoding='utf-8')
            print(f'START {method}: {folder}', flush=True)
            with (folder / 'run.log').open('a' if resuming else 'w', encoding='utf-8') as log:
                with subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
                    status('running', method=method, process_id=process.pid, runner_process_id=os.getpid(), reused_training=bool(args.reuse_trained_from))
                    returncode = process.wait()
            if returncode:
                status('failed', method=method, returncode=returncode)
                raise SystemExit(f'{method} failed; inspect {folder / "run.log"}. Rerun the same command to resume.')
        else:
            print(f'SKIP completed {method}', flush=True)
        summary = read_json(folder / 'summary.json')
        results.append(dict(method=method, training_fidelity=summary['oracle_mean'], final_fidelity=summary['avg_test_final_global']))
        print(f'DONE {method}: {results[-1]}', flush=True)
        (root / 'comparison.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    if args.stage == 'train':
        status('complete', checkpoint_root=str(root))
        print(f'PRETRAINING COMPLETE. Reuse with: python code/run_experiment.py sr --checkpoints "{root}"', flush=True)
        return
    status('analyzing')
    command = [sys.executable, str(ROOT / 'code' / 'analyze_results.py'), '--run', str(root), '--d-model', str(args.d_model)]
    if args.baseline:
        command += ['--baseline', str(args.baseline.resolve())]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.pdf:
        report = ROOT / 'output' / 'pdf' / f'{root.name}_report.pdf'
        command = [pdf_python, str(ROOT / 'code' / 'make_report.py'), '--run', str(root), '--output', str(report)]
        if args.render_report:
            command.append('--render')
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        status('complete', report=str(report))
    else:
        status('complete', report_data=str(root / 'report_data.json'))
    print('ALL THREE METHODS COMPLETED', flush=True)


if __name__ == '__main__':
    main()

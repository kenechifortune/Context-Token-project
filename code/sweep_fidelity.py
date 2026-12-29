"""Plan or run paired pretraining and SR fidelity experiments.

By default, vary model, initial pretraining, and SR parameters. --checkpoints
defaults to an SR-only sweep with no new pretraining. Nothing runs without
--execute. See SENSITIVITY.md for examples and the meaning of the ranking.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('trajectory', 'anchor', 'neighborhood_walk')
DEFAULTS = dict(
    Lx=3, Ly=2, d_model=96, ctx_tokens=8, num_heads=8, num_layers=4,
    train_points=350, train_updates=2000, train_protocols=1, train_lr=0.002,
    fit_t_max=0.1, smooth_weight=0.001, ctx_l2_weight=0.0,
    ctx_local_weight=0.01, neighborhood_radius=0.5,
    sr_points=350, t_max=1.0, sr_start=0.1, sr_reg=0.03, sr_rcond=1e-8,
    integrator='heun', context_updates=0, context_lr=0.002,
    test_protocols=1, test_family='ood', field_seed=1234, test_field_seed=4321,
    n_modes=3, dtype='float32', hard_initial_anchor=False,
)
LEVELS = dict(
    d_model=[48, 96, 192], ctx_tokens=[4, 8, 16], num_heads=[4, 8, 16],
    num_layers=[2, 4, 6], train_points=[70, 350, 700],
    train_updates=[500, 2000, 5000], train_lr=[0.0005, 0.002, 0.008],
    smooth_weight=[0.0, 0.001, 0.01], neighborhood_radius=[0.25, 0.5, 1.0],
    ctx_local_weight=[0.0, 0.01, 0.1], sr_reg=[0.003, 0.03, 0.3],
    sr_rcond=[1e-8, 1e-6, 1e-4], sr_points=[70, 350, 700],
    integrator=['euler', 'heun'], context_updates=[0, 500, 5000],
    context_lr=[0.0005, 0.002, 0.008],
)
SUITES = dict(
    model=('d_model', 'ctx_tokens', 'num_heads', 'num_layers'),
    training=('train_points', 'train_updates', 'train_lr', 'smooth_weight',
              'neighborhood_radius', 'ctx_local_weight'),
    sr=('sr_reg', 'sr_rcond', 'sr_points', 'integrator'),
    refinement=('context_updates', 'context_lr'),
)
SUITES['all'] = SUITES['model'] + SUITES['training'] + SUITES['sr']
TRAIN_KEYS = (
    'Lx', 'Ly', 'd_model', 'ctx_tokens', 'num_heads', 'num_layers',
    'train_points', 'train_updates', 'train_protocols', 'train_lr', 'fit_t_max',
    'smooth_weight', 'ctx_l2_weight', 'ctx_local_weight', 'neighborhood_radius',
    't_max', 'field_seed', 'n_modes', 'dtype', 'hard_initial_anchor',
)
TRAIN_FLAGS = dict(train_points='t-steps', train_updates='steps', train_lr='lr')
SR_FLAGS = dict(sr_points='t-steps', sr_start='sr-start-time',
                context_updates='sr-optimizer-steps', context_lr='sr-optimizer-lr')
WALK_ONLY = {'neighborhood_radius', 'ctx_local_weight'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def supported_flags(source):
    """Inspect argparse declarations without importing/running the numerical core."""
    return {
        arg.value for node in ast.walk(ast.parse(source.read_text(encoding='utf-8-sig')))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'add_argument'
        for arg in node.args if isinstance(arg, ast.Constant)
        and isinstance(arg.value, str) and arg.value.startswith('--')
    }


def assignments(items, ranges=False):
    output = {}
    for item in items:
        key, separator, value = item.partition('=')
        if not separator or key not in (LEVELS if ranges else DEFAULTS):
            raise ValueError(f'Unknown setting {item!r}; use names listed in --help.')
        def convert(text):
            kind = type(DEFAULTS[key])
            if kind is bool:
                if text.lower() not in ('true', 'false'):
                    raise ValueError(f'{key} requires true or false.')
                return text.lower() == 'true'
            return kind(text)
        output[key] = [convert(v) for v in value.split(',')] if ranges else convert(value)
    return output


def validate(config):
    for key, value in config.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{key} must be finite.')
    for key in ('Lx', 'Ly', 'd_model', 'ctx_tokens', 'num_heads', 'num_layers',
                'train_updates', 'train_protocols', 'test_protocols', 'n_modes'):
        if config[key] < 1:
            raise ValueError(f'{key} must be positive.')
    if min(config['train_points'], config['sr_points']) < 2:
        raise ValueError('train_points and sr_points must be at least 2.')
    if config['d_model'] % config['num_heads']:
        raise ValueError('d_model must be divisible by num_heads; adjust --values or --set.')
    for key in ('train_lr', 'context_lr', 'fit_t_max', 't_max', 'neighborhood_radius'):
        if config[key] <= 0:
            raise ValueError(f'{key} must be positive.')
    for key in ('smooth_weight', 'ctx_l2_weight', 'ctx_local_weight', 'sr_reg',
                'sr_rcond', 'context_updates', 'field_seed', 'test_field_seed'):
        if config[key] < 0:
            raise ValueError(f'{key} must be nonnegative.')
    if not 0 <= config['sr_start'] < config['t_max']:
        raise ValueError('sr_start must satisfy 0 <= sr_start < t_max.')
    if config['sr_start'] > min(config['fit_t_max'], config['t_max']):
        raise ValueError('fit_t_max must cover sr_start.')
    for key, choices in (('dtype', ('float32', 'float64')),
                         ('integrator', ('euler', 'heun')),
                         ('test_family', ('random', 'ood', 'stress'))):
        if config[key] not in choices:
            raise ValueError(f'{key} must be one of {choices}.')
    if config['test_family'] == 'ood' and config['test_protocols'] > 4:
        raise ValueError('The core repeats OOD protocols beyond four; choose at most four.')
    if config['test_family'] == 'stress' and config['test_protocols'] > 6:
        raise ValueError('The core repeats stress protocols beyond six; choose at most six.')


def find_checkpoint(root, method):
    candidates = sorted(root.glob(f'd_model_*/{method}/model.pt'))
    candidates += sorted(root.glob(f'{method}/model.pt'))
    if root.name == method and (root / 'model.pt').exists():
        candidates.append(root / 'model.pt')
    if len(candidates) != 1:
        raise ValueError(f'Expected one {method} model.pt below {root}, found {len(candidates)}.')
    model = candidates[0].resolve()
    summary = read_json(model.with_name('summary.json'))
    saved = summary.get('training_config', summary['config'])
    if saved.get('load_model') and 'training_config' not in summary:
        raise ValueError(f'Use the original pretraining folder; provenance is ambiguous: {model}')
    if saved.get('fit_mode') != method:
        raise ValueError(f'Checkpoint fit_mode differs from folder name: {model}')
    if saved.get('training_target_method', 'first_order_initial') != 'first_order_initial':
        raise ValueError('This sweep expects first_order_initial checkpoints (anchor is also supported).')
    missing = [key for key in TRAIN_KEYS if key != 'hard_initial_anchor'
               and TRAIN_FLAGS.get(key, key).replace('-', '_') not in saved]
    if missing:
        raise ValueError(f'Checkpoint metadata is missing {missing}: {model}')
    translated = {key: saved[TRAIN_FLAGS.get(key, key).replace('-', '_')]
                  for key in TRAIN_KEYS if key != 'hard_initial_anchor'}
    translated['seed'] = saved['seed']
    # Some early checkpoints omit this flag.
    translated['hard_initial_anchor'] = saved.get('hard_initial_anchor', False)
    return model, translated


def make_cases(bases, parameters, levels, seeds):
    cases = []
    for parameter in ('baseline', *parameters):
        for method, base in bases.items():
            if parameter in WALK_ONLY and method != 'neighborhood_walk':
                continue
            if parameter == 'smooth_weight' and method == 'anchor':
                continue
            if parameter == 'train_points' and method == 'anchor':
                continue  # Repeated copies of one anchor target are not extra data.
            if parameter == 'context_lr' and base['context_updates'] == 0:
                continue
            values = [None] if parameter == 'baseline' else list(dict.fromkeys(levels[parameter]))
            for value in values:
                if parameter != 'baseline' and value == base[parameter]:
                    continue
                config = dict(base)
                if parameter != 'baseline':
                    config[parameter] = value
                validate(config)
                for seed in seeds[method]:
                    case = dict(method=method, seed=seed, parameter=parameter,
                                value=base.get(parameter) if parameter == 'baseline' else value,
                                config=config)
                    case['id'] = f'{method}_{parameter}_{identity(case)}'
                    cases.append(case)
    return cases


def core_command(python, source, config, method, seed, output, flags,
                 checkpoint=None, batch_size=8, checkpoint_every=25):
    training = checkpoint is None
    settings = {k: config[k] for k in TRAIN_KEYS}
    settings.update(seed=seed, fit_mode=method, test_protocols=config['test_protocols'],
                    test_family=config['test_family'], test_field_seed=config['test_field_seed'],
                    training_target_method='first_order_initial', context_batch_size=batch_size,
                    train_sample_count=0, sr_sample_count=0, print_every=25, out=str(output))
    # A load-model call uses the evaluation grid without changing saved training data.
    settings['train_points'] = config['train_points'] if training else config['sr_points']
    settings.update(sr_reg=config['sr_reg'], sr_rcond=config['sr_rcond'],
                    integrator=config['integrator'])
    if '--sr-start-time' in flags:
        settings['sr_start'] = config['sr_start']
    if '--sr-optimizer-steps' in flags:
        settings.update(context_updates=0 if training else config['context_updates'],
                        context_lr=config['context_lr'], sr_optimizer_checkpoint_every=500)
    if training:
        settings.update(skip_rollout=True, save_model=True)
        if '--checkpoint-every' in flags:
            settings['checkpoint_every'] = checkpoint_every
    else:
        settings['load_model'] = str(checkpoint)
        if '--resume-rollouts' in flags:
            settings['resume_rollouts'] = True
    command = [python, '-u', str(source)]
    for key, value in settings.items():
        flag = '--' + TRAIN_FLAGS.get(key, SR_FLAGS.get(key, key.replace('_', '-')))
        if isinstance(value, bool) and not value:
            continue
        if flag not in flags:
            raise ValueError(f'The selected core does not support {flag}: {source}')
        command.append(flag)
        if not isinstance(value, bool):
            command.append(str(value))
    return command


def metrics(folder, config):
    """Use physical-time means so a denser grid does not reweight the score."""
    import numpy as np

    summary = read_json(folder / 'summary.json')
    if len(summary['tests']) != config['test_protocols']:
        raise ValueError(f'Incomplete tests in {folder}')
    rows = []
    with np.load(folder / 'results.npz', allow_pickle=False) as data:
        times = data['times'] if 'times' in data else np.linspace(0, config['t_max'], config['sr_points'])
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError(f'Invalid time grid in {folder}')
        for q in range(config['test_protocols']):
            fidelity = data[f'gfid_{q}']
            if fidelity.shape != times.shape or not np.all(np.isfinite(fidelity)):
                raise ValueError(f'Invalid fidelity in {folder}, test {q}')
            if np.min(fidelity) < -1e-5 or np.max(fidelity) > 1 + 1e-5:
                raise ValueError(f'Fidelity outside [0,1] in {folder}')
            if not math.isclose(float(fidelity[-1]), summary['tests'][q]['final_global_fid'], abs_tol=1e-9):
                raise ValueError(f'Summary/array mismatch in {folder}')
            switch = config['sr_start']
            active_times = np.r_[switch, times[times > switch]]
            active_fid = np.interp(active_times, times, fidelity)
            integral = getattr(np, 'trapezoid', None) or np.trapz
            rows.append(dict(test=q, final_fidelity=float(fidelity[-1]),
                             mean_sr_fidelity=float(integral(active_fid, active_times) / (times[-1] - switch)),
                             initial_fidelity=float(fidelity[0]),
                             switch_fidelity=float(active_fid[0]), min_fidelity=float(fidelity.min())))
    return {key: statistics.mean(row[key] for row in rows) for key in rows[0] if key != 'test'}, rows


def write_csv(path, rows, columns):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(stream.getvalue(), encoding='utf-8')


def summarize(root, plan, metric='final_fidelity'):
    rows = []
    for case in plan['cases']:
        folder = root / 'cases' / case['id']
        if not (folder / 'complete.json').exists():
            continue
        saved = read_json(folder / 'complete.json')
        # Detect edited results before including a cached measurement in a ranking.
        if any(digest(folder / name) != sha for name, sha in saved['evidence'].items()):
            raise ValueError(f'Saved evidence changed: {folder}')
        rows.append(dict(case_id=case['id'], method=case['method'], seed=case['seed'],
                         parameter=case['parameter'], value=case['value'],
                         **saved['metrics'], elapsed_seconds=saved['elapsed_seconds']))
    baselines = {(row['method'], row['seed']): row for row in rows if row['parameter'] == 'baseline'}
    paired = []
    for row in rows:
        baseline = baselines.get((row['method'], row['seed']))
        if row['parameter'] != 'baseline' and baseline:
            paired.append(dict(row, delta_pp=100 * (row[metric] - baseline[metric])))
    grouped = {}
    for row in paired:
        grouped.setdefault((row['method'], row['parameter'], row['value']), []).append(row['delta_pp'])
    effects = [dict(method=key[0], parameter=key[1], value=key[2],
                    paired_seeds=len(values), mean_delta_pp=statistics.mean(values),
                    sd_delta_pp=statistics.stdev(values) if len(values) > 1 else None)
               for key, values in grouped.items()]
    ranking = []
    for method in plan['methods']:
        parameters = set(row['parameter'] for row in effects if row['method'] == method)
        for parameter in parameters:
            levels = [row for row in effects if row['method'] == method and row['parameter'] == parameter]
            expected = [c for c in plan['cases'] if c['method'] == method and c['parameter'] == parameter]
            observed = [r for r in paired if r['method'] == method and r['parameter'] == parameter]
            ranking.append(dict(method=method, parameter=parameter,
                                mean_abs_effect_pp=statistics.mean(abs(row['mean_delta_pp']) for row in levels),
                                max_abs_effect_pp=max(abs(row['mean_delta_pp']) for row in levels),
                                best_delta_pp=max(row['mean_delta_pp'] for row in levels),
                                completed_pairs=len(observed), planned_pairs=len(expected),
                                complete=len(observed) == len(expected)))
    ranking.sort(key=lambda row: (row['method'], -row['mean_abs_effect_pp'], row['parameter']))
    write_csv(root / 'results.csv', rows, ('case_id', 'method', 'seed', 'parameter', 'value',
              'final_fidelity', 'mean_sr_fidelity', 'initial_fidelity', 'switch_fidelity',
              'min_fidelity', 'elapsed_seconds'))
    write_csv(root / 'effects.csv', effects, ('method', 'parameter', 'value', 'paired_seeds',
                                            'mean_delta_pp', 'sd_delta_pp'))
    write_csv(root / 'ranking.csv', ranking, ('method', 'parameter', 'mean_abs_effect_pp',
              'max_abs_effect_pp', 'best_delta_pp', 'completed_pairs', 'planned_pairs', 'complete'))
    lines = [f'# Fidelity sensitivity: {metric}', '',
             f'Completed {len(rows)} / {len(plan["cases"])} rollout cases.', '',
             'Ranking score: mean absolute paired fidelity change in percentage points,',
             'averaged across the tested nonbaseline levels after averaging paired seeds.',
             'Scores depend on the chosen ranges. Incomplete rows are provisional.', '',
             '| Method | Parameter | Effect (pp) | Best change (pp) | Pairs |',
             '|---|---|---:|---:|---:|']
    for row in ranking:
        lines.append(f'| {row["method"]} | {row["parameter"]} | {row["mean_abs_effect_pp"]:.4f} | '
                     f'{row["best_delta_pp"]:+.4f} | {row["completed_pairs"]}/{row["planned_pairs"]} |')
    lines += ['', 'This is local one-at-a-time sensitivity, not a global importance estimate.',
              'Interactions are not measured. A single seed/test cannot establish generalization.',
              'SR grid changes also change midpoint reference and sampled-drive discretization.',
              'Mean SR fidelity is integrated over physical time; final fidelity is the default rank metric.',
              'See effects.csv for signed changes and seed variability; results.csv has absolute scores.']
    (root / 'sensitivity_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if ranking:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        methods = [m for m in plan['methods'] if any(r['method'] == m for r in ranking)]
        fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), max(3.5, len(plan['parameters']) * .32 + 1.5)), squeeze=False)
        for ax, method in zip(axes[0], methods):
            subset = [r for r in ranking if r['method'] == method][::-1]
            ax.barh([r['parameter'] + ('' if r['complete'] else ' *') for r in subset],
                    [r['mean_abs_effect_pp'] for r in subset], color='#336e9f')
            ax.set_title(method)
            ax.set_xlabel('Mean absolute paired change (percentage points)')
        fig.suptitle(f'Fidelity sensitivity: {metric} (* incomplete)')
        fig.tight_layout()
        fig.savefig(root / 'sensitivity.png', dpi=180)
        plt.close(fig)
    return len(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Settings for --set: ' + ', '.join(DEFAULTS) + '\nParameters for --params/--values: ' + ', '.join(LEVELS))
    parser.add_argument('--suite', choices=SUITES,
        help='Default: all (model + initial pretraining + SR), or sr when --checkpoints is supplied.')
    parser.add_argument('--params', nargs='+', choices=LEVELS, help='Override the suite parameter list.')
    parser.add_argument('--set', dest='settings', action='append', default=[], metavar='KEY=VALUE', help='Override one baseline setting; repeatable.')
    parser.add_argument('--values', action='append', default=[], metavar='KEY=V1,V2', help='Override the tested levels; repeatable.')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--seeds', type=int, nargs='+', help='Paired initialization seeds (default: 42; inherited with --checkpoints).')
    parser.add_argument('--checkpoints', type=Path, help='Reuse this existing run for SR/refinement sweeps; no decoder training.')
    parser.add_argument('--core', type=Path, help='Numerical core; auto-detects context_sr.py or context_sr_explore_torch.py.')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'fidelity_sensitivity')
    parser.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--context-batch-size', type=int, default=8)
    parser.add_argument('--checkpoint-every', type=int, default=25)
    parser.add_argument('--metric', choices=('final_fidelity', 'mean_sr_fidelity'), default='final_fidelity')
    parser.add_argument('--execute', action='store_true', help='Actually run the saved plan; omitted means plan only.')
    parser.add_argument('--summarize', action='store_true', help='Rebuild tables/plot from completed cases; no computation.')
    parser.add_argument('--max-runs', type=int, help='Execute at most this many unfinished rollout cases this invocation.')
    parser.add_argument('--smoke', action='store_true', help='Tiny two-spin check of initial pretraining and SR perturbations.')
    return parser.parse_args(argv)


def build_plan(args):
    source = args.core or next((ROOT / 'code' / name for name in ('context_sr.py', 'context_sr_explore_torch.py')
                               if (ROOT / 'code' / name).is_file()), None)
    if source is None or not source.is_file():
        raise ValueError('Cannot find numerical core; use --core PATH.')
    source = source.resolve()
    flags = supported_flags(source)
    base = dict(DEFAULTS)
    legacy = '--sr-start-time' not in flags
    if legacy:
        base['sr_start'] = 0.0
    suite = args.suite or ('sr' if args.checkpoints else 'all')
    parameters = list(dict.fromkeys(args.params or SUITES[suite]))
    levels = {key: list(value) for key, value in LEVELS.items()}
    methods = list(dict.fromkeys(args.methods))
    if args.smoke:
        if args.checkpoints:
            raise ValueError('--smoke creates a tiny independent model; omit --checkpoints.')
        base.update(Lx=2, Ly=1, d_model=4, ctx_tokens=1, num_heads=1, num_layers=1,
                    train_points=3, train_updates=2, sr_points=3, t_max=0.2)
        methods, parameters = ['trajectory'], ['train_lr', 'sr_reg']
        levels['train_lr'] = [0.002, 0.004]
        levels['sr_reg'] = [0.03, 0.1]
    overrides = assignments(args.settings)
    base.update(overrides)
    levels.update(assignments(args.values, ranges=True))
    if args.threads < 1 or min(args.context_batch_size, args.checkpoint_every) < 0:
        raise ValueError('Threads must be positive; batch/checkpoint counts must be nonnegative.')
    if args.max_runs is not None and args.max_runs < 1:
        raise ValueError('--max-runs must be positive.')
    if args.seeds is not None and (min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
        raise ValueError('Seeds must be distinct and nonnegative.')
    bases, seeds, checkpoints = {}, {}, {}
    for method in methods:
        config = dict(base)
        if args.checkpoints:
            if any(key in TRAIN_KEYS for key in parameters):
                raise ValueError('Model/training sweeps need new pretraining; omit --checkpoints or choose SR parameters.')
            model, inherited = find_checkpoint(args.checkpoints.resolve(), method)
            seed = inherited.pop('seed')
            for key in TRAIN_KEYS:
                if key in overrides and overrides[key] != inherited[key]:
                    raise ValueError(f'--set {key} conflicts with the frozen {method} checkpoint.')
            config.update(inherited)
            if args.seeds is not None and args.seeds != [seed]:
                raise ValueError(f'Checkpoint seed is {seed}; new seeds require new pretrained models.')
            checkpoints[method] = dict(path=str(model), sha256=digest(model))
            seeds[method] = [seed]
        else:
            seeds[method] = args.seeds if args.seeds is not None else [42]
        validate(config)
        if legacy and config['sr_start'] != 0:
            raise ValueError('This core has no delayed SR. Use context_sr.py or --set sr_start=0.')
        if '--sr-optimizer-steps' not in flags and (config['context_updates'] or any(p in SUITES['refinement'] for p in parameters)):
            raise ValueError('Context refinement requires the newer context_sr.py implementation.')
        bases[method] = config
    if 'context_lr' in parameters and all(c['context_updates'] == 0 for c in bases.values()):
        raise ValueError('context_lr needs a positive baseline: e.g. --set context_updates=500.')
    cases = make_cases(bases, parameters, levels, seeds)
    unused = [p for p in parameters if not any(c['parameter'] == p for c in cases)]
    if unused and args.params:
        raise ValueError('No nonbaseline cases for ' + ', '.join(unused)
                         + '; check the selected methods and --values.')
    parameters = [p for p in parameters if p not in unused]
    for case in cases:
        core_command(sys.executable, source, case['config'], case['method'], case['seed'],
                     Path('case'), flags, Path('model.pt'), args.context_batch_size, args.checkpoint_every)
    return dict(version=1, core=str(source), core_sha256=digest(source), legacy_sr_from_zero=legacy,
                methods=methods, parameters=parameters, levels={p: levels[p] for p in parameters},
                bases=bases, seeds=seeds, checkpoints=checkpoints, cases=cases,
                threads=args.threads, context_batch_size=args.context_batch_size,
                checkpoint_every=args.checkpoint_every), flags


def training_location(root, case):
    config = case['config']
    # Ignore penalties irrelevant to the chosen training method when caching models.
    selected = {key: config[key] for key in TRAIN_KEYS}
    if case['method'] != 'neighborhood_walk':
        for key in WALK_ONLY:
            selected.pop(key)
    if case['method'] == 'anchor':
        selected.pop('smooth_weight')
    key = identity(dict(config=selected, method=case['method'], seed=case['seed']))
    return root / 'training' / f'{case["method"]}_{key}'


def run_child(command, folder, env):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'last_command.json', command)
    with (folder / 'run.log').open('a', encoding='utf-8') as log:
        log.write('\nCOMMAND ' + json.dumps(command) + '\n')
        log.flush()
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)


def main(argv=None):
    args = parse_args(argv)
    root = args.out.resolve()
    if args.summarize:
        count = summarize(root, read_json(root / 'sweep_plan.json'), args.metric)
        print(f'Summarized {count} completed cases: {root / "sensitivity_report.md"}')
        return
    plan, flags = build_plan(args)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'sweep_plan.json'
    if manifest.exists() and read_json(manifest) != plan:
        raise ValueError('Output contains a different plan or source version. Choose another --out folder.')
    write_json(manifest, plan)
    training_jobs = {} if plan['checkpoints'] else {
        str(training_location(root, case)): case['config']['train_updates'] for case in plan['cases']}
    print(f'Plan: {len(plan["cases"])} rollout cases, {len(training_jobs)} unique new pretrained models; '
          f'{sum(training_jobs.values()):,} pretraining optimizer updates.', flush=True)
    print('Stages: train each distinct model/context path, then freeze the decoder for SR.'
          if training_jobs else 'Stages: reuse supplied pretrained models, then run frozen-decoder SR.')
    total_inner = 0
    for case in plan['cases']:
        config = case['config']
        # Exact count for a uniform grid with the switch inserted when necessary.
        intervals = config['sr_points'] - 1 - math.floor(config['sr_start'] / config['t_max'] * (config['sr_points'] - 1) + 1e-12)
        total_inner += intervals * config['context_updates'] * config['test_protocols']
    print(f'Context optimizer budget: {total_inner:,} updates across all cases (per active interval).')
    if plan['legacy_sr_from_zero']:
        print('Legacy GitHub core: SR starts at t=0; it does not support learned-path warmup.')
    for case in plan['cases']:
        print(f'  {case["method"]:18} seed={case["seed"]} {case["parameter"]}={case["value"]}')
    print(f'Plan saved: {manifest}', flush=True)
    if not args.execute:
        print('Plan only. Add --execute to run; repeat the identical command to resume.')
        return
    snapshot = root / 'code_snapshot' / Path(plan['core']).name
    snapshot.parent.mkdir(exist_ok=True)
    if snapshot.exists() and digest(snapshot) != plan['core_sha256']:
        raise ValueError('Captured core changed; restore it before resuming.')
    if not snapshot.exists():
        snapshot.write_bytes(Path(plan['core']).read_bytes())
    env = os.environ.copy()
    env.update({key: str(args.threads) for key in ('TORCH_NUM_THREADS', 'OMP_NUM_THREADS',
               'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env['MPLBACKEND'] = 'Agg'
    status_path = root / 'status.json'
    started = 0
    try:
        for index, case in enumerate(plan['cases']):
            folder = root / 'cases' / case['id']
            if (folder / 'complete.json').exists():
                continue
            if args.max_runs is not None and started >= args.max_runs:
                break
            started += 1
            begin = time.monotonic()
            config, method, seed = case['config'], case['method'], case['seed']
            print(f'[{index+1}/{len(plan["cases"])}] {method}, seed {seed}, {case["parameter"]}={case["value"]}', flush=True)
            write_json(status_path, dict(state='running', case=case['id'], pid=os.getpid(),
                                         updated_at=datetime.now(timezone.utc).isoformat()))
            if plan['checkpoints']:
                source = plan['checkpoints'][method]
                checkpoint = Path(source['path'])
                if digest(checkpoint) != source['sha256']:
                    raise ValueError(f'Source checkpoint changed: {checkpoint}')
            else:
                train_dir = training_location(root, case)
                checkpoint = train_dir / 'model.pt'
                ready = train_dir / 'complete.json'
                if ready.exists():
                    if digest(checkpoint) != read_json(ready)['sha256']:
                        raise ValueError(f'Cached pretrained model changed: {checkpoint}')
                else:
                    command = core_command(sys.executable, snapshot, config, method, seed, train_dir,
                                           flags, batch_size=args.context_batch_size, checkpoint_every=args.checkpoint_every)
                    recovery = train_dir / 'training_checkpoint.pt'
                    if recovery.exists() and '--resume-training' in flags:
                        command += ['--resume-training', str(recovery)]
                    run_child(command, train_dir, env)
                    saved = read_json(train_dir / 'summary.json')
                    if saved['tests'] or not (train_dir / 'results.npz').exists():
                        raise ValueError(f'Invalid train-only output: {train_dir}')
                    write_json(ready, dict(sha256=digest(checkpoint)))
            before = digest(checkpoint)
            command = core_command(sys.executable, snapshot, config, method, seed, folder, flags,
                                   checkpoint, args.context_batch_size, args.checkpoint_every)
            run_child(command, folder, env)
            if digest(checkpoint) != before:
                raise ValueError(f'Frozen source checkpoint changed during rollout: {checkpoint}')
            measured, protocols = metrics(folder, config)
            write_json(folder / 'complete.json', dict(metrics=measured, protocols=protocols,
                       checkpoint=str(checkpoint), checkpoint_sha256=before,
                       elapsed_seconds=time.monotonic() - begin,
                       evidence={name: digest(folder / name) for name in ('summary.json', 'results.npz')}))
            summarize(root, plan, args.metric)
            print(f'  Final fidelity {measured["final_fidelity"]:.6f}; '
                  f'time-mean SR fidelity {measured["mean_sr_fidelity"]:.6f}', flush=True)
        completed = summarize(root, plan, args.metric)
        write_json(status_path, dict(state='complete' if completed == len(plan['cases']) else 'paused',
                                     completed=completed, total=len(plan['cases']),
                                     updated_at=datetime.now(timezone.utc).isoformat()))
        print(f'{completed}/{len(plan["cases"])} complete. Results: {root / "sensitivity_report.md"}')
    except (Exception, KeyboardInterrupt) as error:
        write_json(status_path, dict(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                                     error=str(error), updated_at=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))

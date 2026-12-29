"""Validate the completed delayed-SR comparison and create report data and figures."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    ('trajectory', 'Trajectory', '#d97918'),
    ('anchor', 'Anchor', '#2874b5'),
    ('neighborhood_walk', 'Neighborhood walk', '#33834a'),
)
PROTOCOLS = ('Gaussian pulse', 'Tanh ramp', 'Chirped drive', 'Narrow pulse')
SR_DEFAULTS = dict(sr_optimizer_steps=0,sr_optimizer_lr=2e-3)
COMMON_KEYS = ('Lx', 'Ly', 't_steps', 't_max', 'd_model', 'num_heads', 'num_layers',
               'ctx_tokens', 'train_protocols', 'test_protocols', 'steps', 'fit_t_max',
               'training_target_method', 'seed', 'n_modes', 'field_seed', 'test_field_seed',
               'test_family', 'sr_start_time', 'sr_reg', 'sr_rcond', 'integrator',
               'dtype', 'hard_initial_anchor', 'train_sample_count', 'sr_sample_count',
               'lr', 'smooth_weight', 'ctx_l2_weight', 'context_batch_size', 'sr_optimizer_steps', 'sr_optimizer_lr')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_path(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_completed(run_root, methods=METHODS, model_width=12):
    datasets = []
    reference = None
    for mode, label, color in methods:
        folder = run_root / f'd_model_{model_width:02d}' / mode
        paths = [folder / name for name in ('summary.json', 'results.npz', 'model.pt', 'command.json', 'run.log')]
        require(all(path.exists() for path in paths), f'{label} has not finished or is missing an output.')
        summary = json.loads(paths[0].read_text(encoding='utf-8'))
        require(bool(summary.get('tests')),f'{label}: pretraining-only output; run the sr or refine stage first.')
        cfg = summary['config']
        for key,value in SR_DEFAULTS.items():
            cfg.setdefault(key,value)
        common = {key: cfg[key] for key in COMMON_KEYS}
        if reference is None:
            reference = common
        require(common == reference, f'{label}: comparison settings differ across methods.')
        require(cfg['fit_mode'] == mode, f'{label}: method/config mismatch.')
        with np.load(paths[1]) as archive:
            data = {key: archive[key] for key in archive.files}
        times = data['times']
        start = cfg['sr_start_time']
        require(float(data['sr_start_time']) == start, f'{label}: saved SR switch disagrees with config.')
        checkpoint = torch.load(paths[2], map_location='cpu', weights_only=False)
        training_config = summary.get('training_config', checkpoint.get('training_config', checkpoint.get('args',cfg)))
        learned_paths = checkpoint['contexts'].detach().cpu().numpy()
        learned_times = np.asarray(checkpoint['train_times'])
        require(training_config['t_steps'] == len(learned_times), f'{label}: training-grid provenance disagrees.')
        training_source = summary.get('training_source')
        reused_weights_verified = False
        if training_source:
            source = Path(training_source)
            require(source.is_file(), f'{label}: original trained checkpoint is missing.')
            require(digest(source) == summary['training_checkpoint_sha256'], f'{label}: original checkpoint has changed.')
            original = torch.load(source, map_location='cpu', weights_only=False)
            require(checkpoint['model'].keys() == original['model'].keys(), f'{label}: copied model keys differ.')
            require(all(torch.equal(value, original['model'][key]) for key,value in checkpoint['model'].items()),
                    f'{label}: reused decoder weights have changed.')
            require(torch.equal(checkpoint['contexts'], original['contexts']), f'{label}: reused training contexts have changed.')
            require(np.array_equal(data['fit_hist'], original['fit_hist']), f'{label}: reused training history has changed.')
            reused_weights_verified = True
        indices = np.flatnonzero(times == start)
        require(len(indices) == 1, f'{label}: exact SR switch is missing or duplicated.')
        switch = int(indices[0])
        require(np.all(np.diff(times) > 0), f'{label}: time grid is not increasing.')
        active = times[:-1] >= start
        require(active.any(), f'{label}: no SR intervals.')
        require(len(data['fit_hist']) == cfg['steps'], f'{label}: training did not finish.')
        require(len(summary['tests']) == cfg['test_protocols'], f'{label}: missing test summaries.')
        fidelity = np.stack([data[f'gfid_{q}'] for q in range(cfg['test_protocols'])])
        require(fidelity.shape == (cfg['test_protocols'], len(times)), f'{label}: fidelity dimensions differ.')
        require(np.isfinite(fidelity).all(), f'{label}: nonfinite fidelity.')
        require(fidelity.min() >= -1e-6 and fidelity.max() <= 1 + 1e-5, f'{label}: invalid fidelity range.')
        require(np.isclose(fidelity[:, -1].mean(), summary['avg_test_final_global']), f'{label}: summary final fidelity disagrees.')
        require(np.isclose(fidelity.mean(), summary['avg_test_mean_global']), f'{label}: summary mean fidelity disagrees.')
        require(np.isclose(data['train_fid'].mean(), summary['oracle_mean']), f'{label}: training summary disagrees.')
        coverage = []
        ranks = []
        distances = []
        for q, test in enumerate(summary['tests']):
            require(np.array_equal(data[f'sr_active_{q}'], active), f'{label}: SR active during warmup.')
            require(test['warmup_training_protocol'] == q % cfg['train_protocols'], f'{label}: warmup mapping differs.')
            require(np.isclose(fidelity[q, switch], test['sr_start_fid']), f'{label}: switch fidelity disagrees.')
            require(np.isclose(fidelity[q, switch:].mean(), test['mean_sr_global_fid']), f'{label}: post-switch mean disagrees.')
            cov = data[f'coverage_{q}']
            rank = data[f'rank_{q}']
            require(np.isnan(cov[~active]).all() and np.isnan(rank[~active]).all(), f'{label}: warmup has SR diagnostics.')
            require(np.isfinite(cov[active]).all() and np.isfinite(rank[active]).all(), f'{label}: SR diagnostics are nonfinite.')
            require(np.isclose(cov[active].mean(), test['mean_coverage_opt']), f'{label}: coverage summary disagrees.')
            contexts = data[f'M_{q}']
            require(np.isfinite(contexts).all(), f'{label}: nonfinite context trajectory.')
            require(np.isfinite(data[f'Mdot_{q}']).all(), f'{label}: nonfinite context velocity.')
            require(np.isclose(data[f'lfid_{q}'][active].mean(), test['mean_local_fid']), f'{label}: local fidelity summary disagrees.')
            if cfg['sr_optimizer_steps']:
                updates=data[f'optimizer_updates_{q}']
                require(np.array_equal(updates,np.where(active,cfg['sr_optimizer_steps'],0)),
                        f'{label}: context optimizer update counts disagree with the requested budget.')
                require(int(updates.sum()) == test['sr_optimizer_updates'], f'{label}: optimizer summary disagrees.')
                before=data[f'projection_initial_fidelity_{q}']; after=data[f'projection_final_fidelity_{q}']
                require(np.isfinite(before[active]).all() and np.isfinite(after[active]).all(),
                        f'{label}: nonfinite local projection fidelity.')
                require(np.isnan(before[~active]).all() and np.isnan(after[~active]).all(),
                        f'{label}: context optimization ran during warmup.')
                require(np.all(after[active] >= before[active]-1e-12), f'{label}: best-iterate projection degraded its SR proposal.')
            path = learned_paths[q % len(learned_paths)]
            for index in range(switch + 1):
                time = times[index]
                if np.all(learned_times == learned_times[0]):
                    expected = path[0]
                else:
                    require(learned_times[0] <= time <= learned_times[-1] + 1e-12,
                            f'{label}: warmup extends beyond learned physical times.')
                    right = int(np.searchsorted(learned_times, time, side='right'))
                    if right == 0:
                        expected = path[0]
                    elif right == len(learned_times):
                        expected = path[-1]
                    else:
                        fraction = (time - learned_times[right - 1]) / (learned_times[right] - learned_times[right - 1])
                        expected = (1 - fraction) * path[right - 1] + fraction * path[right]
                require(np.allclose(contexts[index], expected, rtol=1e-5, atol=1e-6),
                        f'{label}: actual warmup differs from the checkpoint path at t={time:g}.')
            distance = np.linalg.norm((contexts - contexts[0]).reshape(len(times), -1), axis=1)
            if mode == 'neighborhood_walk':
                require(distance[:switch + 1].max() <= cfg['neighborhood_radius'] + 1e-5,
                        'Neighborhood warmup exceeds its training radius.')
            if mode == 'anchor':
                require(np.allclose(contexts[:switch + 1], contexts[0]), 'Anchor moved during warmup.')
            coverage.append(cov[active])
            ranks.append(rank[active])
            distances.append(distance)
        coverage, ranks, distances = map(np.stack, (coverage, ranks, distances))
        integrate = getattr(np, 'trapezoid', None) or np.trapz
        time_means = integrate(fidelity[:, switch:], times[switch:], axis=1) / (times[-1] - start)
        log_text = paths[-1].read_text(encoding='utf-8')
        seconds = re.search(r'^fit seconds ([0-9.eE+-]+)', log_text, flags=re.MULTILINE)
        started_tests=re.findall(r'^rollout test (\d+)',log_text,flags=re.MULTILINE)
        cached_tests=re.findall(r'^Reused saved rollout test (\d+)',log_text,flags=re.MULTILINE)
        row = dict(
            method=mode, label=label,
            fresh_sr_tests=len(set(started_tests)-set(cached_tests)),
            cached_sr_tests=len(set(cached_tests)),
            sr_start_attempts=len(started_tests),
            partial_sr_resumes=len(re.findall(r'^Resumed partial SR test ',log_text,flags=re.MULTILINE)),
            pretraining_logged=bool(re.search(r'^(?:fit|anchor|neighborhood_walk)\s+\d+|^fit seconds ',log_text,flags=re.MULTILINE)),
            decoder_parameters=sum(value.numel() for name,value in checkpoint['model'].items() if name != 'm0'),
            training_time_points=len(learned_times), training_source=training_source,
            reused_weights_verified=reused_weights_verified,
            training_mean=summary['oracle_mean'], training_worst=summary['oracle_worst'],
            switch_mean=float(fidelity[:, switch].mean()),
            post_sr_grid_mean=float(fidelity[:, switch:].mean()),
            post_sr_time_mean=float(time_means.mean()),
            full_grid_mean=float(fidelity.mean()), final_mean=float(fidelity[:, -1].mean()),
            final_min=float(fidelity[:, -1].min()), final_max=float(fidelity[:, -1].max()),
            final_protocol_sd=float(fidelity[:, -1].std(ddof=1)) if cfg['test_protocols'] > 1 else None,
            coverage_opt_mean=float(coverage.mean()),
            coverage_regularized_mean=float(np.mean([test['mean_coverage'] for test in summary['tests']])),
            local_sr_mean=float(np.mean([test['mean_local_fid'] for test in summary['tests']])),
            rank_median=float(np.median(ranks)),
            max_context_displacement=float(distances.max()),
            mean_switch_displacement=float(distances[:, switch].mean()),
            fit_wall_seconds=float(seconds.group(1)) if seconds else None,
            protocols=[dict(protocol=q, name=PROTOCOLS[q % len(PROTOCOLS)], switch=float(fidelity[q, switch]),
                            final=float(fidelity[q, -1]), post_sr_time_mean=float(time_means[q]))
                       for q in range(cfg['test_protocols'])],
        )
        evidence = [dict(path=relative_path(path), sha256=digest(path)) for path in paths]
        datasets.append(dict(row=row, config=cfg, summary=summary, data=data, times=times,
                             training_config=training_config,
                             active=active, switch=switch, fidelity=fidelity, coverage=coverage,
                             distances=distances, color=color, label=label, evidence=evidence))
    require(all(np.array_equal(datasets[0]['times'], item['times']) for item in datasets), 'Methods have different rollout time grids.')
    require(all(np.array_equal(datasets[0]['data']['test_fields'], item['data']['test_fields']) for item in datasets), 'Methods have different OOD fields.')
    require(all(np.array_equal(datasets[0]['data']['train_fields'], item['data']['train_fields']) for item in datasets), 'Methods have different training fields.')
    return datasets


def save_figures(datasets, out):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    start = datasets[0]['config']['sr_start_time']
    fig, ax = plt.subplots(figsize=(8.2, 3.7), layout='constrained')
    for item in datasets:
        values, times = item['fidelity'], item['times']
        ax.plot(times, values.mean(axis=0), color=item['color'], linewidth=2, label=item['label'])
        ax.fill_between(times, values.min(axis=0), values.max(axis=0), color=item['color'], alpha=0.10)
    ax.axvspan(0, start, color='0.92', zorder=0)
    ax.axvline(start, color='0.3', linestyle='--', linewidth=1)
    ax.text(start + 0.015, 0.06, 'SR starts', fontsize=9, color='0.25')
    ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel='Physical time t', ylabel='State fidelity to exact dynamics')
    ax.legend(loc='upper right', frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(out / 'mean_fidelity.png', dpi=200)
    fig.savefig(out.parent / 'fidelity_comparison.png', dpi=200)
    fig.savefig(out / 'mean_fidelity.svg')
    plt.close(fig)

    ntests = datasets[0]['config']['test_protocols']
    ncols = min(ntests, 2)
    nrows = (ntests + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.2, 3.7 if nrows == 1 else 2.9*nrows),
                             sharex=True, sharey=True, layout='constrained', squeeze=False)
    for q, ax in enumerate(axes.flat):
        if q >= ntests:
            ax.set_visible(False)
            continue
        for item in datasets:
            ax.plot(item['times'], item['fidelity'][q], color=item['color'], linewidth=1.9, label=item['label'])
        ax.axvspan(0, start, color='0.93', zorder=0)
        ax.axvline(start, color='0.4', linestyle='--', linewidth=0.8)
        ax.set_title(f'Test {q}: {PROTOCOLS[q % len(PROTOCOLS)]}', fontsize=10)
        ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel='Physical time t', ylabel='State fidelity')
        ax.grid(alpha=0.2)
    axes[0, 0].legend(loc='lower left', fontsize=8, frameon=False)
    fig.savefig(out / 'protocol_fidelity.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout='constrained')
    for item in datasets:
        interval_midpoints = (item['times'][:-1] + item['times'][1:]) / 2
        axes[0].plot(interval_midpoints[item['active']], item['coverage'].mean(axis=0),
                     color=item['color'], linewidth=1.8, label=item['label'])
        axes[1].plot(item['times'], item['distances'].mean(axis=0), color=item['color'], linewidth=1.8)
    axes[0].set(xlim=(start, 1), ylim=(0, 1.025), xlabel='Physical time t', ylabel='Optimal tangent coverage')
    axes[0].legend(loc='best', fontsize=8, frameon=False)
    axes[1].axvline(start, color='0.4', linestyle='--', linewidth=0.8)
    axes[1].axhline(datasets[2]['config']['neighborhood_radius'], color=datasets[2]['color'], linestyle=':', linewidth=1,
                    label='Neighborhood training radius')
    axes[1].set(xlim=(0, 1), xlabel='Physical time t', ylabel='Mean context displacement from M0')
    axes[1].legend(loc='best', fontsize=7, frameon=False)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(out / 'geometry_diagnostics.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', '--runs-root', dest='runs_root', type=Path, required=True)
    parser.add_argument('--d-model', type=int, help='Inferred from the run manifest when omitted.')
    parser.add_argument('--baseline', type=Path, help='Explicit completed report-data baseline for a matched comparison.')
    parser.add_argument('--check-completed', action='store_true',
                        help='Validate completed methods without writing a report or figures.')
    args = parser.parse_args()
    run_root = args.runs_root.resolve()
    if args.d_model is None:
        manifest_path=run_root/'run_manifest.json'
        if not manifest_path.exists():
            parser.error('Use --d-model when the run has no run_manifest.json.')
        args.d_model=json.loads(manifest_path.read_text(encoding='utf-8-sig'))['d_model']
    methods = METHODS
    if args.check_completed:
        methods = tuple(method for method in METHODS
                        if (run_root / f'd_model_{args.d_model:02d}' / method[0] / 'results.npz').exists())
        require(methods, 'No completed method outputs to validate.')
    datasets = load_completed(run_root, methods, args.d_model)
    if args.check_completed:
        print('Validated saved arrays, summaries, settings, fields, and checkpoint warmup paths: '
              + ', '.join(item['label'] for item in datasets))
        return
    output = run_root / 'report_figures'
    output.mkdir(exist_ok=True)
    save_figures(datasets, output)
    common = {key: datasets[0]['config'][key] for key in COMMON_KEYS}
    training_settings = {key: datasets[0]['training_config'].get(key,SR_DEFAULTS.get(key,common[key])) for key in COMMON_KEYS}
    require(all({key:item['training_config'].get(key,SR_DEFAULTS.get(key,item['config'][key])) for key in COMMON_KEYS} == training_settings
                for item in datasets), 'Methods have different original training settings.')
    manifest_path = run_root / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'threads': 1}
    report = dict(
        generated=datetime.now(timezone.utc).isoformat(),
        runtime=dict(python=sys.version.split()[0], numpy=np.__version__,
                     matplotlib=matplotlib.__version__, torch=version('torch'), training_threads=manifest['threads']),
        settings=common, rows=[item['row'] for item in datasets],
        training_settings=training_settings,
        reused_training=bool(manifest.get('reuse_trained_from')),
        checks=dict(all_methods_complete=True, matching_settings=True, matching_fields=True,
                    exact_switch_present=True, no_sr_during_warmup=True, summaries_match_arrays=True,
                    warmup_matches_checkpoint=True,
                    reused_checkpoints_unchanged=all(item['row']['reused_weights_verified'] for item in datasets)
                        if manifest.get('reuse_trained_from') else None,
                    fresh_sr_rollouts=all(item['row']['fresh_sr_tests'] >= common['test_protocols']
                                          and item['row']['cached_sr_tests'] == 0 for item in datasets),
                    no_new_pretraining=all(not item['row']['pretraining_logged'] for item in datasets)
                        if manifest.get('reuse_trained_from') else False,
                    finite_rollout_data=True, completed_training_updates=common['steps'],
                    sr_optimizer_updates_verified=True,
                    sr_optimizer_updates_total=common['sr_optimizer_steps']*int(datasets[0]['active'].sum())*common['test_protocols']*len(datasets),
                    rollout_samples=len(datasets[0]['times']), sr_intervals=int(datasets[0]['active'].sum())),
        figures=[relative_path(output / name) for name in
                 ('mean_fidelity.png', 'protocol_fidelity.png', 'geometry_diagnostics.png')],
        evidence=[entry for item in datasets for entry in item['evidence']],
        source_hashes={relative_path(path): digest(path) for path in
                       (ROOT / 'code' / 'context_sr.py', ROOT / 'code' / 'run_experiment.py',
                        ROOT / 'code' / 'test_sr.py', ROOT / 'code' / 'make_report.py', Path(__file__).resolve())},
    )
    snapshot=run_root/'code_snapshot'/'context_sr.py'
    if not snapshot.exists():
        snapshot=run_root/'code_snapshot'/'context_sr_explore_torch.py'  # Historical runs.
    if snapshot.exists():
        record=json.loads((run_root/'execution_code.json').read_text(encoding='utf-8'))
        require(digest(snapshot) == record['sha256'],'Captured experiment code has changed.')
        report['source_hashes'][relative_path(snapshot)]=digest(snapshot)
    baseline_path=args.baseline.resolve() if args.baseline else None
    if baseline_path is not None and baseline_path.is_dir():
        baseline_path=baseline_path/'report_data.json'
    if baseline_path is not None and not baseline_path.is_file():
        parser.error(f'Missing baseline analysis: {baseline_path}')
    baseline_compatible = False
    if baseline_path is not None and baseline_path.exists():
        baseline_settings = {**SR_DEFAULTS,**json.loads(baseline_path.read_text(encoding='utf-8'))['settings']}
        baseline_compatible = all(common[key] == baseline_settings[key]
                                  for key in ('train_protocols', 'test_protocols'))
        if not baseline_compatible:
            report['baseline_note'] = ('Earlier completed comparisons used different protocol counts; '
                                       'no matched baseline comparison is reported.')
    if baseline_compatible:
        baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
        baseline['settings'] = {**SR_DEFAULTS,**baseline['settings']}
        changed = {'d_model', 'ctx_tokens', 'num_heads', 'context_batch_size', 't_steps', *SR_DEFAULTS}
        for key in common:
            if key not in changed:
                require(common[key] == baseline['settings'][key], f'Smaller-model baseline differs for {key}.')
        reference_rows = {row['method']: row for row in baseline['rows']}
        same_model = all(common[key] == baseline['settings'][key] for key in
                         ('d_model','ctx_tokens','num_heads','num_layers'))
        same_rollout_grid = common['t_steps'] == baseline['settings']['t_steps']
        baseline_training = baseline.get('training_settings', baseline['settings'])
        training_comparison = (same_model and same_rollout_grid
                               and training_settings['t_steps'] != baseline_training['t_steps'])
        refinement_comparison = (same_model and same_rollout_grid
                                 and common['sr_optimizer_steps'] != baseline['settings']['sr_optimizer_steps'])
        if refinement_comparison:
            original_datasets=load_completed(baseline_path.parent,model_width=args.d_model)
            for current,original in zip(datasets,original_datasets):
                require(current['summary']['training_checkpoint_sha256'] == original['summary']['training_checkpoint_sha256'],
                        'SR refinement comparison uses different pretrained weights.')
                require(np.array_equal(current['times'],original['times']), 'SR refinement comparison uses different times.')
                require(np.array_equal(current['data']['test_fields'],original['data']['test_fields']),
                        'SR refinement comparison uses different OOD controls.')
        if training_comparison:
            for item in datasets:
                source = baseline_path.parent / f'd_model_{args.d_model:02d}' / item['row']['method'] / 'results.npz'
                with np.load(source) as archive:
                    require(np.array_equal(item['times'], archive['times']), 'Training comparison uses different rollout times.')
                    require(np.array_equal(item['data']['test_fields'], archive['test_fields']), 'Training comparison uses different OOD controls.')
        report['baseline_comparison'] = dict(
            source=relative_path(baseline_path),
            sha256=digest(baseline_path),
            settings=baseline['settings'],
            training_settings=baseline_training,
            kind='sr_refinement' if refinement_comparison else 'training_grid' if training_comparison else 'time_grid' if same_model else 'model_size',
            rows=[dict(method=row['method'], label=row['label'],
                       baseline_final=reference_rows[row['method']]['final_mean'],
                       final=row['final_mean'],
                       difference=row['final_mean'] - reference_rows[row['method']]['final_mean']) for row in report['rows']],
        )
    report_path = run_root / 'report_data.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['rows'], indent=2))
    print(f'Validated all three completed runs; report data: {report_path}')


if __name__ == '__main__':
    main()

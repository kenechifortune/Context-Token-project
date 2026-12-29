"""Check physical-time interpolation and that SR never runs during learned-path warmup."""

from pathlib import Path
from types import SimpleNamespace
import copy
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import run_experiment
import sweep_fidelity


SOURCE = Path(__file__).with_name('context_sr.py')
_scratch_parent=SOURCE.parents[1]/'tmp'
_scratch_parent.mkdir(exist_ok=True)
_scratch=tempfile.TemporaryDirectory(prefix='sr_tests_',dir=_scratch_parent)
TEST_ROOT=Path(_scratch.name).resolve()
saved_argv = sys.argv
sys.argv = [str(SOURCE), '--Lx', '2', '--Ly', '1', '--d-model', '4',
            '--num-heads', '1', '--num-layers', '1', '--ctx-tokens', '1',
            '--t-steps', '5', '--t-max', '0.3', '--fit-t-max', '0.1', '--sr-start-time', '0.1',
            '--out', str(TEST_ROOT)]
namespace = {'__file__': str(SOURCE), '__name__': '_delayed_sr_test_defs_'}
try:
    prefix = SOURCE.read_text().split('# ----------------------------\n# Main\n# ----------------------------')[0]
    exec(compile(prefix, str(SOURCE), 'exec'), namespace)
finally:
    sys.argv = saved_argv


class DelayedSRTests(unittest.TestCase):
    def test_launcher_defaults_are_a_small_demo(self):
        args=run_experiment.parse_args([])
        self.assertEqual((args.stage,args.Lx,args.Ly,args.steps,args.t_steps),('demo',2,1,20,12))
        self.assertIsNone(args.reuse_trained_from)
        self.assertEqual(args.sr_optimizer_steps,0)

    def test_launcher_reuse_inherits_pretraining_and_separates_optimizer_budgets(self):
        root=TEST_ROOT/'launcher_checkpoints'
        settings=dict(run_experiment.LARGE,steps=7,train_protocols=4)
        for mode in run_experiment.METHODS:
            folder=root/'d_model_96'/mode
            folder.mkdir(parents=True,exist_ok=True)
            (folder/'model.pt').write_bytes(b'parser-test stub; never loaded')
            (folder/'summary.json').write_text(json.dumps(dict(config=settings,training_config=settings)),encoding='utf-8')
        args=run_experiment.parse_args(['sr','--checkpoints',str(root)])
        self.assertEqual((args.d_model,args.ctx_tokens,args.train_protocols,args.steps,args.test_protocols),(96,8,4,7,1))
        self.assertEqual((args.t_steps,args.sr_optimizer_steps),(350,0))
        args=run_experiment.parse_args(['refine','--checkpoints',str(root)])
        self.assertEqual(args.sr_optimizer_steps,5000)
        self.assertEqual(args.steps,7)
        for invalid in (
            ['sr'],['train','--checkpoints',str(root)],['demo','--context-updates','5000'],
            ['sr','--checkpoints',str(root),'--train-updates','5000'],
            ['refine','--checkpoints',str(root),'--context-updates','0'],
        ):
            with self.subTest(invalid=invalid),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    run_experiment.parse_args(invalid)

    def setUp(self):
        namespace['args'].sr_start_time = 0.1
        namespace['args'].integrator = 'euler'
        namespace['args'].sr_optimizer_steps = 0
        namespace['args'].sr_optimizer_lr = 2e-3
        namespace['args'].sr_optimizer_checkpoint_every = 0
        self.path = torch.stack([torch.full((1, 4), x, dtype=namespace['DTYPE']) for x in (0.0, 0.15, 0.3)])
        self.train_times = np.array([0.0, 0.05, 0.1])

    def test_physical_time_interpolation_and_no_extrapolation(self):
        value = namespace['learned_context_at_time'](self.path, self.train_times, 0.075)
        np.testing.assert_allclose(value, 0.225)
        with self.assertRaisesRegex(ValueError, 'extend --fit-t-max'):
            namespace['learned_context_at_time'](self.path, self.train_times, 0.11)
        with self.assertRaisesRegex(ValueError, 'strictly'):
            namespace['learned_context_at_time'](self.path, [0, 0.1, 0.05], 0.04)

    def test_anchor_stays_constant(self):
        path = torch.zeros_like(self.path)
        np.testing.assert_array_equal(namespace['learned_context_at_time'](path, [0, 0, 0], 0.1), path[0])
        with self.assertRaisesRegex(ValueError, 'constant anchor'):
            namespace['learned_context_at_time'](self.path, [0, 0, 0], 0.1)

    def test_context_jacobian_avoids_higher_order_graphs(self):
        model=namespace['ContextNQS']()
        context=model.m0.detach().clone()
        original_jacrev=torch.func.jacrev
        retained=[]
        def inspect_jacrev(*args,**kwargs):
            transformed=original_jacrev(*args,**kwargs)
            def wrapped(*inputs):
                result=transformed(*inputs)
                retained.append(result.requires_grad)
                return result
            return wrapped
        torch.func.jacrev=inspect_jacrev
        try:
            lp,jacobian=namespace['logpsi_jacobian'](model,context)
        finally:
            torch.func.jacrev=original_jacrev
        self.assertEqual(retained,[False])
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
        epsilon=1e-5
        numerical=[]
        with torch.no_grad():
            for coordinate in range(context.numel()):
                delta=torch.zeros_like(context)
                delta.reshape(-1)[coordinate]=epsilon
                plus=model.forward_logpsi(namespace['ALL_BITS_T'],context+delta).numpy()
                minus=model.forward_logpsi(namespace['ALL_BITS_T'],context-delta).numpy()
                numerical.append((plus-minus)/(2*epsilon))
        np.testing.assert_allclose(jacobian,np.stack(numerical,axis=1),rtol=1e-5,atol=1e-7)

    def test_exact_switch_and_both_integrators(self):
        grid = namespace['rollout_time_grid']()
        self.assertEqual(np.count_nonzero(grid == 0.1), 1)
        self.assertEqual(len(grid), 6)
        saved = {key: namespace[key] for key in ('sr_mdot', 'model_state', 'evolve_step')}
        try:
            for integrator, calls_per_step in (('euler', 1), ('heun', 2)):
                namespace['args'].integrator = integrator
                calls = []

                def velocity(model, ctx, hx, hz):
                    calls.append(ctx.clone())
                    return torch.full_like(ctx, 2.0), dict(coverage=1.0, coverage_opt=1.0,
                        mdot_rms=2.0, rank=1, cond=1.0)

                namespace['sr_mdot'] = velocity
                namespace['model_state'] = lambda model, ctx: np.array([1, 0, 0, 0], dtype=complex)
                namespace['evolve_step'] = lambda psi, hx, hz, dt: psi.copy()
                fields = np.zeros((len(grid), 2))
                exact = np.tile([1, 0, 0, 0], (len(grid), 1))
                result = namespace['rollout'](SimpleNamespace(m0=torch.zeros((1, 4))), fields, exact,
                    times=grid, warmup_path=self.path, warmup_times=self.train_times)
                active = grid[:-1] >= 0.1
                np.testing.assert_array_equal(result['sr_active'], active)
                self.assertEqual(len(calls), calls_per_step * np.count_nonzero(active))
                expected = np.where(grid <= 0.1, 3 * grid, 0.3 + 2 * (grid - 0.1))
                np.testing.assert_allclose(result['M'][:, 0, 0], expected, atol=1e-12)
                self.assertTrue(all(float(ctx.min()) >= 0.3 - 1e-12 for ctx in calls))
        finally:
            namespace.update(saved)

    def test_zero_delay_keeps_original_grid(self):
        namespace['args'].sr_start_time = 0
        np.testing.assert_array_equal(namespace['rollout_time_grid'](), np.linspace(0, 0.3, 5))

    def test_context_optimizer_counts_updates_freezes_decoder_and_resumes(self):
        namespace['args'].sr_optimizer_steps=9
        namespace['args'].sr_optimizer_checkpoint_every=3
        model=namespace['ContextNQS']()
        context=model.m0.detach().clone()
        target=namespace['model_state'](model,context+torch.arange(4,dtype=context.dtype).reshape(1,4)*0.1)
        optimize=namespace['optimize_sr_context']
        with self.assertRaisesRegex(ValueError,'Freeze decoder'):
            optimize(model,context,target)
        model.requires_grad_(False)
        weights={key:value.clone() for key,value in model.state_dict().items()}
        original_step=torch.optim.Adam.step
        calls=[]
        def counted_step(optimizer,*args,**kwargs):
            calls.append(1)
            return original_step(optimizer,*args,**kwargs)
        torch.optim.Adam.step=counted_step
        try:
            full,info=optimize(model,context,target)
            self.assertEqual(len(calls),9)
            self.assertEqual(info['optimizer_updates'],9)
            self.assertGreaterEqual(info['projection_final_fidelity'],info['projection_initial_fidelity']-1e-14)
            saved=[]
            def interrupt(state):
                saved.append(copy.deepcopy(state))
                raise InterruptedError('simulated optimizer interruption')
            with self.assertRaises(InterruptedError):
                optimize(model,context,target,checkpoint=interrupt)
            self.assertEqual(saved[-1]['completed'],3)
            self.assertEqual(len(calls),12)
            resumed,resume_info=optimize(model,context,target,resume=saved[-1])
            self.assertEqual(len(calls),18)
            self.assertEqual(resume_info['optimizer_updates'],9)
            torch.testing.assert_close(full,resumed,rtol=0,atol=0)
            self.assertEqual(info['projection_final_fidelity'],resume_info['projection_final_fidelity'])
        finally:
            torch.optim.Adam.step=original_step
        self.assertTrue(all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()))
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,weights[key],rtol=0,atol=0)

    def test_partial_context_rollout_recovery_and_no_reference_training(self):
        namespace['args'].sr_optimizer_steps=3
        namespace['args'].sr_optimizer_checkpoint_every=1
        model=namespace['ContextNQS']()
        model.requires_grad_(False)
        grid=namespace['rollout_time_grid']()
        fields=np.zeros((len(grid),2))
        exact=np.tile([1,0,0,0],(len(grid),1))
        kwargs=dict(times=grid,warmup_path=self.path,warmup_times=self.train_times)
        full=namespace['rollout'](model,fields,exact,**kwargs)
        changed_reference=namespace['rollout'](model,fields,np.tile([0,0,0,1],(len(grid),1)),**kwargs)
        np.testing.assert_array_equal(full['M'],changed_reference['M'])
        np.testing.assert_array_equal(full['optimizer_updates'],np.where(grid[:-1]>=0.1,3,0))
        saved_writer=namespace['save_rollout_progress']
        def interrupt(path,payload,progress):
            saved_writer(path,payload,progress)
            if payload['inner'] is not None and payload['inner']['completed']==2:
                raise InterruptedError('simulated partial rollout interruption')
        with tempfile.TemporaryDirectory(prefix='partial_sr_',dir=TEST_ROOT) as folder:
            path=Path(folder)/'partial.pt'
            namespace['save_rollout_progress']=interrupt
            try:
                with self.assertRaises(InterruptedError):
                    namespace['rollout'](model,fields,exact,checkpoint_path=path,checkpoint_signature='test',**kwargs)
            finally:
                namespace['save_rollout_progress']=saved_writer
            with self.assertRaisesRegex(ValueError,'different inputs'):
                namespace['rollout'](model,fields,exact,checkpoint_path=path,checkpoint_signature='changed',**kwargs)
            resumed=namespace['rollout'](model,fields,exact,checkpoint_path=path,checkpoint_signature='test',**kwargs)
            for key in ('M','Mdot','global_fid','local_fid','optimizer_updates','projection_final_fidelity'):
                np.testing.assert_array_equal(full[key],resumed[key])

    def test_training_resume_matches_uninterrupted_fit(self):
        env = os.environ.copy()
        env.update(MPLBACKEND='Agg', TORCH_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for mode in ('trajectory', 'anchor', 'neighborhood_walk'):
            with self.subTest(mode=mode):
                base = TEST_ROOT / 'resume' / mode
                common = [sys.executable, str(SOURCE), '--Lx', '2', '--Ly', '1', '--d-model', '4',
                          '--num-heads', '1', '--num-layers', '1', '--ctx-tokens', '1',
                          '--train-protocols', '1', '--test-protocols', '1', '--t-steps', '5',
                          '--t-max', '0.3', '--fit-t-max', '0.1', '--fit-mode', mode,
                          '--checkpoint-every', '1', '--skip-rollout', '--save-model']
                commands = [
                    common + ['--steps', '4', '--out', str(base / 'full')],
                    common + ['--steps', '2', '--out', str(base / 'split')],
                    common + ['--steps', '4', '--out', str(base / 'split'),
                              '--resume-training', str(base / 'split' / 'training_checkpoint.pt')],
                ]
                for command in commands:
                    result = subprocess.run(command, env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                full = torch.load(base / 'full' / 'model.pt', map_location='cpu', weights_only=False)
                resumed = torch.load(base / 'split' / 'model.pt', map_location='cpu', weights_only=False)
                np.testing.assert_array_equal(full['fit_hist'], resumed['fit_hist'])
                for key in full['model']:
                    torch.testing.assert_close(full['model'][key], resumed['model'][key], rtol=0, atol=0)
                torch.testing.assert_close(full['contexts'], resumed['contexts'], rtol=0, atol=0)

    def test_end_to_end_all_three_methods(self):
        env = os.environ.copy()
        env.update(MPLBACKEND='Agg', TORCH_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for mode in ('trajectory', 'anchor', 'neighborhood_walk'):
            with self.subTest(mode=mode):
                output = TEST_ROOT / mode
                command = [sys.executable, str(SOURCE), '--Lx', '2', '--Ly', '1',
                    '--d-model', '4', '--num-heads', '1', '--num-layers', '1',
                    '--ctx-tokens', '1', '--train-protocols', '1', '--test-protocols', '1',
                    '--steps', '3', '--t-steps', '5', '--t-max', '0.3',
                    '--fit-t-max', '0.1', '--sr-start-time', '0.1',
                    '--fit-mode', mode, '--save-model', '--out', str(output)]
                completed = subprocess.run(command, env=env, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                summary = json.loads((output / 'summary.json').read_text())
                self.assertTrue(np.isfinite(summary['tests'][0]['sr_start_fid']))
                ck = torch.load(output / 'model.pt', map_location='cpu', weights_only=False)
                with np.load(output / 'results.npz') as data:
                    times = data['times']
                    self.assertEqual(np.count_nonzero(times == 0.1), 1)
                    self.assertEqual(len(times), 6)
                    np.testing.assert_array_equal(data['sr_active_0'], times[:-1] >= 0.1)
                    self.assertTrue(np.isnan(data['coverage_0'][times[:-1] < 0.1]).all())
                    self.assertTrue(np.isfinite(data['coverage_0'][times[:-1] >= 0.1]).all())
                    for index in np.flatnonzero(times <= 0.1):
                        expected = namespace['learned_context_at_time'](
                            ck['contexts'][0], ck['train_times'], times[index])
                        np.testing.assert_allclose(data['M_0'][index], expected)
                self.assertTrue((output / 'plots' / 'site_probabilities_test_0.png').exists())

    def test_reused_models_on_350_point_rollout(self):
        env = os.environ.copy()
        env.update(MPLBACKEND='Agg', TORCH_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for mode in ('trajectory','anchor','neighborhood_walk'):
            with self.subTest(mode=mode):
                root = TEST_ROOT / 'reuse350' / mode
                common = [sys.executable, str(SOURCE), '--Lx','2','--Ly','1','--d-model','4',
                          '--num-heads','1','--num-layers','1','--ctx-tokens','1',
                          '--train-protocols','1','--test-protocols','1','--steps','3',
                          '--t-max','0.3','--fit-t-max','0.1','--sr-start-time','0.1',
                          '--fit-mode',mode,'--save-model']
                for command in (
                    common + ['--t-steps','5','--skip-rollout','--out',str(root / 'trained')],
                    common + ['--t-steps','350','--resume-rollouts','--load-model',str(root / 'trained' / 'model.pt'),
                              '--out',str(root / 'evaluated')],
                ):
                    result = subprocess.run(command,env=env,capture_output=True,text=True)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                original = torch.load(root / 'trained' / 'model.pt',map_location='cpu',weights_only=False)
                evaluated = torch.load(root / 'evaluated' / 'model.pt',map_location='cpu',weights_only=False)
                self.assertEqual(evaluated['training_config']['t_steps'],5)
                self.assertEqual(evaluated['args']['t_steps'],350)
                for key in original['model']:
                    torch.testing.assert_close(original['model'][key],evaluated['model'][key],rtol=0,atol=0)
                torch.testing.assert_close(original['contexts'],evaluated['contexts'],rtol=0,atol=0)
                np.testing.assert_array_equal(original['fit_hist'],evaluated['fit_hist'])
                with np.load(root / 'evaluated' / 'results.npz') as archive:
                    first_results={key:archive[key].copy() for key in archive.files}
                    self.assertEqual(len(archive['times']),351)
                    self.assertEqual(len(archive['train_times']),5)
                    self.assertEqual(np.count_nonzero(archive['times']==0.1),1)
                    np.testing.assert_array_equal(archive['sr_active_0'],archive['times'][:-1]>=0.1)
                cached=subprocess.run(command,env=env,capture_output=True,text=True)
                self.assertEqual(cached.returncode,0,cached.stdout+cached.stderr)
                self.assertIn('Reused saved rollout test 0',cached.stdout)
                with np.load(root / 'evaluated' / 'results.npz') as archive:
                    for key,value in first_results.items():
                        np.testing.assert_array_equal(archive[key],value)


class FidelitySweepTests(unittest.TestCase):
    def setUp(self):
        self.root = TEST_ROOT / self.id().split('.')[-1]
        self.root.mkdir(parents=True, exist_ok=True)

    def test_sweep_changes_one_parameter_and_reuses_training(self):
        plan, _ = sweep_fidelity.build_plan(sweep_fidelity.parse_args(['--smoke']))
        baseline = next(c for c in plan['cases'] if c['parameter'] == 'baseline')
        variant = next(c for c in plan['cases'] if c['parameter'] == 'sr_reg')
        changed = {k for k in baseline['config'] if baseline['config'][k] != variant['config'][k]}
        self.assertEqual(changed, {'sr_reg'})
        self.assertEqual(sweep_fidelity.training_location(self.root, baseline),
                         sweep_fidelity.training_location(self.root, variant))
        self.assertEqual(baseline['seed'], variant['seed'])
        pretrained_variant = next(c for c in plan['cases'] if c['parameter'] == 'train_lr')
        self.assertNotEqual(sweep_fidelity.training_location(self.root, baseline),
                            sweep_fidelity.training_location(self.root, pretrained_variant))

    def test_default_sweep_includes_initial_pretraining_and_sr(self):
        plan, _ = sweep_fidelity.build_plan(sweep_fidelity.parse_args([]))
        self.assertEqual(set(plan['parameters']), set(sweep_fidelity.SUITES['all']))
        self.assertEqual(len(plan['cases']), 72)
        self.assertEqual(len({sweep_fidelity.training_location(self.root, c) for c in plan['cases']}), 51)
        self.assertEqual(plan['checkpoints'], {})
        for base in plan['bases'].values():
            self.assertEqual((base['train_points'], base['sr_points']), (350, 350))

    def test_training_grid_is_independent_of_rollout_grid(self):
        plan, flags = sweep_fidelity.build_plan(sweep_fidelity.parse_args(['--smoke', '--set', 'sr_points=5']))
        case = plan['cases'][0]
        common = (sys.executable, SOURCE, case['config'], case['method'], case['seed'], self.root, flags)
        training = sweep_fidelity.core_command(*common)
        rollout = sweep_fidelity.core_command(*common, checkpoint=self.root / 'model.pt')
        self.assertEqual(training[training.index('--t-steps') + 1], '3')
        self.assertEqual(rollout[rollout.index('--t-steps') + 1], '5')
        self.assertIn('--skip-rollout', training)
        self.assertNotIn('--skip-rollout', rollout)
        self.assertIn('--load-model', rollout)

    def test_checkpoint_inheritance_and_no_silent_retraining(self):
        settings = dict(sweep_fidelity.DEFAULTS)
        saved = {sweep_fidelity.TRAIN_FLAGS.get(k, k).replace('-', '_'): v
                 for k, v in settings.items()}
        saved.update(seed=123, fit_mode='trajectory', t_steps=70, steps=7,
                     training_target_method='first_order_initial')
        folder = self.root / 'd_model_96' / 'trajectory'
        folder.mkdir(parents=True)
        (folder / 'model.pt').write_bytes(b'metadata-test only; never loaded')
        sweep_fidelity.write_json(folder / 'summary.json', dict(config=saved))
        argv = ['--checkpoints', str(self.root), '--methods', 'trajectory', '--params', 'sr_reg']
        plan, _ = sweep_fidelity.build_plan(sweep_fidelity.parse_args(argv))
        self.assertEqual(plan['bases']['trajectory']['train_points'], 70)
        self.assertEqual(plan['bases']['trajectory']['train_updates'], 7)
        self.assertEqual(plan['seeds']['trajectory'], [123])
        self.assertEqual(plan['bases']['trajectory']['sr_points'], 350)
        default_plan, _ = sweep_fidelity.build_plan(sweep_fidelity.parse_args([
            '--checkpoints', str(self.root), '--methods', 'trajectory']))
        self.assertEqual(set(default_plan['parameters']), set(sweep_fidelity.SUITES['sr']))
        for extra in (['--params', 'd_model'], ['--set', 'train_points=350'], ['--seeds', '42']):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                sweep_fidelity.build_plan(sweep_fidelity.parse_args(argv + extra))

    def test_metrics_integrate_physical_time(self):
        config = dict(sweep_fidelity.DEFAULTS, sr_points=3)
        sweep_fidelity.write_json(self.root / 'summary.json', dict(tests=[dict(final_global_fid=0.2)]))
        np.savez(self.root / 'results.npz', times=[0, 0.1, 1], gfid_0=[1, 0.8, 0.2])
        measured, _ = sweep_fidelity.metrics(self.root, config)
        self.assertAlmostEqual(measured['mean_sr_fidelity'], 0.5)
        self.assertAlmostEqual(measured['switch_fidelity'], 0.8)
        self.assertAlmostEqual(measured['final_fidelity'], 0.2)
        np.savez(self.root / 'results.npz', times=[0, 0.1, 1], gfid_0=[1, np.nan, 0.2])
        with self.assertRaisesRegex(ValueError, 'Invalid fidelity'):
            sweep_fidelity.metrics(self.root, config)

    def test_ranking_pairs_seeds_and_detects_edited_evidence(self):
        cases = []
        for parameter, value, scores in (('baseline', None, (0.4, 0.7)),
                                         ('sr_reg', 0.003, (0.5, 0.9)),
                                         ('sr_reg', 0.3, (0.3, 0.7))):
            for seed, score in zip((42, 43), scores):
                case_id = f'{parameter}_{value}_{seed}'
                cases.append(dict(id=case_id, method='trajectory', seed=seed, parameter=parameter, value=value))
                folder = self.root / 'cases' / case_id
                folder.mkdir(parents=True)
                (folder / 'results.npz').write_bytes(b'hash fixture')
                sweep_fidelity.write_json(folder / 'complete.json', dict(
                    metrics=dict(final_fidelity=score), elapsed_seconds=0,
                    evidence={'results.npz': sweep_fidelity.digest(folder / 'results.npz')}))
        plan = dict(cases=cases, methods=['trajectory'], parameters=['sr_reg'])
        self.assertEqual(sweep_fidelity.summarize(self.root, plan), 6)
        import csv
        with (self.root / 'ranking.csv').open() as stream:
            ranked = list(csv.DictReader(stream))
        self.assertAlmostEqual(float(ranked[0]['mean_abs_effect_pp']), 10)
        self.assertAlmostEqual(float(ranked[0]['max_abs_effect_pp']), 15)
        self.assertEqual(ranked[0]['complete'], 'True')
        (self.root / 'cases' / cases[0]['id'] / 'results.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Saved evidence changed'):
            sweep_fidelity.summarize(self.root, plan)

    def test_walk_parameters_are_only_applied_to_walk(self):
        args = sweep_fidelity.parse_args(['--params', 'neighborhood_radius'])
        plan, _ = sweep_fidelity.build_plan(args)
        variants = [c for c in plan['cases'] if c['parameter'] != 'baseline']
        self.assertEqual({c['method'] for c in variants}, {'neighborhood_walk'})
        with self.assertRaisesRegex(ValueError, 'No nonbaseline cases'):
            sweep_fidelity.build_plan(sweep_fidelity.parse_args([
                '--params', 'neighborhood_radius', '--methods', 'trajectory']))
        single_method, _ = sweep_fidelity.build_plan(sweep_fidelity.parse_args([
            '--suite', 'all', '--methods', 'trajectory']))
        self.assertNotIn('neighborhood_radius', single_method['parameters'])
        self.assertNotIn('ctx_local_weight', single_method['parameters'])


if __name__ == '__main__':
    unittest.main()

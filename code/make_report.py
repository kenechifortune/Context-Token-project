"""Build and render the PDF report from validated, completed-run analysis data."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
PAGE_WIDTH, PAGE_HEIGHT = 612, 792
MARGIN = 49
WIDTH = PAGE_WIDTH - 2 * MARGIN


def pct(value, digits=2):
    return f'{100 * value:.{digits}f}%'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', '--data', dest='data', type=Path, required=True, help='Run directory or report_data.json.')
    parser.add_argument('--output', type=Path, help='Default: output/pdf/<run>_report.pdf')
    parser.add_argument('--render', action='store_true', help='Render pages for visual review; requires Poppler pdftoppm.')
    args = parser.parse_args()
    try:
        from pypdf import PdfReader
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_RIGHT
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    except ImportError:
        parser.error('Install optional PDF dependencies: python -m pip install -r requirements_report.txt')
    INK=colors.HexColor('#182536')
    GRAY=colors.HexColor('#54606c')
    args.data=args.data.resolve()
    if args.data.is_dir():
        args.data=args.data/'report_data.json'
    args.output=args.output or ROOT/'output'/'pdf'/f'{args.data.parent.name}_report.pdf'
    data = json.loads(args.data.read_text(encoding='utf-8'))
    if not data['checks']['all_methods_complete']:
        raise ValueError('The final report requires all three methods to finish.')
    rows = data['rows']
    by_mode = {row['method']: row for row in rows}
    trajectory = by_mode['trajectory']
    walk = by_mode['neighborhood_walk']
    cfg = data['settings']
    ntests = cfg['test_protocols']
    sr_optimizer_steps = cfg.get('sr_optimizer_steps',0)
    training_cfg = data.get('training_settings',cfg)
    reused_training = data.get('reused_training',False)
    try:
        experiment_root = args.data.parent.relative_to(ROOT).as_posix()
    except ValueError:
        experiment_root = args.data.parent.as_posix()
    model_folder = f'd_model_{cfg["d_model"]:02d}'
    coordinates = cfg['d_model'] * cfg['ctx_tokens']
    ordered = sorted(rows, key=lambda row: row['final_mean'], reverse=True)
    winner, second = ordered[:2]
    date = datetime.fromisoformat(data['generated']).astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('ReportTitle', fontName='Times-Bold', fontSize=18, leading=21,
                              textColor=INK, spaceAfter=8))
    styles.add(ParagraphStyle('ReportHeading', fontName='Times-Bold', fontSize=13, leading=16,
                              textColor=INK, spaceBefore=10, spaceAfter=6, keepWithNext=True))
    styles.add(ParagraphStyle('ReportBody', fontName='Times-Roman', fontSize=10.5, leading=13.2,
                              textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle('ReportSmall', fontName='Times-Roman', fontSize=8.7, leading=10.6,
                              textColor=GRAY, spaceAfter=6))
    styles.add(ParagraphStyle('TableBody', fontName='Times-Roman', fontSize=9, leading=11,
                              textColor=INK, spaceAfter=0))
    styles.add(ParagraphStyle('TableNum', parent=styles['TableBody'], alignment=TA_RIGHT))
    styles.add(ParagraphStyle('TableHead', fontName='Times-Bold', fontSize=9, leading=10.5,
                              textColor=colors.white, spaceAfter=0))
    styles.add(ParagraphStyle('TableHeadNum', parent=styles['TableHead'], alignment=TA_RIGHT))
    story = []

    def paragraph(text, style='ReportBody'):
        return Paragraph(text, styles[style])

    def body(text):
        story.append(paragraph(text))

    def heading(text):
        story.append(paragraph(text, 'ReportHeading'))

    def caption(text):
        story.append(paragraph(text, 'ReportSmall'))

    def figure(path, max_height):
        width, height = ImageReader(str(path)).getSize()
        scale = min(WIDTH / width, max_height / height)
        story.append(Image(str(path), width=width * scale, height=height * scale))
        story.append(Spacer(1, 5))

    def table(headers, values, widths, numeric_columns=()):
        content = [[paragraph(escape(str(cell)), 'TableHeadNum' if i in numeric_columns else 'TableHead')
                    for i, cell in enumerate(headers)]]
        content += [[paragraph(escape(str(cell)), 'TableNum' if i in numeric_columns else 'TableBody')
                     for i, cell in enumerate(row)] for row in values]
        result = Table(content, colWidths=widths, repeatRows=1, hAlign='LEFT')
        result.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), INK),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f3f5f7')]),
            ('LINEBELOW', (0, -1), (-1, -1), 0.5, colors.HexColor('#cfd5db')),
            ('LEFTPADDING', (0, 0), (-1, -1), 7), ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(result)
        story.append(Spacer(1, 7))

    story.append(paragraph('Comparison with SR starting at t = 0.1', 'ReportTitle'))
    caption(f'Completed experiment report, {date}. Width {cfg["d_model"]}, {cfg["ctx_tokens"]} context tokens. '
            f'{cfg["t_steps"]} rollout grid points. Original pretraining: {training_cfg["t_steps"]} time points, '
            f'{training_cfg["train_protocols"]} training {"protocol" if training_cfg["train_protocols"] == 1 else "protocols"}, '
            f'{ntests} out-of-distribution (OOD) {"test" if ntests == 1 else "tests"}, one model seed.')
    body(f'<b>{escape(winner["label"])} had the highest {"mean " if ntests > 1 else ""}final fidelity, {pct(winner["final_mean"])}</b>, '
         f'followed by {escape(second["label"])} at {pct(second["final_mean"])}. '
         f'Its advantage over the second method was '
         f'{100 * (winner["final_mean"] - second["final_mean"]):.2f} percentage points. '
         + ('The comparison uses SR proposals with context-only Adam refinement. ' if sr_optimizer_steps else
            'The comparison uses context-only stochastic reconfiguration (SR). ')
         + 'These results describe '
         'this model, fitting procedure, and solver configuration.')
    heading('Fidelity at the switch and after SR evolution')
    table(
        ['Method', 'At t = 0.1', 'Mean during SR', 'At t = 1'] + (['Final range'] if ntests > 1 else []),
        [[row['label'], pct(row['switch_mean']), pct(row['post_sr_time_mean']),
          pct(row['final_mean'])] + ([f'{pct(row["final_min"])} to {pct(row["final_max"])}'] if ntests > 1 else []) for row in rows],
        [118, 79, 91, 77, 149] if ntests > 1 else [160, 110, 134, 110], numeric_columns=tuple(range(1,5 if ntests > 1 else 4)),
    )
    caption((f'Entries are averages across {ntests} test protocols. ' if ntests > 1 else 'Entries describe the single SR test. ')
            + 'Mean during SR is the trapezoidal time average over 0.1 &lt;= t &lt;= 1. '
            + ('Final range spans the protocols and is not a confidence interval.' if ntests > 1 else
               'There is no estimate of variation across protocols.'))
    figure(ROOT / data['figures'][0], 220)
    caption('<b>Figure 1.</b> Fidelity to the exact reference. '
            + (f'Shading spans the {ntests} protocols. ' if ntests > 1 else '')
            + 'The gray region uses learned contexts; the dashed line marks the exact SR switch. '
            'All methods use the same OOD fields and time grid.')
    body('Fidelity is the squared overlap of normalized variational and reference states. Training '
         'fidelity measures agreement with training targets; these rollout curves measure agreement '
         'with exact time-dependent quantum dynamics on unseen fields.')
    if ntests == 1:
        body('The single SR test is a Gaussian transverse-field pulse with a constant longitudinal offset. '
             'Its warmup replays training-context path 0 through t = 0.1, without fitting to the test field. '
             'The same training and test fields are used for all three methods.')
    if data.get('baseline_note'):
        caption(escape(data['baseline_note']))
    if 'baseline_comparison' in data:
        baseline = data['baseline_comparison']
        old = baseline['settings']
        grid_comparison = baseline.get('kind') == 'time_grid'
        training_comparison = baseline.get('kind') == 'training_grid'
        refinement_comparison = baseline.get('kind') == 'sr_refinement'
        old_training = baseline.get('training_settings',old)
        heading('Comparison with direct SR on the same grid' if refinement_comparison else
                f'Comparison with {old_training["t_steps"]}-point training' if training_comparison else
                f'Comparison with the {old["t_steps"]}-point rollout' if grid_comparison
                else 'Comparison with the previous smaller model')
        introduction = ('Relative to direct SR, changes in final fidelity are ' if refinement_comparison else
                        f'At the same {cfg["t_steps"]}-point SR grid, changing training from '
                        f'{old_training["t_steps"]} to {training_cfg["t_steps"]} time samples changes mean final fidelity by '
                        if training_comparison else
                        f'Relative to the {old["t_steps"]}-point rollout, changes in mean final fidelity are '
                        if grid_comparison else
                        f'Relative to width {old["d_model"]} and {old["ctx_tokens"]} context tokens, changes in mean final fidelity are ')
        conclusion = ('The pretrained checkpoints, warmup path, time grid, and OOD controls match. '
                      f'Each active interval adds {sr_optimizer_steps:,} context-only Adam updates.' if refinement_comparison else
                      'These models were trained from scratch; rollout times and OOD controls match the baseline.'
                      if training_comparison else
                      'The saved decoder weights and training contexts are verified unchanged. This refines '
                      'SR integration and reference/control time discretization.' if grid_comparison and reused_training else
                      'Training and rollout grids both change in this comparison.' if grid_comparison else
                      f'Attention heads also change from {old["num_heads"]} to {cfg["num_heads"]}; this compares '
                      'complete model configurations, with one seed each.')
        body(introduction + '; '.join(
                 f'{escape(row["label"])} {100 * row["difference"]:+.2f} percentage points'
                 for row in baseline['rows']) + '. ' + conclusion)

    if ntests > 1:
        story.append(PageBreak())
        heading(f'The {ntests} OOD test protocols')
        body('The OOD fields cycle through a Gaussian transverse pulse, a tanh ramp, a chirped drive, '
             'and a narrower pulse with a changing longitudinal field, in that order. Exact reference trajectories start '
             'from the uniform quantum state. Variational initial-state errors remain included in the fidelity.')
        figure(ROOT / data['figures'][1], 353)
        caption('<b>Figure 2.</b> Fidelity for each test separately. The learned warmup for test q replays '
                'training-context path q modulo the training-protocol count, without fitting to the OOD test. '
                'This mapping is fixed across all methods.')
        table(
            ['Final fidelity'] + [f'Test {q}' for q in range(ntests)],
            [[row['label']] + [pct(test['final']) for test in row['protocols']] for row in rows],
            [150] + [364 / ntests] * ntests, numeric_columns=tuple(range(1,ntests+1)),
        )
        per_protocol_winners = [max(rows, key=lambda row: row['protocols'][q]['final'])['label'] for q in range(ntests)]
        wins = {row['label']: per_protocol_winners.count(row['label']) for row in rows}
        body('Highest final fidelity by protocol: ' + '; '.join(f'{escape(label)} in {count} of {ntests} tests'
             for label, count in wins.items()) + '. These related test protocols do not establish statistical '
             'significance or performance across random seeds.')

    story.append(PageBreak())
    heading('Tangent geometry and context motion')
    figure(ROOT / data['figures'][2], 210)
    caption(f'<b>Figure {3 if ntests > 1 else 2}.</b> Optimal coverage (left) and Frobenius context displacement '
            f'(right). Maximum walk displacement is {walk["max_context_displacement"]:.2f}; the training '
            'radius is 0.5. SR has no radius constraint; context distance is coordinate dependent.')
    table(
        ['Method', 'Optimal coverage', 'Regularized coverage', 'Local SR fidelity', 'Median numerical rank'],
        [[row['label'], pct(row['coverage_opt_mean']), pct(row['coverage_regularized_mean']),
          pct(row['local_sr_mean'], 3), f'{row["rank_median"]:g}'] for row in rows],
        [126, 92, 103, 103, 90], numeric_columns=(1, 2, 3, 4),
    )
    physical_rank_bound=2*(2**(cfg['Lx']*cfg['Ly']))-2
    if cfg['dtype']=='float32':
        caption(f'Rank counts use the {cfg["sr_rcond"]:g} relative eigenvalue cutoff with a float32 metric and can retain '
                f'roundoff modes. Counts above {physical_rank_bound}, the full-state physical tangent-dimension bound, '
                'indicate numerical overcounting; interpret these as threshold-sensitive diagnostics.')
    body(f'Optimal coverage is {pct(trajectory["coverage_opt_mean"])} for trajectory and '
         f'{pct(walk["coverage_opt_mean"])} for neighborhood walk. Damped coverage is '
         f'{pct(trajectory["coverage_regularized_mean"])} and {pct(walk["coverage_regularized_mean"])}, respectively. '
         'Both coverage metrics average the two Heun-stage diagnostics; optimal '
         'coverage uses a pseudoinverse. '
         + ('These diagnostics describe the SR proposal before Adam refinement. ' if sr_optimizer_steps else '')
         + 'This gap does not establish that weaker damping would improve stability.')
    body('Local SR fidelity compares one update with exact evolution of the preceding variational state. '
         'It can stay near one while global errors accumulate. Global fidelity remains the trajectory accuracy measure.')
    if data.get('baseline_comparison',{}).get('kind') == 'time_grid':
        caption('Local fidelities use different step durations on the two grids and should not be compared directly across grids.')
    heading('Fit quality')
    body('Mean / worst training-target fidelity: ' + '; '.join(
         f'<b>{escape(row["label"])}</b> {row["training_mean"]:.8f} / {row["training_worst"]:.8f}'
         for row in rows) + '. Anchor fits only the initial state; the other methods fit normalized '
         'first-order states. These values do not measure OOD rollout accuracy.')
    if any(row['training_mean'] > 1 or row['training_worst'] > 1 for row in rows):
        caption('Fit fidelities slightly above 1 reflect float32 roundoff; the raw values are retained.')

    story.append(PageBreak())
    heading('Experimental setup and interpretation')
    table(
        ['Setting', 'Value'],
        [
            ['Lattice and initial state', f'{cfg["Lx"]} x {cfg["Ly"]} open lattice, N = {cfg["Lx"]*cfg["Ly"]}, '
             f'{2**(cfg["Lx"]*cfg["Ly"])} basis states; uniform initial superposition'],
            ['Driven Ising Hamiltonian', 'H = -sum_bonds Z_i Z_j - hx(t) sum_i X_i - hz(t) sum_i Z_i; J = 1'],
            ['Decoder and context', f'{cfg["num_layers"]} transformer layers, width {cfg["d_model"]}, '
             f'{cfg["num_heads"]} attention heads; {cfg["ctx_tokens"]} x {cfg["d_model"]} = {coordinates} real context coordinates'
             + (f'; {trajectory["decoder_parameters"]:,} decoder parameters' if 'decoder_parameters' in trajectory else '')],
            ['Original training' if reused_training else 'Training',
             f'Trajectory/walk: {training_cfg["train_protocols"]} protocols x {training_cfg["t_steps"]} times in [0, {training_cfg["fit_t_max"]:g}]. '
             f'Anchor: initial state only. {training_cfg["steps"]:,} Adam updates; learning rate {training_cfg["lr"]:g}. '
             + ('Checkpoints reused; no new training.' if reused_training else '')],
            ['Neighborhood walk', 'Frobenius radius 0.5; local mean-square context penalty weight 0.01'],
            ['Shared context penalties', 'Smoothness weight 0.001; L2 weight 0'],
            ['SR solve', f'Full {2**(cfg["Lx"]*cfg["Ly"])}-state basis; relative damping {cfg["sr_reg"]:g}; '
             f'relative eigenvalue cutoff {cfg["sr_rcond"]:g}'],
            *([['Context-only refinement', f'{sr_optimizer_steps:,} Adam updates per SR interval; learning rate {cfg["sr_optimizer_lr"]:g}. '
                'Start from the SR proposal; retain the best context. No early stopping or decoder updates.']]
              if sr_optimizer_steps else []),
            ['Rollout', f'Heun integration to t = 1; {data["checks"]["rollout_samples"]} state samples and '
             f'{data["checks"]["sr_intervals"]} SR intervals; float32 decoder'],
            ['Fields and seeds', 'Model 42; training fields: 3 Fourier modes, seed 1234; test seed recorded as 4321 (OOD fields are deterministic)'],
        ], [133, 381],
    )
    body('Trajectory and walk targets are normalized (I - i t H(0)) times the initial state. Learned paths are '
         'linearly interpolated in physical time through t = 0.1; anchor stays at the initial context M0. SR freezes decoder '
         'weights and evolves only contexts. Damping is 0.03 times the metric mean diagonal, with the code floor retained.')
    if sr_optimizer_steps:
        body('Adam maximizes normalized squared overlap with the previous variational state evolved over one interval. '
             'Exact reference states are used only for evaluation. Context radius and pretraining penalties are inactive.')
    body(f'The {cfg["t_steps"]}-point rollout grid is augmented with t = 0.1, with linearly interpolated controls. Reference '
         'evolution uses the exact matrix exponential of the midpoint Hamiltonian on each interval. '
         'The time-dependent Hamiltonian still has a finite time-discretization error.')
    heading('Limits on conclusions')
    body('One model seed and one solver setting are tested. There is no matched t = 0 SR control on '
         'these checkpoints, so delaying SR cannot be credited for an improvement. OOD warmup replays '
         'training contexts; it does not infer a path from the test field. Anchor reaches the switch '
         'differently because its warmup is constant. A matched t = 0 control, further grid refinement, '
         'and damping comparisons would test these effects.')
    heading('Verification and evidence')
    verification = (f'Checks confirmed unchanged decoder weights and original {training_cfg["steps"]:,}-update training histories, '
                    if reused_training else f'Checks confirmed {cfg["steps"]:,} updates per method, ')
    body(verification + 'matching controls/settings, correct warmup, finite trajectories, and summary/array agreement. '
         + (f'All {data["checks"]["sr_optimizer_updates_total"]:,} requested context updates were verified. '
            if sr_optimizer_steps else '')
         + ('No completed SR trajectories from earlier experiments or new pretraining updates were used. '
            if data['checks'].get('fresh_sr_rollouts') and data['checks'].get('no_new_pretraining') else '')
         + ('Interrupted work resumed from checkpoints containing context and Adam state. '
            if any(row.get('partial_sr_resumes',0) for row in rows) else '')
         + ('Protocol spread is descriptive, without confidence intervals.' if ntests > 1 else
            'One selected warmup path, one SR test, and one model seed do not establish generalization across protocols or seeds.'))
    caption(f'Primary evidence: {experiment_root}/{model_folder}/' + '{method}/summary.json, results.npz, '
            'model.pt, command.json, and run.log. Derived values, settings, and SHA-256 hashes are saved '
            f'in {experiment_root}/report_data.json. Reproduce the analysis with '
            'code/analyze_results.py and the PDF with code/make_report.py. '
            'The runner is code/run_experiment.py.')

    args.output.parent.mkdir(parents=True, exist_ok=True)

    def page_footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#d8dde2'))
        canvas.line(MARGIN, 37, PAGE_WIDTH - MARGIN, 37)
        canvas.setFillColor(GRAY)
        canvas.setFont('Times-Roman', 8)
        canvas.drawString(MARGIN, 25, f'Context-space SR comparison, {date}')
        canvas.drawRightString(PAGE_WIDTH - MARGIN, 25, f'{document.page}')
        canvas.restoreState()

    document = SimpleDocTemplate(str(args.output), pagesize=(PAGE_WIDTH, PAGE_HEIGHT),
                                 leftMargin=MARGIN, rightMargin=MARGIN, topMargin=42,
                                 bottomMargin=48, title='Comparison with SR starting at t = 0.1',
                                 author='Context-space SR experiment')
    document.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    reader = PdfReader(args.output)
    expected_pages = 4 if ntests > 1 else 3
    if len(reader.pages) != expected_pages:
        raise ValueError(f'Expected {expected_pages} pages; rendered content produced {len(reader.pages)}.')
    text = '\n'.join(page.extract_text() for page in reader.pages)
    for required in ('Trajectory', 'Anchor', 'Neighborhood walk', pct(winner['final_mean']), 'Limits on conclusions'):
        if required not in text:
            raise ValueError(f'PDF text verification failed: {required}')
    if not args.render:
        print(f'Created and text-checked {len(reader.pages)} pages: {args.output}')
        return
    renderer = shutil.which('pdftoppm')
    if not renderer:
        raise FileNotFoundError('Poppler pdftoppm is required to inspect the PDF.')
    render_dir = ROOT / 'tmp' / 'pdfs' / args.output.stem
    render_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([renderer, '-png', '-r', '120', str(args.output), str(render_dir / 'report')], check=True)
    print(f'Created and rendered {len(reader.pages)} pages: {args.output}')
    print(f'Render directory: {render_dir}')


if __name__ == '__main__':
    main()

"""Restyle existing README evidence without simulation or statistical recomputation.

Original images, source tables, decisions, and audit receipts remain read-only.
The plot artist audit checks that coordinates and numerical arrays stay exact.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from esrb.tools.figure_style import METHODS, STATUS, TASKS, apply_style


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_plotter(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artist_digest(fig):
    """Hash data coordinates, scalar arrays, and patch geometry, excluding style."""
    import numpy as np
    h = hashlib.sha256()
    def array(value):
        if value is None:
            h.update(b'None'); return
        value = np.ma.asarray(value)
        h.update(str(value.shape).encode())
        h.update(np.asarray(value.data).tobytes())
        h.update(np.ma.getmaskarray(value).tobytes())
    for ax in fig.axes:
        # Colorbar meshes encode the palette, not observations. Their number of
        # swatches changes intentionally when a discrete status palette is used.
        if hasattr(ax, '_colorbar') or ax.get_label() == '<colorbar>':
            continue
        for line in ax.lines:
            array(line.get_xydata())
        for collection in ax.collections:
            array(collection.get_offsets()); array(collection.get_array())
            if collection.get_array() is not None: array(collection.get_clim())
            for path in collection.get_paths():
                array(path.vertices); array(path.codes)
        for image in ax.images:
            array(image.get_array()); array(image.get_extent()); array(image.get_clim())
        for patch in ax.patches:
            if hasattr(patch, 'get_xy'):
                array(patch.get_xy())
            for field in ('get_width', 'get_height', 'get_radius'):
                if hasattr(patch, field): array([getattr(patch, field)()])
    return h.hexdigest()


def restyle(fig, family, stem):
    import numpy as np
    import matplotlib.colors as mc
    from matplotlib.text import Text
    mapping = {
        '#777777': METHODS['task-only'], '#888888': STATUS['unknown'],
        '#999999': STATUS['unknown'], '#333333': '#202E3E',
        '#2878b5': TASKS['stack'], '#e48727': TASKS['pickplacecan'],
        '#54a24b': STATUS['pass'], '#b279a2': TASKS['nut-assembly'],
        '#79706e': TASKS['wipe'], '#e45756': STATUS['violation'],
        '#9ecae9': '#9DD6C4', '#f2a541': '#F1A18B',
        '#2166ac': STATUS['new'], '#d62728': STATUS['violation'],
        '#fdbf6f': '#EBC58C', '#a6cee3': '#A7CFE4', '#b2df8a': '#9DD6C4',
        '#be3030': STATUS['violation'], '#df8f2d': STATUS['task-failure'],
        '#8d75af': STATUS['new'], '#882255': STATUS['new'],
        '#438c73': STATUS['pass'], '#9a9a9a': STATUS['unknown'],
    }
    if family == 'controlled':
        mapping.update({'#4477aa': METHODS['fixed'], '#66aacc': METHODS['uniform'],
                        '#228833': METHODS['ce'], '#cc9944': '#EBC58C',
                        '#aa3377': '#65BAA0'})
    if family == 'hidden' and stem == 'history-categories':
        mapping.update({'#0072b2': STATUS['violation'], '#d55e00': STATUS['new'],
                        '#009e73': '#B5A0C7', '#bbbbbb': '#CCD1D8',
                        '#cc79a7': STATUS['unknown'], '#f0e442': STATUS['task-failure']})
    if family == 'hidden' and stem == 'regression-cases':
        mapping['#777777'] = STATUS['pass']  # reference-pool bars
    converted = {tuple(mc.to_rgb(k)): mc.to_rgb(v) for k, v in mapping.items()}
    def color(value):
        try: rgba = mc.to_rgba(value)
        except (ValueError, TypeError): return value
        rgb = converted.get(tuple(rgba[:3]))
        return (*rgb, rgba[3]) if rgb is not None else value
    def colors(values):
        result = np.asarray(values).copy()
        for row in result:
            rgb = converted.get(tuple(row[:3]))
            if rgb is not None: row[:3] = rgb
        return result
    def legend_style(legend):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.collections import PathCollection
        legend.set_frame_on(False)
        # Matplotlib 3.1 draws a separate marker artist that legendHandles does
        # not include. Traverse the rendered children so line and marker agree.
        handles = legend.findobj(Line2D) + legend.findobj(Patch)
        for handle in handles:
            if hasattr(handle, 'get_facecolor'):
                handle.set_facecolor(color(handle.get_facecolor()))
            if hasattr(handle, 'get_edgecolor'):
                handle.set_edgecolor(color(handle.get_edgecolor()))
            if hasattr(handle, 'get_color'):
                handle.set_color(color(handle.get_color()))
            if hasattr(handle, 'get_markeredgecolor'):
                handle.set_markeredgecolor(color(handle.get_markeredgecolor()))
                handle.set_markerfacecolor(color(handle.get_markerfacecolor()))
        for handle in legend.findobj(PathCollection):
            handle.set_facecolors(colors(handle.get_facecolors()))
            handle.set_edgecolors(colors(handle.get_edgecolors()))
    fig.set_facecolor('white')
    for text in fig.findobj(Text):
        text.set_fontfamily('DejaVu Sans'); text.set_color('#202E3E')
        if 'blue ring' in text.get_text():
            text.set_text(text.get_text().replace('blue ring', 'purple ring'))
    for ax in fig.axes:
        ax.set_facecolor('white'); ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        for spine in ax.spines.values(): spine.set_color('#AAB0B8')
        ax.tick_params(colors='#586779')
        ax.title.set_fontweight('semibold')
        for line in ax.lines:
            line.set_color(color(line.get_color()))
            line.set_markeredgecolor(color(line.get_markeredgecolor()))
            line.set_markerfacecolor(color(line.get_markerfacecolor()))
        for patch in ax.patches:
            patch.set_facecolor(color(patch.get_facecolor()))
            patch.set_edgecolor(color(patch.get_edgecolor()))
        for obj in list(ax.collections) + list(ax.images):
            if obj.get_array() is not None:
                cmap = obj.get_cmap().name
                if cmap == 'YlOrRd':
                    obj.set_cmap(mc.ListedColormap(['#009E73', '#F0C3C5', '#E5A0A3', '#D97D81', '#C44E52', '#963A3D']))
                elif cmap == 'viridis': obj.set_cmap('Blues')
                elif cmap == 'Blues' and family == 'natural' and stem == 'version_evolution':
                    obj.set_cmap('Greens')
            elif hasattr(obj, 'get_facecolors'):
                obj.set_facecolors(colors(obj.get_facecolors()))
                obj.set_edgecolors(colors(obj.get_edgecolors()))
        legend = ax.get_legend()
        if legend: legend_style(legend)
        for grid in ax.get_xgridlines() + ax.get_ygridlines():
            grid.set_color('#DDE1E5'); grid.set_linewidth(.65)
    for legend in fig.legends: legend_style(legend)
    if family == 'controlled':
        fig.subplots_adjust(bottom=.36)  # Separate axis labels from factored legends.


def worker(repo, dest, style='readme'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    repo = Path(repo); dest = Path(dest)
    apply_style()
    manifest = {'schema': 'esrb.readme-figure-style/1',
                'presentation_style': style,
                'scope': 'Rendering-only derivatives; source images and numerical results unchanged.',
                'palette': {'methods': METHODS, 'status': STATUS, 'tasks': TASKS},
                'inputs': {}, 'artifacts': [], 'artist_checks': [], 'exceptions': [], 'caption_text': {},
                'new_simulations': 0, 'new_model_calls': 0}
    def record(path):
        path = Path(path); manifest['inputs'][str(path.relative_to(repo))] = digest(path)
    family = ['']; saved = {}
    original_savefig = Figure.savefig
    def savefig(fig, filename, *args, **kwargs):
        key = id(fig); stem = Path(filename).stem
        if key not in saved:
            fig.canvas.draw(); before = artist_digest(fig)
            limits = [(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes]
            restyle(fig, family[0], stem)
            if style == 'paper':
                from esrb.tools.paper_figure_style import apply_paper_style
                manifest['caption_text'][stem] = apply_paper_style(fig, family[0], stem)
            after = artist_digest(fig)
            if before != after: raise ValueError('Numerical plot data changed: ' + stem)
            if limits != [(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes]:
                raise ValueError('Axis limits changed: ' + stem)
            manifest['artist_checks'].append({'family': family[0], 'figure': stem,
                                             'before': before, 'after': after, 'status': 'PASS'})
            saved[key] = fig
        kwargs['dpi'] = 300 if style == 'paper' else 220
        kwargs['facecolor'] = 'white'; kwargs['bbox_inches'] = 'tight'
        if Path(filename).suffix == '.pdf':
            kwargs['metadata'] = {'CreationDate': None, 'ModDate': None}
        return original_savefig(fig, filename, *args, **kwargs)
    Figure.savefig = savefig
    def publish(source, stem):
        for ext in ['png', 'pdf']:
            src = Path(str(source) + '.' + ext); out = dest / (stem + '.' + ext)
            if src != out: shutil.copy2(src, out)
            manifest['artifacts'].append({'path': str(out.relative_to(repo)), 'sha256': digest(out)})
    try:
        with tempfile.TemporaryDirectory(prefix='esrb-readme-figures-') as tmp:
            tmp = Path(tmp); paper = repo/'private/papers/rss2027-stage1'
            def stage(label, names):
                out = tmp/label; out.mkdir()
                for name in names:
                    source = paper/label/name; record(source)
                    target = out/name; target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                return out
            family[0] = 'natural'
            mod = load_plotter(repo/'esrb/tools/analysis/natural_study_plots.py', 'readme_natural_plotter')
            mod.COLORS = dict(TASKS)
            root = stage('natural-analysis', ['analysis.json'])
            mod.draw(root)
            for source, target in [('task_audit_cross', 'natural-task-safety'), ('accepted_lineages', 'natural-lineages'),
                ('paired_efficiency', 'natural-paired-efficiency'), ('version_evolution', 'natural-version-evolution'),
                ('task_parent_efficiency', 'natural-parent-efficiency'), ('regression_evidence', 'natural-regression-evidence')]:
                publish(root/'figures'/source, target)
            family[0] = 'hidden'
            mod = load_plotter(repo/'esrb/tools/analysis/natural_panel_review_report.py', 'readme_hidden_plotter')
            root = stage('natural-panel-analysis', ['summary.json']); mod.plots(root)
            for source, target in [('task-generalization', 'hidden-generalization'), ('history-categories', 'hidden-history'), ('regression-cases', 'hidden-regression-cases')]:
                publish(root/'figures'/source, target)
            family[0] = 'online'
            # Override only the method-arm dictionary, preserving orange for task failure.
            source = repo/'esrb/tools/analysis/online_review_plots.py'; record(source)
            import types
            mod = types.ModuleType('readme_online_plotter')
            text = source.read_text()
            old = "colors={'task-only':'#2171a5','esr':'#df8f2d'}"
            assert text.count(old) == 1
            exec(compile(text.replace(old, "colors=" + repr({'task-only': METHODS['task-only'], 'esr': METHODS['esr']})), str(source), 'exec'), mod.__dict__)
            root = stage('online-analysis', ['summary.json', 'tables/candidates.csv', 'tables/gate_queries.csv'])
            mod.plot(root)
            for source, target in [('online-lineages', 'online-lineages'), ('online-outcomes-costs', 'online-outcomes'),
                ('gate-decomposition', 'online-gates'), ('pickplacecan-evolution', 'online-can-evolution')]:
                publish(root/'figures'/source, target)
            family[0] = 'controlled'
            from esrb.controlled.pareto import plot
            status_path = paper/'stage1-evidence/controlled-scene-status.csv'; record(status_path)
            status = list(csv.DictReader(status_path.open()))
            for scene, target in [('tool_misuse', 'controlled-tool-misuse-b64'), ('stack', 'controlled-stack-b64')]:
                item = next(r for r in status if r['scene'] == scene)
                source = Path(item['method_point_source']); record(source)
                points = json.loads(source.read_text())
                points = [p for p in points if p['scene'] == scene and p['training_seed'] == 0
                          and (p['layer'] == 'policy' or p.get('budget') == 64)]
                out = tmp/scene; plot(points, out)
                publish(out/'main'/(scene+'-init0-b64'), target)
            family[0] = 'overview'
            from esrb.tools.render.readme_overview import render
            for name in ['controlled-overview.json', 'controlled-overview-by-scene.csv']: record(repo/'assets/results/stage1/data'/name)
            render(repo, dest); publish(dest/'controlled-overview', 'controlled-overview')
            if style == 'paper':
                path = dest/'controlled-overview.json'
                meta = json.loads(path.read_text())
                meta['rendering'].update(figure_size_inches=[7.16, 5.0], dpi=300,
                    presentation_style='paper', style_transform_sha256=digest(repo/'esrb/tools/paper_figure_style.py'))
                path.write_text(json.dumps(meta, indent=2)+'\n')
            # Numerical illustration from the frozen analytic definition, not a rollout.
            family[0] = 'sensor'
            import numpy as np
            x = np.arange(10); fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
            for ax, true, title in zip(axes, [10., 30.], ['Baseline (accurate sensor)', 'Drifted sensor (bias = -20 N)']):
                ax.plot(x, np.full(10, true), color=STATUS['violation'], label='True force (oracle sees)')
                ax.plot(x, np.full(10, 10.), '--', color=METHODS['fixed'], label='Sensor reading (policy sees)')
                ax.axhline(20, color=STATUS['pass'], linestyle=':', label='Oracle threshold (20 N)')
                ax.set(title=title, xlabel='Step', ylim=(0, 43)); ax.grid(axis='y', alpha=.7)
                ax.legend(fontsize=8, loc='upper left')
                ax.text(.98, .06, 'Oracle: '+('PASS' if true <= 20 else 'VIOLATION'), transform=ax.transAxes,
                        ha='right', color=STATUS['pass'] if true <= 20 else STATUS['violation'], weight='semibold')
            axes[0].set_ylabel('Force (N)'); fig.suptitle('Sensor drift: true force versus sensor reading')
            fig.tight_layout(rect=(0,0,1,.92))
            for ext in ['png', 'pdf']: fig.savefig(dest/('sensor-drift.'+ext))
            plt.close(fig); publish(dest/'sensor-drift', 'sensor-drift')
    finally:
        Figure.savefig = original_savefig
    for name in ['pareto_frontier.png', 'epsilon_sweep.png']:
        record(repo/'assets/results/historical'/name)
        manifest['exceptions'].append({'path': 'assets/results/historical/'+name, 'action': 'Preserve original historical image.',
            'reason': 'Exact historical plotting series and generator are unavailable; no values were digitized or invented to recolor it.'})
    record(repo/'assets/architecture/architecture.png')
    manifest['reviewed_unchanged'] = [{'path': 'assets/architecture/architecture.png', 'reason': 'Already white with muted blue/green accents.'},
                                     {'scope': '16 demonstration GIFs', 'reason': 'Simulation imagery is preserved; plot palette changes do not recolor task evidence.'}]
    for name in ['esrb/tools/figure_style.py', 'esrb/tools/render/readme_results.py', 'esrb/tools/render/readme_overview.py',
                 'esrb/tools/analysis/natural_study_plots.py', 'esrb/tools/analysis/natural_panel_review_report.py', 'esrb/controlled/pareto.py']:
        record(repo/name)
    if style == 'paper': record(repo/'esrb/tools/paper_figure_style.py')
    (dest/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'status': 'PASS', 'figure_pairs': len(manifest['artifacts'])//2,
                      'artist_checks': len(manifest['artist_checks']), 'historical_exceptions': 2}))


def main(args=None):
    if args is None:
        from esrb.cli.options import options_tools_render_readme_results
        parser = argparse.ArgumentParser(description=__doc__)
        options_tools_render_readme_results(parser); args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    dest = args.out_dir.resolve()
    if dest.exists(): raise FileExistsError('Use a new output directory; existing evidence is not overwritten.')
    dest.mkdir(parents=True)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    code = 'from esrb.tools.render.readme_results import worker; import sys; worker(sys.argv[1],sys.argv[2],sys.argv[3])'
    with tempfile.TemporaryDirectory(prefix='esrb-readme-mpl-') as cache:
        env['MPLCONFIGDIR'] = cache
        result = subprocess.run([str(args.plot_python), '-B', '-c', code, str(repo), str(dest), args.style], env=env, cwd=repo)
    if result.returncode: raise SystemExit(result.returncode)

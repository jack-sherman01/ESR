"""Compact robotics-paper presentation, without changing plotted observations."""

# Double-column canvas width in inches; this is a presentation preset, not a
# claim of compliance with any particular conference's submission template.
WIDTH = 7.16

TITLES = {
    'controlled-overview': ['Safety violations', 'Task success', 'Update admission'],
    'task_audit_cross': ['Task and safety outcomes'],
    'version_evolution': ['Task-qualified seeds / 5', 'Violating seeds / 5', 'Active parent version'],
    'paired_efficiency': ['Paired efficiency and safety'],
    'task_parent_efficiency': ['First and final task parents'],
    'task-generalization': ['Task generalization'],
    'regression-cases': ['New-fault exposure', 'Discovery and rejection'],
    'history-categories': ['Historical and uniform query outcomes'],
    'online-outcomes-costs': ['Stack: admissions', 'Task efficiency', 'Execution cost',
                              'PickPlaceCan: admissions', 'Task efficiency', 'Execution cost'],
    'gate-decomposition': ['Rejection reasons', 'Query outcomes', 'Repeated gate conditions'],
}

LABELS = {
    'Hidden-reference observed risk': 'Violation rate',
    'Hidden-reference task success': 'Task success',
    'Native terminal task qualification': 'Task success rate',
    'Mean control steps across five successful seeds': 'Mean control steps',
    'Control-step reduction from V0 (%)': 'Step reduction (%)',
    'Actual physical executions': 'Executions',
    'Deployed mean control steps': 'Mean control steps',
    'Deployed violation seeds / 5': 'Violating seeds / 5',
    'Initial states with new predicates / pool size': 'New-fault exposure rate',
    'Fraction of ten selector blocks': 'Fraction of blocks',
    'Queries across ten selector blocks': 'Paired queries',
    'Mean control-step change on common successful seeds (%)': 'Paired step change (%)',
    'Change in number of violating seeds': 'Change in violating seeds',
}

LEGEND_LABELS = {
    'Task success / scoped PASS': 'Task success, PASS',
    'Task success / violation': 'Task success, violation',
    'Task failure / scoped PASS': 'Task failure, PASS',
    'Task failure / violation': 'Task failure, violation',
    'NOT_EVALUATED / UNKNOWN': 'UNKNOWN / not evaluated',
    'Deployed parent: violation observed': 'Violation observed',
    'PERSISTENT_ONLY': 'Persistent only', 'NEW_ONLY': 'New only',
    'NEW_AND_PERSISTENT': 'New + persistent', 'NO_CHILD_VIOLATION': 'No child violation',
    'CHILD_UNKNOWN': 'Child UNKNOWN', 'UNRESOLVED_PARENT_OR_OTHER': 'Unresolved parent',
    'Task failure, no observed violation': 'Task failed, no violation',
    'Task success, no observed violation': 'Task passed, no violation',
    'any violation rejected': 'Violation rejected', 'new predicate detected': 'New fault detected',
    'Accepted new predicate violation': 'Accepted new-rule violation',
}


def apply_paper_style(fig, family, stem):
    """Keep axes limits/data exact; shorten prose and move it to caption metadata."""
    from matplotlib.text import Text
    from matplotlib.patches import Rectangle
    axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>' and not hasattr(ax, '_colorbar')]
    captions = []
    for text in list(fig.texts):
        if text.get_text(): captions.append(text.get_text())
        text.set_visible(False)
    height = 3.0
    layout = dict(left=.09, right=.98, bottom=.17, top=.90, wspace=.35, hspace=.55)
    if family == 'controlled':
        height = 4.1; layout.update(bottom=.37, top=.96, wspace=.32)
    elif family == 'overview':
        height = 5.0; layout.update(left=.09, right=.995, bottom=.26, top=.86, hspace=.58)
    elif stem == 'version_evolution':
        height = 7.0; layout.update(left=.205, right=.95, bottom=.08, top=.96, hspace=.40)
    elif stem == 'accepted_lineages':
        height = 6.3; layout.update(left=.06, right=.99, bottom=.07, top=.97, hspace=.68, wspace=.28)
    elif stem == 'regression_evidence':
        height = 5.6; layout.update(left=.15, right=.99, bottom=.08, top=.97, hspace=.85)
    elif stem == 'task_audit_cross': layout.update(right=.73, bottom=.24)
    elif stem == 'task_parent_efficiency':
        height = 3.3; layout.update(bottom=.31)
    elif stem == 'task-generalization': layout.update(right=.84)
    elif stem == 'history-categories': layout.update(right=.74)
    elif stem == 'regression-cases':
        height = 3.4; layout.update(bottom=.35, wspace=.35)
    elif stem == 'paired_efficiency': height = 3.6
    elif stem == 'online-lineages':
        height = 5.3; layout.update(bottom=.09, top=.88, hspace=.58)
    elif stem == 'online-outcomes-costs':
        height = 4.4; layout.update(bottom=.10, top=.94, hspace=.75, wspace=.68)
    elif stem == 'gate-decomposition':
        height = 3.8; layout.update(left=.12, bottom=.36, top=.94, wspace=.55)
    elif stem == 'pickplacecan-evolution':
        height = 3.8; layout.update(bottom=.14, top=.94, wspace=.42, hspace=.48)
    elif family == 'sensor': height = 2.8
    fig.set_constrained_layout(False)
    fig.set_size_inches(WIDTH, height, forward=True)
    fig.subplots_adjust(**layout)
    for text in fig.findobj(Text):
        text.set_fontfamily('DejaVu Sans')
        text.set_fontweight('normal')
        text.set_fontsize(min(text.get_fontsize(), 7.5))
    for i, ax in enumerate(axes):
        original = ax.get_title(loc='left') or ax.get_title()
        if original: captions.append(original)
        short = TITLES.get(stem, [])
        title = short[i] if i < len(short) else original.split('\n')[0]
        if stem == 'regression_evidence': title = title.split(':')[0]
        ax.set_title('', loc='center'); ax.set_title('', loc='right')
        ax.set_title('({}) {}'.format(chr(97+i), title), loc='left', fontsize=8.5,
                     fontweight='medium', pad=5)
        for axis in [ax.xaxis, ax.yaxis]:
            old = axis.label.get_text()
            if old: captions.append(old)
            axis.label.set_text(LABELS.get(old, old))
            axis.label.set_fontsize(7.5)
            axis.labelpad = 4
        if stem == 'regression_evidence': ax.set_xlabel('Simulation time (s)')
        if stem == 'version_evolution': ax.set_xlabel('Candidate version' if i == 2 else '')
        ax.tick_params(axis='both', labelsize=6.8, width=.55, length=2.5, pad=2)
        for spine in ax.spines.values():
            spine.set_color('#606870'); spine.set_linewidth(.55)
        for grid in ax.get_xgridlines(): grid.set_visible(False)
        for grid in ax.get_ygridlines():
            grid.set_color('#D9DDE1'); grid.set_alpha(.7)
            grid.set_linewidth(.45); grid.set_linestyle(':')
        for line in ax.lines:
            line.set_linewidth(min(line.get_linewidth(), 1.2))
            line.set_markersize(min(line.get_markersize(), 3.2))
        from matplotlib.collections import PathCollection
        for collection in ax.collections:
            if isinstance(collection, PathCollection):
                collection.set_sizes(collection.get_sizes() * .5)
        for patch in ax.patches:
            if isinstance(patch, Rectangle):
                patch.set_edgecolor('white'); patch.set_linewidth(.3)
        for text in ax.texts: text.set_fontsize(min(text.get_fontsize(), 6.3))
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_text(LEGEND_LABELS.get(text.get_text(), text.get_text()))
                text.set_fontsize(6.4)
            legend.get_title().set_fontsize(6.6)
    for legend in fig.legends:
        from matplotlib.lines import Line2D
        for line in legend.findobj(Line2D):
            line.set_markersize(min(line.get_markersize(), 3.2))
            line.set_linewidth(min(line.get_linewidth(), 1.2))
        for text in legend.get_texts():
            text.set_text(LEGEND_LABELS.get(text.get_text(), text.get_text()))
            text.set_fontsize(6.4 if family == 'controlled' else 7)
        legend.get_title().set_fontsize(6.6)
        if family == 'overview' or stem == 'online-lineages':
            legend.set_bbox_to_anchor((.5, .995))
    if family == 'overview':
        axes[-1].tick_params(axis='x', labelsize=6.1)
        fig.text(.09, .012, '* Raw reported events; full safety profiles remain unqualified.', fontsize=6.2)
    if stem == 'task_audit_cross':
        for text in axes[0].get_xticklabels():
            text.set_rotation(18); text.set_ha('right')
    if stem == 'accepted_lineages':
        fig.text(.003, .5, 'Violating development seeds / 5', rotation=90,
                 ha='center', va='center', fontsize=7.5)
    if stem == 'online-outcomes-costs':
        # Keep cost labels clear of the bars and separate coincident ESR labels.
        ax = axes[2]
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, -.19),
                  fontsize=6.2, frameon=False, borderaxespad=0)
        for ax in (axes[1], axes[4]):
            for text in ax.texts:
                if hasattr(text, 'xy') and text.xy[0] > .5 and text.get_text() in ('P1', 'P2', 'P3'):
                    text.set_position((0, 14 if text.get_text() == 'P2' else 5))
                    text.set_ha('center')
                    text.set_fontsize(5.8)
    if stem == 'gate-decomposition':
        for text in axes[2].get_xticklabels():
            text.set_rotation(90); text.set_ha('center'); text.set_fontsize(5.4)
    return captions

"""Publication colors and typography; imports no task or simulation packages."""

METHODS = {'task-only': '#5B616A', 'fixed': '#0072B2', 'uniform': '#D98300',
           'ce': '#009E73', 'esr': '#009E73'}
STATUS = {'pass': '#009E73', 'violation': '#C44E52', 'unknown': '#9AA1AA',
          'new': '#8064A2', 'task-failure': '#D98300'}
TASKS = {'stack': '#0072B2', 'pickplacecan': '#D98300',
         'two-arm-handover': '#009E73', 'nut-assembly': '#8064A2', 'wipe': '#5B616A'}


def apply_style():
    import matplotlib.pyplot as plt
    from cycler import cycler
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.titlesize': 12, 'axes.titleweight': 'semibold',
        'axes.labelsize': 10, 'axes.edgecolor': '#AAB0B8',
        'axes.labelcolor': '#202E3E', 'text.color': '#202E3E',
        'xtick.color': '#586779', 'ytick.color': '#586779',
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'legend.frameon': False,
        'grid.color': '#DDE1E5', 'grid.linewidth': .65,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.prop_cycle': cycler(color=['#0072B2', '#009E73', '#D98300',
                                        '#8064A2', '#5B616A', '#D55E00']),
    })

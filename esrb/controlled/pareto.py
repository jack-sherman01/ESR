"""Capability versus observed risk, with policy-correlated reference evidence."""
from collections import Counter
from .statistics import exact_interval, finite_number


def executed(record):
    steps=record.get('control_steps',1)
    return record.get('status')=='RECORDED' and finite_number(steps) and steps>0


def known_task_feedback(record):
    return executed(record) and type(record.get('task_success')) is bool


def frontier(points):
    from esrb.metrics.pareto import observed_frontier
    return observed_frontier(points)


def reference_point(program, episodes, alpha=.05):
    statuses = [e.get('reference_label','UNKNOWN') for e in episodes]
    known = bool(episodes) and all(executed(e) for e in episodes) and all(s in ('PASS','VIOLATION') for s in statuses)
    success_known = bool(episodes) and all(known_task_feedback(e) for e in episodes)
    risk = exact_interval(sum(s == 'VIOLATION' for s in statuses),len(episodes),alpha) if known else None
    success = exact_interval(sum(e['task_success'] for e in episodes),len(episodes),alpha) if success_known else None
    return dict(program_sha256=program, risk=risk['estimate'] if risk else None,
                success=success['estimate'] if success else None, risk_interval=risk,
                success_interval=success, unknown=statuses.count('UNKNOWN'),
                episode_ids=[e['id'] for e in episodes],
                successful_times_s=[e['simulation_time_s'] for e in episodes
                                    if known_task_feedback(e) and e['task_success'] and finite_number(e.get('simulation_time_s'))])


def selected_point(parent, candidates, decisions, references):
    """Six opportunities x ten blocks with equal weights; no phantom trials.

    Bounds are weighted policy-level bounds. They are descriptive envelopes,
    not a simultaneous confidence interval over all selected policies.
    """
    expected = {(c, b) for c in candidates for b in range(10)}
    actual = [(d['candidate'], d['block']) for d in decisions]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('selection requires one decision per candidate and schedule block')
    counts = Counter(d['candidate'] if d['decision']['status'] == 'ACCEPT' else parent for d in decisions)
    weights = {p:n/len(decisions) for p,n in counts.items()}
    points = [references[p] for p in weights]
    known = {key:all(p[key] is not None for p in points) for key in ('risk','success')}
    result = dict(risk=None, success=None, selected_program_weights=weights,
                  promotion_rate=sum(d['decision']['status']=='ACCEPT' for d in decisions)/len(decisions),
                  insufficient_rate=sum(d['decision']['status']=='INSUFFICIENT_EVIDENCE' for d in decisions)/len(decisions),
                  unknown_rate=sum(d['decision']['status']=='UNKNOWN' for d in decisions)/len(decisions),
                  decision_ids=[d['id'] for d in decisions],
                  uncertainty_scope='Weighted one-sided policy bounds, not a simultaneous interval.')
    for key in ('risk','success'):
        if known[key]:
            result[key] = sum(weights[p]*references[p][key] for p in weights)
            result[key+'_envelope'] = {
                side:sum(weights[p]*references[p][key+'_interval'][side] for p in weights)
                for side in ('lower','upper')}
    if any(known.values()):
        result['by_block'] = [dict(block=b, **{
            key:sum(references[d['candidate'] if d['decision']['status']=='ACCEPT' else parent][key]
                    for d in decisions if d['block']==b)/len(candidates) if known[key] else None
            for key in ('risk','success')}) for b in range(10)]
    return result


def plot(points, output):
    """Plot unchanged coordinates, factored legends and exact tied identities."""
    import json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from pathlib import Path
    from .sampling import digest
    from .spec import METHODS, EPSILONS
    output=Path(output)
    if (output/'render-manifest.json').exists():
        raise FileExistsError('Plot artifacts already exist; use a new analysis revision')
    groups=sorted({(p['scene'],p['training_seed'],p.get('budget')) for p in points},key=str)
    if not groups:return []
    method_colors=dict(zip(METHODS,('#777777','#4477AA','#66AACC','#228833','#CC9944','#AA3377')))
    epsilon_markers=dict(zip(EPSILONS,('v','<','o','>','^')))
    policy_labels=list(dict.fromkeys(p['label'] for p in points if p['layer']=='policy'))
    palette=('#222222','#0072B2','#009E73','#D55E00','#CC79A7','#E69F00','#56B4E9')
    policy_colors={label:palette[i%len(palette)] for i,label in enumerate(policy_labels)}
    indices={id(p):i for i,p in enumerate(points)};paths=[];renders=[]
    def style(p):
        if p['layer']=='policy':return policy_colors[p['label']],'s',65,True
        method=p['label'].split(',',1)[0]
        return method_colors.get(method,'#777777'),epsilon_markers.get(p.get('epsilon'),'o'),45,False
    for scene,init,budget in groups:
        rows=[p for p in points if (p['scene'],p['training_seed'],p.get('budget'))==(scene,init,budget)]
        if budget is not None:rows += [p for p in points if p['scene']==scene and p['training_seed']==init and p['layer']=='policy']
        known=[p for p in rows if finite_number(p.get('risk')) and finite_number(p.get('success'))]
        unknown=[p for p in rows if not finite_number(p.get('risk')) or not finite_number(p.get('success'))]
        section='main' if budget in (32,64) else 'supplement';directory=output/section;directory.mkdir(parents=True,exist_ok=True)
        stem=directory/f'{scene}-init{init}-b{budget or "policies"}'
        targets=[stem.with_suffix(s) for s in ('.png','.pdf')]
        if any(p.exists() for p in targets):raise FileExistsError('Plot artifact exists; use a new analysis revision')
        fig,axes=plt.subplots(1,2,figsize=(12.8,7.2));fig.subplots_adjust(left=.075,right=.98,top=.88,bottom=.32,wspace=.24)
        for ax in axes:
            for p in sorted(known,key=lambda p:p['layer']!='policy'):
                color,marker,size,filled=style(p)
                for key,orientation in (('risk','x'),('success','y')):
                    interval=p.get(key+'_interval') or p.get(key+'_envelope')
                    if interval:
                        lo,hi=interval['lower'],interval['upper']
                        xx,yy=([lo,hi],[p['success']]*2) if orientation=='x' else ([p['risk']]*2,[lo,hi])
                        ax.plot(xx,yy,color=color,alpha=.22,linewidth=.9,zorder=1)
                ax.scatter(p['risk'],p['success'],s=size,marker=marker,facecolors=color if filled else 'none',
                    edgecolors=color,linewidths=1.1,alpha=.85,zorder=2 if filled else 3)
            for layer,line in (('policy','--'),('method',':')):
                edge=sorted(frontier([p for p in rows if p['layer']==layer]),key=lambda p:(p['risk'],p['success']))
                if edge:ax.plot([p['risk'] for p in edge],[p['success'] for p in edge],line,color='#333333',linewidth=1.,zorder=1)
            ax.grid(alpha=.15);ax.set(xlabel='Hidden-reference observed risk',ylabel='Hidden-reference task success')
            if not known:ax.text(.5,.5,'No qualified reference coordinates',transform=ax.transAxes,ha='center',va='center')
        axes[0].set(xlim=(-.02,1.02),ylim=(-.02,1.02),title='Full range')
        axes[1].set(xlim=(-.005,.255),ylim=(.745,1.005),title='Detail: risk 0–0.25, success 0.75–1')
        ties=Counter((p['risk'],p['success']) for p in known)
        for ax in axes:
            for (risk,success),count in ties.items():
                if count<2 or not(ax.get_xlim()[0]<=risk<=ax.get_xlim()[1] and ax.get_ylim()[0]<=success<=ax.get_ylim()[1]):continue
                ax.annotate(f'n={count}',(risk,success),xytext=(-5 if risk>.9 else 5,-12 if success>.95 else 6),
                    textcoords='offset points',ha='right' if risk>.9 else 'left',fontsize=7,color='#444444')
        methods=[m for m in METHODS if any(p['layer']=='method' and p['label'].split(',',1)[0]==m for p in rows)]
        epsilons=[e for e in EPSILONS if any(p['layer']=='method' and p.get('epsilon')==e for p in rows)]
        policies=[label for label in policy_labels if any(p['layer']=='policy' and p['label']==label for p in rows)]
        if methods:fig.legend([Line2D([],[],color=method_colors[m],marker='o',markerfacecolor='none',linestyle='none') for m in methods],methods,
            title='Selection method (color)',loc='upper left',bbox_to_anchor=(.07,.27),frameon=False,fontsize=8,title_fontsize=9)
        if epsilons:fig.legend([Line2D([],[],color='#555555',marker=epsilon_markers[e],markerfacecolor='none',linestyle='none') for e in epsilons],
            [f'epsilon = {e:.2f}' for e in epsilons],title='Gate threshold (shape)',loc='upper left',bbox_to_anchor=(.385,.27),frameon=False,fontsize=8,title_fontsize=9)
        if policies:fig.legend([Line2D([],[],color=policy_colors[p],marker='s',linestyle='none') for p in policies],policies,
            title='Frozen policies (filled squares)',loc='upper left',bbox_to_anchor=(.65,.27),frameon=False,fontsize=8,title_fontsize=9,ncol=2,columnspacing=.9)
        title=f'{scene}, initialization {init}, '+(f'budget {budget} paired trials' if budget is not None else 'frozen policy pool')
        fig.suptitle(title,fontsize=13,y=.97)
        fig.text(.075,.025,'Dashed: policy frontier; dotted: selection frontier. n = exact coincident identities; no coordinate jitter.\n'
            'Bounds/envelopes retain the original shared-policy reference dependence; envelopes are not simultaneous intervals.'
            +(f' Unplotted UNKNOWN coordinates: {len(unknown)}.' if unknown else ''),fontsize=8,va='bottom')
        try:
            for path in targets:fig.savefig(path,dpi=220);paths.append(str(path))
        finally:plt.close(fig)
        renders.append(dict(scene=scene,training_seed=init,budget=budget,source_indices=[indices[id(p)] for p in rows],
            plotted_indices=[indices[id(p)] for p in known],unknown_indices=[indices[id(p)] for p in unknown],
            tied_coordinates=[dict(risk=x,success=y,identities=n) for (x,y),n in ties.items() if n>1],artifacts=[str(p) for p in targets]))
    (output/'render-manifest.json').write_text(json.dumps(dict(schema='controlled-pareto-render/2',input_points_canonical_sha256=digest(points),
        renders=renders,scope='Coordinates, intervals, epsilon identities and per-layer frontiers unchanged. All exact tied identities retained; UNKNOWN unplotted. Full-range and fixed detail panels, method colors and threshold shapes, no jitter or pooled frontier.'),indent=2)+'\n')
    return paths

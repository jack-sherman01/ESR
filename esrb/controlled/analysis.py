"""New-source analysis of immutable completed experiments, without new choices."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import math
import subprocess
import os

from .execution import read,write,sha,verify_sources
from .sampling import digest


def table(path,rows,fields):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def review_context(root):
    """Resolve actual human bookkeeping without creating a review result."""
    root=Path(root);path=root/'review/status.json';scope='Evidence-root human review'
    if not path.exists() and (root/'qualification-import.json').exists():
        from .continuation import verify
        verify(root)
        origin=Path(read(root/'qualification-import.json')['origin'])
        path=origin/'review/status.json';scope='Qualification-origin review; continuation preserves original qualification episode identities.'
    binding=dict(path=str(path),sha256=sha(path)) if path.exists() else None
    state=read(path) if binding else dict(status='PENDING_HUMAN_REVIEW',human_process_complete=False,
        reason='No actual human review status is present at the evidence or qualification origin.')
    return state,binding,scope


def uncertainty(points):
    rows=[]
    for point in points:
        row={k:point.get(k) for k in ('scene','training_seed','layer','budget','epsilon','label','risk','success','promotion_rate','insufficient_rate','unknown_rate')}
        row['point_id']=digest(point)
        row['interval_scope']='One-sided policy bounds or weighted policy-level envelopes; not simultaneous.'
        for key in ('risk','success'):
            interval=point.get(key+'_interval') or point.get(key+'_envelope') or {}
            row[key+'_lower']=interval.get('lower');row[key+'_upper']=interval.get('upper')
            values=[b[key] for b in point.get('by_block',[]) if b.get(key) is not None]
            row[key+'_block_sd']=statistics.stdev(values) if len(values)>1 else None
            row[key+'_block_min']=min(values) if values else None
            row[key+'_block_max']=max(values) if values else None
        rows.append(row)
    return rows


def query_coverage(design):
    """Describe charged strata without reading any current or hidden outcomes."""
    rows=[]
    for entry in design:
        counts=Counter()
        for query in entry['queries']:
            point=query['point']
            if point['slot']=='risk':
                if point['sampling']!='iid-product':raise ValueError('risk stratum contains a directed query')
                kind='risk_iid'
            elif point.get('source')=='frozen-boundary':kind='boundary'
            elif point.get('split')=='history':kind='historical_counterexample'
            else:kind='uniform_directed' if entry['method'].startswith('uniform-') else 'uniform_fallback'
            counts[kind]+=1
        expected=0 if entry['method']=='task-only' else entry['budget']
        if sum(counts.values())!=expected or counts['risk_iid']!=(math.ceil(.8*expected) if expected else 0):
            raise ValueError('charged query stratum allocation differs from the frozen budget')
        rows.append({k:entry[k] for k in ('instance','scene','training_seed','parent','candidate','block','method','budget')} |
                    {name:counts[name] for name in ('risk_iid','boundary','historical_counterexample','uniform_directed','uniform_fallback')} |
                    dict(logical_paired_trials=expected,logical_execution_queries=2*expected,
                         native_reset_coordinate_boundaries=sum(bool(q['point'].get('native_reset_boundary')) for q in entry['queries'])))
    return rows


def plot_strength(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths=[];output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for scene,seed in sorted({(r['scene'],r['training_seed']) for r in rows}):
        selected=sorted([r for r in rows if (r['scene'],r['training_seed'])==(scene,seed)],key=lambda r:r['value'])
        fig,axes=plt.subplots(1,2,figsize=(9,4))
        for ax,key,label in zip(axes,('risk','success'),('Observed violation rate','Task success rate')):
            known=[r for r in selected if r.get(key) is not None]
            if known:
                values=[r[key] for r in known]
                low=[r[key]-r[key+'_interval']['lower'] for r in known]
                high=[r[key+'_interval']['upper']-r[key] for r in known]
                ax.errorbar([r['value'] for r in known],values,yerr=[low,high],fmt='o-',capsize=3)
            else:ax.text(.5,.5,'UNKNOWN: no complete reference',ha='center',transform=ax.transAxes)
            ax.set(xlabel=f'{selected[0]["field"]} ({selected[0]["unit"]})',ylabel=label,ylim=(-.02,1.02))
        fig.suptitle(f'{scene}, initialization {seed}: frozen intervention strength')
        fig.tight_layout()
        for suffix in ('.png','.pdf'):
            target=output/f'{scene}-init{seed}{suffix}';fig.savefig(target,dpi=220);paths.append(str(target))
        plt.close(fig)
    return paths


def export(study,evidence_root):
    """Read-only evidence access. Results never feed a controller or scheduler."""
    from .reporting import qualification
    from .integrity import audit
    root=Path(evidence_root).absolute();output=study.root/'analysis'
    if root.resolve()==study.root.resolve():raise ValueError('analysis needs a separate new revision root')
    protocol=read(root/'protocol.json')
    if study.protocol['analysis_of']['protocol_sha256']!=protocol['protocol_sha256']:
        raise ValueError('analysis evidence protocol binding changed')
    verify_sources(root)
    human_review,review_binding,review_scope=review_context(root)
    audit_binding=study.protocol.get('analysis_qualification_audit')
    audit_root=Path(audit_binding['root']) if audit_binding else None
    if audit_binding and any(sha(audit_root/name)!=value for name,value in audit_binding['documents'].items()):
        raise ValueError('analysis qualification audit changed')
    qualification_matrix=qualification(root,supplemental_audit_root=audit_root)
    if any(r['status']!='PASS' for r in qualification_matrix):
        raise ValueError('analysis blocked: measurement qualification is incomplete')
    if read(root/'comparison/status.json')['status']!='COMPLETE' or read(root/'severity-status.json')['status']!='COMPLETE':
        raise ValueError('finish immutable decisions, references, plots and strength runs first')
    integrity=audit(root)
    if integrity['status']!='PASS':raise ValueError('analysis blocked: evidence integrity failed')
    names=['protocol.json','source-hashes.json','external-hashes.json','coordinator.json',
           'admission-qualification.json','replay-checks.json','qualification-manifest.json',
           'supplemental-qualification.json','programs.json','calibration-limits.json',
           'comparison/pre-reference-design.json','comparison/query-design.json','comparison/decisions.json','comparison/reference-points.json',
           'comparison/pareto-points.json','comparison/pareto-provenance.json',
           'comparison/reference-classifications.json','comparison/method-outcomes.json',
           'domains.json','comparison/costs.json','comparison/status.json','severity-results.json',
           'severity-status.json']
    names += [str(p.relative_to(root)) for p in sorted((root/'phases').glob('*.json'))]
    hashes={name:sha(root/name) for name in names}
    output.mkdir(parents=True,exist_ok=False)
    write(output/'directed-boundary-domains.json',dict(domains=read(root/'domains.json'),
        source_sha256=sha(root/'domains.json'),
        scope='Original source-bound reset domains. Native seed-only domains without a directed coordinate declaration have no geometric boundary coverage; a newer capability cannot upgrade an older cohort. Native coordinate witnesses remain directed, never IID risk samples.'))
    write(output/'measurement-qualification-reaudited.json',dict(qualification=qualification_matrix,
        scope='Read-only current qualification checks on unchanged original episodes and optional bound computational supplement. No original labels or report rewritten.'))
    if audit_binding:
        write(output/'qualification-with-computational-supplement.json',dict(qualification=qualification_matrix,audit=audit_binding,
            scope='New reporting-only source-bound qualification audit. Original report, episodes, labels, decisions and hidden observations retained unchanged.'))
    points=read(root/'comparison/pareto-points.json');doses=read(root/'severity-results.json')
    original_outcomes=read(root/'comparison/method-outcomes.json')
    from .comparison import reference_classification
    from .outcomes import summarize
    references=read(root/'comparison/reference-points.json')
    original_classes=read(root/'comparison/reference-classifications.json')
    classes={}
    for instance in read(root/'programs.json'):
        parent=instance['programs'][0]['sha256']
        for program in instance['programs'][1:]:
            child=program['sha256'];classes[child]=reference_classification(references[parent],references[child])
    outcomes=summarize(read(root/'comparison/decisions.json'),classes)
    write(output/'reference-classifications-reaudited.json',classes)
    write(output/'classification-reaudit.json',dict(
        scope='Reporting-only reanalysis of unchanged hidden observations; no gate decisions or physical labels changed.',
        criterion='At least 5% successful-execution time improvement also requires no observed task-success loss and certified noninferiority.',
        original_classifications=original_classes,
        changed_effective_improvement=[p for p in classes if classes[p].get('effective_improvement')!=original_classes[p].get('effective_improvement')]))
    interval_rows=uncertainty(points)
    write(output/'uncertainty.json',interval_rows)
    table(output/'uncertainty.csv',interval_rows,list(interval_rows[0]))
    table(output/'method-outcomes.csv',outcomes,[k for k in outcomes[0] if k!='states'])
    table(output/'method-outcomes-original.csv',original_outcomes,[k for k in original_outcomes[0] if k!='states'])
    strength=[]
    for row in doses:
        item={k:row.get(k) for k in ('scene','training_seed','field','value','unit','program_sha256','risk','success','unknown')}
        for key in ('risk','success'):
            interval=row.get(key+'_interval') or {}
            for side in ('lower','upper'):item[key+'_'+side]=interval.get(side)
        strength.append(item)
    table(output/'strength.csv',strength,list(strength[0]))
    costs=[]
    for phase in sorted((root/'phases').glob('*.json')):
        # Phase-batched execution preserves per-batch receipts alongside the
        # final aggregate. They are the same executions, not extra samples.
        if '-part-' in phase.stem and (root/'phases'/(phase.stem.split('-part-')[0]+'.json')).exists():
            continue
        rows=read(phase).get('results',[])
        counts=Counter(r.get('status','UNKNOWN') for r in rows)
        costs.append(dict(phase=phase.stem,records=len(rows),unique_episode_ids=len({r['id'] for r in rows}),
            recorded=counts['RECORDED'],blocked=counts['BLOCKED'],trained=counts['TRAINED'],
            constructed=counts['CONSTRUCTED'],training_reused=sum(r.get('training_mode')=='REUSED' for r in rows),
            checkpoint_artifact_bytes=sum(r.get('checkpoint_artifact_bytes',0) for r in rows),
            cache_hits=sum(bool(r.get('cache_hit')) for r in rows),
            evidence_bytes=sum(r.get('bytes',0) for r in rows),wall_s=read(phase).get('wall_s'),
            worker_cpu_time_scope='Coordinator wall time; not summed worker CPU time.'))
    table(output/'phase-costs.csv',costs,list(costs[0]))
    write(output/'phase-costs.json',costs)
    coverage=query_coverage(read(root/'comparison/query-design.json'))
    table(output/'query-strata.csv',coverage,list(coverage[0]))
    write(output/'query-strata.json',coverage)
    costs_query=read(root/'comparison/costs.json')
    # Descriptive summaries retain every scene and initialization separately.
    lines=['# Controlled validation: immutable evidence analysis','',
        f'Evidence scope: {len(protocol["scenes"])} configurations, {len(protocol["instances"])} parent initializations.',
        f'Evidence protocol: `{protocol["protocol_sha256"]}`.',
        f'Analysis source: `{study.protocol["source_sha256"]}`.','',
        'No candidates, decisions, labels, thresholds or hidden samples were changed. Human review remains external.',
        'Derived reference classifications are reaudited under the frozen no-success-loss efficiency criterion. '
        '`classification-reaudit.json` preserves original classifications and lists changed effective-improvement conclusions; '
        '`method-outcomes-original.csv` preserves original summaries. Gate decisions and Pareto coordinates remain unchanged.',
        'The 23-configuration experiment is incomplete unless all 23 qualifications and required human reviews exist.','',
        '## Execution and query costs','',
        '| Phase | Records | Unique IDs | Cache hits | Bytes | Coordinator wall seconds |',
        '|---|---:|---:|---:|---:|---:|']
    for r in costs:lines.append(f'| {r["phase"]} | {r["records"]} | {r["unique_episode_ids"]} | {r["cache_hits"]} | {r["evidence_bytes"]} | {r["wall_s"]} |')
    lines+=['',f'Method executions: {costs_query["actual_unique_executions"]} physical/numerical executions; '
        f'{costs_query["logical_execution_queries"]} charged execution queries at epsilon 0.09. '
        'A paired trial charges two executions. Exact/empirical and threshold scans reuse executions while retaining logical costs.',
        'Training, development, calibration, history, admission, measurement, profiling, methods, hidden reference and strength are separate rows.',
        'Source capture, analysis and human effort are not assigned fabricated simulation costs.','',
        '`query-strata.csv` records the actual IID risk, frozen boundary, historical counterexample, uniform directed '
        'and uniform fallback counts for every candidate/block/method/budget. Uniform fallback does not establish '
        'geometric boundary coverage. Native seed domains without explicit coordinate bounds have no frozen boundary '
        'points in the original design. Counts describe charged paired queries once; epsilon scans reuse them.','',
        '## Hidden-reference uncertainty','',
        '`uncertainty.csv` preserves each scene, initialization, budget, epsilon and identity. Policy risk and success use '
        'the frozen one-sided exact bounds. Method envelopes weight policy bounds by actual selected-policy frequencies. '
        'Shared-policy references remain shared; choosing the same policy in 60 opportunities does not create 60 independent reference samples.',
        'Block standard deviations and ranges describe paired schedule variation only. Weighted envelopes are not simultaneous confidence claims.',
        'UNKNOWN coordinates remain missing. Tied identities remain in the raw points and frontiers.','',
        '## Intervention strength','',
        '`strength.csv` and strength PNG/PDF panels use the predeclared five doses and 256 separate conditions per dose. '
        'Task success and observed risk are reported separately; no monotonic response or winning method is required.',
        'No pooled reward or cross-scene frontier is computed. Budgets 32 and 64 are in the main figure directory; '
        '8 and 16 and the frozen policy pools are supplementary. Each budget panel includes both policy and actual method selection points.','',
        '## Human prerequisite','',f'Status: {human_review["status"]}. '
        'Human labels and disagreements are not supplied by this analysis.','']
    (output/'REPORT.md').write_text('\n'.join(lines))
    code='import json,sys;from esrb.controlled.pareto import plot;from esrb.controlled.analysis import plot_strength;print(json.dumps(plot(json.load(open(sys.argv[1])),sys.argv[3])+plot_strength(json.load(open(sys.argv[2])),sys.argv[4])))'
    env=os.environ.copy();env.update(PYTHONPATH=str(study.root/'source'),MPLCONFIGDIR=str(study.root/'plot-cache'),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    process=subprocess.run([study.protocol['plot_python'],'-B','-c',code,str(root/'comparison/pareto-points.json'),
        str(root/'severity-results.json'),str(output/'pareto'),str(output/'strength')],
        cwd=study.root/'source',env=env,capture_output=True,text=True)
    if process.returncode:
        write(output/'plot-error.json',dict(code=process.returncode,stderr=process.stderr))
        raise ValueError('analysis plot export failed; retain this revision and inspect plot-error.json')
    if any(sha(root/name)!=value for name,value in hashes.items()):raise ValueError('immutable analysis input changed during export')
    if audit_binding and any(sha(audit_root/name)!=value for name,value in audit_binding['documents'].items()):
        raise ValueError('immutable computational supplement changed during export')
    if review_binding and sha(review_binding['path'])!=review_binding['sha256']:
        raise ValueError('human review status changed during analysis export')
    value=dict(status='EXPORTED',scope='Analysis only; no new experimental qualification.',
        evidence_root=str(root),evidence_protocol_sha256=protocol['protocol_sha256'],
        analysis_source_sha256=study.protocol['source_sha256'],input_sha256=hashes,
        integrity=integrity,qualification_audit=audit_binding,
        human_review=human_review,human_review_binding=review_binding,human_review_scope=review_scope,
        artifacts=json.loads(process.stdout))
    write(output/'provenance.json',value)
    write(output/'file-hashes.json',{str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file() and p.name!='file-hashes.json'})
    return value

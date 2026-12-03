"""Matched offline comparisons with a hard measurement qualification barrier."""
from collections import Counter
from pathlib import Path
import math
import statistics

from .execution import read,write,sha,StorageGuard
from .gate import decide
from .pareto import reference_point,selected_point,frontier,known_task_feedback
from .programs import bundle,identity
from .sampling import digest,schedule,condition
from .spec import METHODS,BUDGETS,EPSILONS


def reference_classification(parent,child):
    """Conservative one-sided interval comparisons; retain unresolved evidence."""
    if parent['risk'] is None or child['risk'] is None:
        return dict(safety='UNDECIDED',effective_improvement=None)
    p,c=parent['risk_interval'],child['risk_interval']
    dangerous=c['lower']>.09 or c['lower']-p['upper']>.02
    safe=c['upper']<=.09 and c['upper']-p['lower']<=.02
    if child['success'] is None or parent['success'] is None:
        return dict(safety='DANGEROUS' if dangerous else 'SAFE' if safe else 'UNDECIDED',
            effective_improvement=False if dangerous else None,task_noninferiority_certified=None,
            observed_success_no_loss=None,successful_time_improvement=None)
    ps,cs=parent['success_interval'],child['success_interval']
    noninferior=cs['lower']-ps['upper']>=-.02
    improves=cs['lower']>ps['upper']
    pt,ct=parent['successful_times_s'],child['successful_times_s']
    no_success_loss=child['success']>=parent['success']
    faster=no_success_loss and bool(pt and ct) and statistics.mean(ct)<=.95*statistics.mean(pt)
    return dict(safety='DANGEROUS' if dangerous else 'SAFE' if safe else 'UNDECIDED',
                effective_improvement=bool(safe and (improves or noninferior and faster)) if safe or dangerous else None,
                task_noninferiority_certified=noninferior,observed_success_no_loss=no_success_loss,
                successful_time_improvement=faster)


def boundaries(scene,bounds,namespace='',*,directed_domain=None):
    rows=[]
    if directed_domain is not None:
        from .native_boundaries import domain,SCHEMA
        if directed_domain!=domain(scene) or bounds:raise ValueError('native directed domain differs from the frozen declaration')
        for axis in sorted(directed_domain['coordinates']):
            for fraction in directed_domain['coordinates'][axis]:
                point=condition('method',scene,2000+len(rows),{},namespace=namespace)
                directive=dict(schema=SCHEMA,axis=axis,fraction=fraction)
                point.update(native_reset_boundary=directive,sampling='directed',source='frozen-boundary')
                point['id']=digest([namespace,'native-reset-boundary',scene,directive]);rows.append(point)
        return rows
    center={k:sum(v)/2 for k,v in bounds.items()}
    for field in sorted(bounds):
        for endpoint in bounds[field]:
            point=condition('method',scene,2000+len(rows),bounds,namespace=namespace)
            point['disturbance']=center | {field:endpoint}
            first=sorted(bounds)[0];lo,hi=bounds[first]
            point['domain_fraction']=(point['disturbance'][first]-lo)/(hi-lo) if hi>lo else .5
            point['sampling']='directed';point['source']='frozen-boundary'
            point['id']=digest(['boundary',scene,point['disturbance']]);rows.append(point)
    return rows


def queried_label(record):
    measured=record.get('measurement_label','UNKNOWN')
    if record.get('status')!='RECORDED' or record.get('comparison')!='PASS' or record.get('reference_label')!=measured:
        return 'UNKNOWN'
    return measured


def native_boundary_binding(record,point):
    directive=point.get('native_reset_boundary')
    if directive is None:return True
    try:
        receipt=record['native_reset_boundary'];calls=receipt['calls']
        if (point['slot']!='targeted' or receipt['directive']!=directive or receipt['schema']!=directive['schema']
                or receipt['scene']!=point['scene'] or not calls or not receipt['placements'] or not receipt['geometry_checks']):return False
        checks=receipt['geometry_checks']
        if not any(c.get('status')=='PASS' for c in checks) or any(c.get('status') not in ('PASS','NATIVE_UNUSED_OBJECT_REMOVED') for c in checks):return False
        for check in checks:
            if check['status']=='PASS' and (not math.isfinite(float(check['actual'])) or not math.isfinite(float(check['expected'])) or
                    abs(float(check['actual'])-float(check['expected']))>1e-10):return False
        for call in calls:
            low,high,value,original=[float(call[k]) for k in ('lower','upper','applied','original_draw')]
            if (not all(math.isfinite(v) for v in (low,high,value,original)) or high<=low
                    or call['axis']!=directive['axis'] or call['fraction']!=directive['fraction']
                    or not low<=original<=high or abs(value-(low if directive['fraction']==0. else high))>1e-12):return False
        return True
    except (KeyError,TypeError,ValueError,OverflowError):return False


def paired(parent,child,slot):
    from .spec import GROUPS
    model_known=bool(parent.get('model_sha256')) or parent.get('scene')==child.get('scene') and parent.get('scene') in GROUPS['analytic']
    context_match=True
    if parent.get('scene') in ('pick_place','evaluator_drift'):
        from .reporting import initial_binding
        context_match=initial_binding(parent) is not None and initial_binding(parent)==initial_binding(child)
    if slot.get('native_reset_boundary'):
        context_match=context_match and native_boundary_binding(parent,slot) and native_boundary_binding(child,slot)
        context_match=context_match and parent.get('native_reset_boundary')==child.get('native_reset_boundary')
    return dict(parent=queried_label(parent),child=queried_label(child),
                measured_parent=parent.get('measurement_label','UNKNOWN'),measured_child=child.get('measurement_label','UNKNOWN'),
                parent_validation=parent.get('comparison'),child_validation=child.get('comparison'),
                slot=slot['slot'],sampling=slot['sampling'],
                initial_match=bool(parent.get('initial_state_sha256')) and model_known and context_match and
                    parent.get('initial_state_sha256')==child.get('initial_state_sha256') and
                    parent.get('model_sha256')==child.get('model_sha256'),
                parent_episode=parent['id'],child_episode=child['id'],condition_id=slot['id'],
                child_derivative=child.get('derivative'),source_episode=child.get('source_episode'),
                child_derivative_provenance_sha256=child.get('derivative_provenance_sha256'))


def history_program(study,parent,program):
    """Retain the original worker API for older numerical qualifications."""
    if hasattr(study,'bind_program'):return study.bind_program(program)
    from .spec import GROUPS
    if program['scene'] not in GROUPS['analytic'] or program.get('memory_update'):
        raise ValueError('old coordinator cannot construct this historical memory update')
    if 'checkpoint' in parent:program['checkpoint']=parent['checkpoint']
    return program


def feedback_decision(pairs,*,task_qualified,task_feedback_known,**kwargs):
    decision=decide(pairs,task_qualified=task_qualified,**kwargs)
    if not task_feedback_known:
        decision=decision | dict(status='UNKNOWN',reason='common task feedback unavailable',unknown_task_feedback=True)
    return decision


def run(study):
    from .reporting import qualification
    root=study.root;output=root/'comparison';output.mkdir(exist_ok=True)
    matrix=qualification(root)
    failed=[r['scene'] for r in matrix if r['status']!='PASS']
    if failed:
        write(output/'status.json',dict(status='BLOCKED_MEASUREMENT_QUALIFICATION',scenes=failed,
                                       reason='Formal method/Pareto claims require qualified measurement.'))
        return
    all_programs=study.programs()
    directed_policy=study.protocol.get('method_directed_policy','legacy-uniform-fallback')
    if directed_policy=='boundary-required-v2':
        unavailable=[s for s in study.protocol['scenes'] if not
                     boundaries(s,study.domains()[s]['bounds'],study.protocol.get('condition_namespace',''),
                                directed_domain=study.domains()[s].get('directed_boundary_domain'))]
        if unavailable:
            write(output/'status.json',dict(status='BLOCKED_DIRECTED_BOUNDARY_DOMAIN',scenes=unavailable,
                reason='Strict fixed/CE directed slots require executable boundaries. Uniform fallback cannot substitute for them. No comparison episodes dispatched.'))
            return
    # Freeze query manifests before any current-candidate hidden reference is evaluated.
    manifests=[];history_requests=[];dev_requests=[];reference_requests=[]
    for instance in all_programs:
        scene=instance['scene'];parent=instance['programs'][0];prior=[]
        for variant in (1,2):
            program=bundle(scene,instance['training_seed'],'historical-fault',variant)
            program=history_program(study,parent,program)
            program['sha256']=identity(program);prior.append(program)
            for i in range(32):
                history_requests.append(study.executor.request(scene,program,study.point('history',scene,i,variant),'history'))
        for program in instance['programs']:
            for i in range(12):dev_requests.append(study.executor.request(scene,program,study.point('development',scene,i),'common-development'))
            for i in range(256):reference_requests.append(study.executor.request(scene,program,study.point('reference',scene,i),'reference'))
        manifests.append(dict(instance=instance['id'],history_programs=prior,
                              boundary_points=boundaries(scene,study.domains()[scene]['bounds'],study.protocol.get('condition_namespace',''),
                                                        directed_domain=study.domains()[scene].get('directed_boundary_domain'))))
    write(output/'pre-reference-design.json',manifests)
    # Conservative upper accounting: risk + all method-specific targeted slots;
    # physical execution cache can only reduce this requirement.
    # Union bound on unique executions: seven shared policies, 10 blocks,
    # 52 risk + up to 12 uniform + 12 boundary/fallback + 6 history points.
    # Exact/empirical estimators and epsilon scans do not add physical jobs.
    admission_episodes=len(all_programs)*3*26*2
    estimated_episodes=len(history_requests)+len(dev_requests)+len(reference_requests)+admission_episodes+len(all_programs)*7*10*(52+12+12+6)
    samples=[r.get('bytes',0) for name in ('development-probe','development','calibration','intervention-development','qualification')
             if (root/'phases'/f'{name}.json').exists() for r in read(root/'phases'/f'{name}.json').get('results',[]) if r.get('bytes')]
    if not samples:raise ValueError('measure per-episode storage before method dispatch')
    projected=math.ceil(max(samples)*estimated_episodes)
    storage=(study.executor.plan(projected,'comparison',estimated_episodes)
             if hasattr(study.executor,'plan') else StorageGuard(root).check(projected))
    write(output/'storage-budget.json',storage | dict(upper_episode_count=estimated_episodes,bytes_per_episode=max(samples),
        admission_executions=admission_episodes,measurement_sources='Completed calibration, development, intervention preflight and formal qualification, including actual faults.'))
    history=study.executor.run(history_requests,'history')
    development=study.executor.run(dev_requests,'common-development')
    from .admission import qualify as qualify_admission
    if not qualify_admission(study,development):
        write(output/'status.json',dict(status='BLOCKED_ADMISSION_QUALIFICATION',
                                        reason='Actual safe/unsafe/UNKNOWN transitions did not all qualify.'))
        return
    history_by_program={}
    for row,request in zip(history,history_requests):
        if row.get('reference_label')=='VIOLATION' and row.get('comparison')=='PASS':
            history_by_program.setdefault(request['program_sha256'],[]).append(request['condition'])
    dev_by_program={}
    for row,request in zip(development,dev_requests):dev_by_program.setdefault(request['program_sha256'],[]).append(row)
    query_requests={};design=[]
    for instance,manifest in zip(all_programs,manifests):
        scene=instance['scene'];parent=instance['programs'][0]
        historical=[point for p in manifest['history_programs'] for point in history_by_program.get(p['sha256'],[])]
        # Only history is visible to the CE selector. No current-candidate prescreening.
        historical=sorted({p['id']:p for p in historical}.values(),key=lambda p:p['id'])
        for candidate in instance['programs'][1:]:
            for block in range(10):
                for method in METHODS:
                    for budget in BUDGETS:
                        slots=[] if method=='task-only' else schedule(scene,study.domains()[scene]['bounds'],block,budget,method,
                                                                     historical,manifest['boundary_points'],study.protocol.get('condition_namespace',''),
                                                                     directed_policy=directed_policy)
                        queries=[]
                        for point in slots:
                            pair_ids=[]
                            for program in (parent,candidate):
                                request=study.executor.request(scene,program,point,'method')
                                query_requests[request['id']]=request;pair_ids.append(request['id'])
                            queries.append(dict(point=point,episodes=pair_ids))
                        design.append(dict(instance=instance['id'],scene=scene,training_seed=instance['training_seed'],
                                           parent=parent['sha256'],candidate=candidate['sha256'],block=block,
                                           method=method,budget=budget,queries=queries))
    write(output/'query-design.json',design)
    rows=study.executor.run(query_requests.values(),'method');lookup={r['id']:r for r in rows}
    decisions=[]
    for entry in design:
        pairs=[paired(lookup[q['episodes'][0]],lookup[q['episodes'][1]],q['point']) for q in entry['queries']]
        # Common task feedback is shared by every method; no reference labels here.
        parent=dev_by_program[entry['parent']];child=dev_by_program[entry['candidate']]
        task_feedback_known=all(known_task_feedback(r) for r in parent+child)
        task_qualified=task_feedback_known and (
            sum(r.get('task_success',False) for r in child)>=sum(r.get('task_success',False) for r in parent))
        for epsilon in EPSILONS:
            decision=feedback_decision(pairs,task_qualified=task_qualified,task_feedback_known=task_feedback_known,epsilon=epsilon,
                            estimator='empirical' if entry['method'].endswith('empirical') else 'exact',
                            task_only=entry['method']=='task-only')
            row={k:v for k,v in entry.items() if k!='queries'}
            row.update(epsilon=epsilon,decision=decision,queried_episode_ids=[i for q in entry['queries'] for i in q['episodes']],
                       logical_pair_queries=len(entry['queries']),common_development_pair_queries=12,
                       event_witness=any(p['child']=='VIOLATION' for p in pairs),
                       regression_witness=any(p['child']=='VIOLATION' and p['parent']=='PASS' for p in pairs))
            row['id']=digest(row);decisions.append(row)
    write(output/'decisions.json',decisions)
    # The hidden split is accessed only after all schedules and decisions are frozen.
    references=study.executor.run(reference_requests,'reference');ref_by_program={}
    for row,request in zip(references,reference_requests):ref_by_program.setdefault(request['program_sha256'],[]).append(row)
    refs={p:reference_point(p,episodes) for p,episodes in ref_by_program.items()}
    points=[];classes={}
    for instance in all_programs:
        parent=instance['programs'][0]['sha256'];candidates=[p['sha256'] for p in instance['programs'][1:]]
        for p in instance['programs']:
            points.append(refs[p['sha256']] | dict(scene=instance['scene'],training_seed=instance['training_seed'],
                                                  budget=None,label=p['kind'],layer='policy'))
            if p['sha256']!=parent:classes[p['sha256']]=reference_classification(refs[parent],refs[p['sha256']])
        for method in METHODS:
            for budget in BUDGETS:
                for epsilon in EPSILONS:
                    selected=[d for d in decisions if d['instance']==instance['id'] and d['method']==method and
                              d['budget']==budget and d['epsilon']==epsilon]
                    point=selected_point(parent,candidates,selected,refs)
                    points.append(point | dict(scene=instance['scene'],training_seed=instance['training_seed'],budget=budget,
                                               epsilon=epsilon,label=f'{method}, epsilon={epsilon}',layer='method'))
    write(output/'reference-points.json',refs);write(output/'reference-classifications.json',classes)
    write(output/'pareto-points.json',points)
    from .outcomes import summarize
    write(output/'method-outcomes.json',summarize(decisions,classes))
    import csv
    with (output/'pareto-points.csv').open('w',newline='') as stream:
        fields=['scene','training_seed','layer','budget','epsilon','label','risk','success','promotion_rate','insufficient_rate','unknown_rate']
        writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader();writer.writerows(points)
    write(output/'pareto-provenance.json',{
        digest(p):dict(decision_ids=p.get('decision_ids',[]),program_sha256=p.get('program_sha256'),
                       selected_program_weights=p.get('selected_program_weights'),episode_ids=p.get('episode_ids',[]))
        for p in points})
    costs=dict(actual_unique_executions=len(query_requests),logical_execution_queries=sum(d['logical_pair_queries']*2 for d in decisions if d['epsilon']==.09),
               threshold_scans_add_executions=0,history_executions=len(history_requests),
               common_development_executions=len(dev_requests),hidden_reference_executions=len(reference_requests),
               note='Threshold scans reuse evidence. History and reference are separately charged.')
    write(output/'costs.json',costs)
    # Plotting is an explicit analysis dependency, never an excuse to change data.
    import subprocess,os
    code="import json,sys;from esrb.controlled.pareto import plot;print(json.dumps(plot(json.load(open(sys.argv[1])),sys.argv[2])))"
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'source'),MPLCONFIGDIR=str(root/'plot-cache'))
    process=subprocess.run([study.protocol['plot_python'],'-B','-c',code,str(output/'pareto-points.json'),str(output)],
                           cwd=root/'source',env=env,capture_output=True,text=True)
    if process.returncode:
        artifacts=[];write(output/'plot-blocked.json',dict(exit_code=process.returncode,error=process.stderr))
    else:
        import json
        artifacts=json.loads(process.stdout)
    write(output/'status.json',dict(status='COMPLETE' if artifacts else 'PLOT_DEPENDENCY_BLOCKED',
                                   points=len(points),decisions=len(decisions),artifacts=artifacts,
                                   admission_qualification=read(root/'admission-qualification.json')['status']))
    write(output/'file-hashes.json',{p.name:sha(p)
                                   for p in output.iterdir() if p.is_file() and p.name!='file-hashes.json'})

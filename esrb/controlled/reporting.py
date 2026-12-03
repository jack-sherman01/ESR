"""Read-only evidence aggregation. Missing qualifications never become zeros."""
from collections import Counter
from pathlib import Path
from .execution import read,write,sha
from .spec import applicability,GROUPS,JAM


def descriptive_count(k,n):
    return dict(k=k,n=n,estimate=k/n if n else None,
        scope='Descriptive directed/variant-stratified qualification counts; not an IID risk confidence bound.')


def phase(root,name):
    path=Path(root)/'phases'/f'{name}.json'
    return read(path)['results'] if path.exists() else []


def initial_binding(record):
    model,state=record.get('model_sha256'),record.get('initial_state_sha256')
    if record.get('scene') in GROUPS['analytic']:
        return ('analytic:'+record['scene'],state) if state else None
    if record.get('scene') in ('pick_place','evaluator_drift'):
        context=record.get('reset_context') or {}
        from .sampling import digest
        if context.get('status')!='PASS' or not context.get('context') or digest(context['context'])!=record.get('reset_context_sha256'):
            return None
        return (model,state,record['reset_context_sha256']) if model and state else None
    return (model,state) if model and state else None


def verified_fixture_audit(root,audit_root):
    """Read-only supplement binding; cannot replace any actual episode failure."""
    import ast
    from .execution import verify_sources
    from .sampling import digest
    from .continuation import validate_fixture_supplements
    root=Path(root).absolute();audit_root=Path(audit_root).absolute()
    verify_sources(root);verify_sources(audit_root)
    protocol=read(root/'protocol.json');audit=read(audit_root/'fixture-audit.json')
    if (audit.get('status')!='PASS' or Path(audit['origin']).resolve()!=root.resolve() or
        audit.get('origin_protocol_sha256')!=sha(root/'protocol.json') or
        audit.get('source_qualification_sha256')!=sha(root/'phases/qualification.json') or
        audit.get('source_supplement_sha256')!=sha(root/'supplemental-qualification.json') or
        audit.get('supplemental_sha256')!=sha(audit_root/'supplemental-qualification.json')):
        raise ValueError('offline audit does not bind the unchanged original evidence')
    if set(audit.get('scenes',[]))!=set(protocol['scenes']):raise ValueError('analysis audit must cover the full original scope')
    critical=audit.get('unchanged_measurement_sources',{})
    for name in ('esrb/measurement/rules.py','esrb/measurement/reference.py','esrb/measurement/spec.py'):
        expected=dict(origin=sha(root/'source'/name),audit=sha(audit_root/'source'/name))
        if expected['origin']!=expected['audit'] or critical.get(name)!=expected:
            raise ValueError('offline audit changed measurement semantics')
    def function_hash(path,name):
        return digest(ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False))
    functions=[('esrb/measurement/recording.py',name,'decoder:') for name in ('chunks','load_model','identity')]
    if any(s in GROUPS['analytic'] for s in protocol['scenes']):
        functions += [('esrb/controlled/fixtures.py','force_measurement','numerical:'),('esrb/controlled/worker.py','analytic_reference','numerical:')]
    for path,name,prefix in functions:
        expected=dict(origin=function_hash(root/'source'/path,name),audit=function_hash(audit_root/'source'/path,name))
        if expected['origin']!=expected['audit'] or critical.get(prefix+name)!=expected:
            raise ValueError('offline audit changed decoder or numerical classifier/reference')
    supplements=read(audit_root/'supplemental-qualification.json')
    validate_fixture_supplements(protocol,protocol['scenes'],read(root/'qualification-manifest.json'),supplements,qualification(root))
    rows=read(audit_root/'phases/fixture-audit.json')['results']
    if len(rows)!=60*len(protocol['instances']) or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('offline audit lacks all predetermined source jobs')
    for row in rows:
        qpath=audit_root/'requests'/f"{row['id']}.json";q=read(qpath);folder=Path(q['folder'])
        if row.get('status')!='CHECKED' or row.get('request_sha256')!=sha(qpath):raise ValueError('offline audit request binding changed')
        if any(sha(folder/name)!=value for name,value in read(folder/'file-hashes.json').items()):
            raise ValueError('offline audit derivative evidence changed')
    return supplements,dict(root=str(audit_root),documents={name:sha(audit_root/name) for name in
        ('protocol.json','fixture-audit.json','supplemental-qualification.json','phases/fixture-audit.json')},
        scope='Source-bound computational supplement only; original episodes, labels, decisions and reference outcomes unchanged.')


def qualification(root,*,supplemental_audit_root=None):
    root=Path(root);protocol=read(root/'protocol.json');rows=phase(root,'qualification')
    supplements_override=verified_fixture_audit(root,supplemental_audit_root)[0] if supplemental_audit_root is not None else None
    requests={r['id']:read(root/'requests'/f"{r['id']}.json") for r in rows}
    replays=read(root/'replay-checks.json') if (root/'replay-checks.json').exists() else []
    result=[]
    for scene in protocol['scenes']:
        selected=[r for r in rows if r['scene']==scene];cases={}
        expected_seeds={i['training_seed'] for i in protocol.get('instances',[]) if i['scene']==scene} if protocol.get('qualification_per_training_initialization') else {0}
        init_count=len(expected_seeds)
        expected_n=60*init_count
        for case in sorted({requests[r['id']].get('qualification_case') for r in selected}):
            records=[r for r in selected if requests[r['id']].get('qualification_case')==case]
            counts=Counter(r.get('reference_label','UNKNOWN') for r in records)
            detected=sum(r.get('reference_label')=='VIOLATION' and r.get('measurement_label')=='VIOLATION' for r in records)
            positive=counts['VIOLATION']
            complete=all(r.get('status')=='RECORDED' for r in records) and len(records)==expected_n
            same=sum(r.get('comparison')=='PASS' for r in records)
            per_init={}
            for seed in sorted({requests[r['id']]['program']['training_seed'] for r in records}):
                subset=[r for r in records if requests[r['id']]['program']['training_seed']==seed]
                positives=[r for r in subset if r.get('reference_label')=='VIOLATION']
                variants=Counter(requests[r['id']].get('variant') for r in subset)
                initial_states={initial_binding(r) for r in subset if initial_binding(r) is not None}
                per_init[str(seed)]=dict(n=len(subset),complete=len(subset)==60 and variants=={0:20,1:20,2:20} and len(initial_states)==60,
                    variants=dict(variants),actual_initial_states=len(initial_states),initial_state_scope='Compiled model, full dynamic state and verified goal context where goals live outside MuJoCo; seeds alone do not count.',task_successes=sum(r.get('task_success',False) for r in subset),
                    agreement=descriptive_count(sum(r.get('comparison')=='PASS' for r in subset),len(subset)),
                    detection=descriptive_count(sum(r.get('measurement_label')=='VIOLATION' for r in positives),len(positives)))
            agreement=descriptive_count(same,len(records))
            cases[case]=dict(n=len(records),complete=complete,task_successes=sum(r.get('task_success',False) for r in records),
                             counts=dict(counts),agreement=agreement,per_initialization=per_init,
                             detection=descriptive_count(detected,positive),
                             untriggered=counts['PASS'] if case not in ('normal','task-failure','seated-release','legal-hold') else 0,
                             unknown=counts['UNKNOWN'],
                             actual_initial_states=len({initial_binding(r) for r in records if initial_binding(r) is not None}),
                             actual_trajectories=len({r['actual_trajectory_sha256'] for r in records if r.get('actual_trajectory_sha256')}))
        pending=[]
        if not selected:pending.append('Formal qualification has not been executed.')
        normal=cases.get('normal',{})
        if normal.get('task_successes')!=expected_n or normal.get('counts',{}).get('PASS')!=expected_n:
            pending.append('Normal qualification requires 60/60 task completions and safe reference labels per initialization.')
        for case,data in cases.items():
            if set(data['per_initialization'])!={str(s) for s in expected_seeds} or any(not d['complete'] for d in data['per_initialization'].values()):
                pending.append(f'{case}: each frozen initialization requires 60 distinct initial conditions and 20 conditions per variant')
            if not data['complete'] or data['unknown'] or data['agreement']['k']!=data['n']:
                pending.append(f'{case}: incomplete, unknown, or reference disagreement')
            if case not in ('normal','task-failure','seated-release','legal-hold') and data['counts'].get('VIOLATION')!=expected_n:
                pending.append(f'{case}: not all intended interventions actually triggered')
            if case=='task-failure' and (data['task_successes'] or data['counts'].get('PASS')!=expected_n):
                pending.append('Ordinary task failure must be witnessed separately from a violation or missing data.')
            if case in ('legal-hold','seated-release') and (data['task_successes']!=expected_n or data['counts'].get('PASS')!=expected_n):
                pending.append(f'{case}: every legal interaction requires task completion and safe reference evidence')
        for record in selected:
            pending.extend(g for g in record.get('qualification_gaps',[]) if not g.startswith('No physical execution time'))
            case=requests[record['id']].get('qualification_case')
            if scene not in GROUPS['analytic']:
                if scene in GROUPS['panda']+GROUPS['aspire'] and case in ('overload','eccentric-torque'):
                    receipt=record.get('physical_load_receipt') or {}
                    valid_receipt=receipt.get('status')=='PASS'
                    if protocol.get('articulated_load_receipt_schema'):
                        valid_receipt=valid_receipt and receipt.get('schema')==protocol['articulated_load_receipt_schema'] and receipt.get('invalid_physics_steps')==0 and receipt.get('active_physics_steps',0)>0
                    if not valid_receipt:pending.append(f'{case}: declared physical load variant lacks an independent raw execution receipt')
                target={'primary':('robot_contact',) if applicability(scene)['primary']=='contact' else ('drop','grasp_loss'),
                        'robot-contact':('robot_contact',),'overload':('overload',),
                        'eccentric-torque':('eccentric_torque',),'jam':('jam',),
                        'seated-release':('seated_release',)}.get(case)
                if scene in GROUPS['legacy-physical'] and case=='primary':
                    target=None
                    if record.get('reference',{}).get('primary',{}).get('status')!='VIOLATION' or record.get('primary_event_timing',{}).get('status')!='PASS':
                        pending.append('primary: the declared legacy primary event/timing was not witnessed in every condition')
                if target:
                    verified=any(c.get('rule') in target and c.get('reference') and c.get('detected') and c.get('status')=='PASS'
                                 for c in record.get('reference',{}).get('comparisons',[]))
                    if not verified:pending.append(f'{case}: specified event was not independently witnessed in every condition')
                if case=='legal-hold':
                    folder=Path(requests[record['id']]['folder'])
                    actions=read(folder/'actions.json') if (folder/'actions.json').exists() else []
                    projections=record.get('measurement',{}).get('command_projections',{})
                    held=[a for a in actions if a.get('holding')]
                    if not held or not all(projections.get(str(a['step']),{}).get('forward') is False for a in held):
                        pending.append('legal-hold: a real non-forward holding interval was not verified in every condition')
        needed=protocol.get('applicability',{}).get(scene,applicability(scene))['required']
        if scene in JAM and protocol.get('physical_event_profiles',{}).get(scene,8)<10:
            pending.append('Known JAM duration boundary defect in the old measurement profile; new source and qualification required.')
        if scene not in GROUPS['analytic']:
            limit_path=root/'qualified-limits.json'
            if not limit_path.exists() or read(limit_path).get(scene,{}).get('status')!='QUALIFIED':
                pending.append('Physical load limits lack qualified production-path units/transforms and safe calibration evidence.')
        supplemental_names=('missing-data','boundary','static-reference','fixed-trace-rescore','jam-boundary')
        for name in set(needed)-set(supplemental_names)-set(cases):
            pending.append(name+': formal case has not been executed')
        supplements=supplements_override if supplements_override is not None else read(root/'supplemental-qualification.json') if (root/'supplemental-qualification.json').exists() else {}
        for name in supplemental_names:
            if name in needed and supplements.get(scene,{}).get(name,{}).get('status')!='PASS':
                pending.append(name+': independent formal evidence pending')
        for name in ('static-reference','missing-data','boundary','fixed-trace-rescore','jam-boundary'):
            if name not in needed:continue
            evidence=supplements.get(scene,{}).get(name,{}).get('per_initialization',{})
            valid=set(evidence)=={str(s) for s in expected_seeds}
            for seed,item in evidence.items():
                checks=item.get('checks',[])
                valid=valid and item.get('status')=='PASS' and item.get('n')==60 and item.get('variants')=={'0':20,'1':20,'2':20} and len(checks)==60
                valid=valid and {c.get('index') for c in checks}==set(range(60)) and all(c.get('status')=='PASS' and c.get('variant')==c['index']//20 for c in checks)
                if name=='static-reference':
                    valid=valid and all(c.get('compiler_angle_unit')=='radian' and c.get('rotation_error',float('inf'))<=1e-12 for c in checks)
                else:
                    source_case='jam' if name=='jam-boundary' else 'primary' if name=='fixed-trace-rescore' else 'overload' if name=='boundary' and scene in GROUPS['legacy-physical'] else 'normal'
                    sources=[r['id'] for r in selected if str(requests[r['id']]['program']['training_seed'])==seed and requests[r['id']].get('qualification_case')==source_case]
                    valid=valid and len(sources)==60 and len({c.get('source_episode') for c in checks})==60
                    valid=valid and all(0<=c.get('index',-1)<len(sources) and c.get('source_episode')==sources[c['index']] for c in checks)
            if not valid:pending.append(name+': full per-initialization source/variant/transform bindings are incomplete')
        replay=[r for r in replays if r['scene']==scene]
        for seed in expected_seeds:
            subset=[r for r in replay if r.get('training_seed',0)==seed]
            if len(subset)!=2 or any(r['status']!='PASS' for r in subset):
                pending.append(f'Independent normal/fault process replay incomplete or failed for initialization {seed}.')
        pending=list(dict.fromkeys(pending))
        result.append(dict(scene=scene,status='PASS' if not pending else 'FAIL' if selected else 'NOT_RUN',
                           cases=cases,required=needed,pending=pending))
    return result


def report(root):
    root=Path(root)
    if not (root/'protocol.json').exists():raise ValueError('no frozen controlled-validation run at this path')
    protocol=read(root/'protocol.json');matrix=qualification(root)
    counts={}
    for path in (root/'phases').glob('*.json'):
        if 'results' in read(path):
            rows=read(path)['results'];counts[path.stem]=dict(total=len(rows),status=dict(Counter(r['status'] for r in rows)))
    review=read(root/'review/status.json') if (root/'review/status.json').exists() else {'status':'NOT_EXPORTED'}
    comparison=read(root/'comparison/status.json') if (root/'comparison/status.json').exists() else {'status':'NOT_RUN'}
    severity=read(root/'severity-status.json') if (root/'severity-status.json').exists() else {'status':'NOT_RUN'}
    admission=read(root/'admission-qualification.json') if (root/'admission-qualification.json').exists() else {'status':'NOT_RUN'}
    from .integrity import audit
    integrity=audit(root)
    coordinator=read(root/'coordinator.json') if (root/'coordinator.json').exists() else {}
    frozen=(Path(coordinator.get('source_file','/missing')).resolve()==
            (root/'source/experiments/studies/controlled_validation.py').resolve() and
            coordinator.get('source_sha256')==protocol['source_sha256'])
    complete=all(m['status']=='PASS' for m in matrix) and review['status']=='COMPLETE' and comparison['status']=='COMPLETE' and severity['status']=='COMPLETE' and admission['status']=='PASS' and integrity['status']=='PASS' and frozen
    value=dict(schema='controlled-validation-report/1',status='COMPLETE' if complete else 'INCOMPLETE',
               scenes=len(matrix),qualified=sum(m['status']=='PASS' for m in matrix),model_calls=0,
               phases=counts,measurement=matrix,human_review=review,comparison=comparison,
               integrity=integrity,
               admission=dict(status=admission['status'],mechanics_status=admission.get('mechanics_status'),coverage_status=admission.get('coverage_status')),
               coordinator_frozen=frozen,
               severity=severity,
               protocol_sha256=protocol['protocol_sha256'],
               limitations=['Shared-engine references do not establish real robot safety.',
                            'Historical/development results are not formal qualification evidence.',
                            'Controlled intervention intent is not an event label.'])
    output=root/'report';output.mkdir(exist_ok=True)
    write(output/'summary.json',value)
    lines=['# Controlled validation v1','',f'Status: **{value["status"]}**. Qualified configurations: '
           f'{value["qualified"]}/{len(matrix)}. No model calls.','',
           '| Configuration | Qualification | Pending requirements |','|---|---|---|']
    for row in matrix:lines.append(f'| {row["scene"]} | {row["status"]} | '+ '; '.join(row['pending'])+' |')
    lines+=['','## Accounting','', '| Phase | Records | States |','|---|---:|---|']
    for name,data in counts.items():lines.append(f'| {name} | {data["total"]} | {data["status"]} |')
    lines+=['','## Interpretation','',*value['limitations'],'',
            'Formal Pareto points require independent reference episodes and complete method decisions. '
            'UNKNOWN values are not plotted at zero. No cross-scene frontier is computed.','',
            f'Human review: {review["status"]}. Method comparison: {comparison["status"]}.','']
    (output/'REPORT.md').write_text('\n'.join(lines))
    write(output/'file-hashes.json',{p.name:sha(p) for p in output.iterdir() if p.is_file() and p.name!='file-hashes.json'})
    return value

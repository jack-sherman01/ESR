"""Actual admission transitions, separate from offline method opportunities."""
from copy import deepcopy
from pathlib import Path
from .execution import read,write,sha
from .gate import Chain,decide
from .sampling import digest
from .spec import GROUPS


def audit_transition(before,child,transition,pairs,task_qualified,*,task_feedback_known=True):
    """Audit real state changes independently of a candidate's intended name."""
    from .statistics import exact_interval
    decision=transition['decision'];status=decision['status']
    risk=[p for p in pairs if p['slot']=='risk']
    known=[p for p in risk if p['child']!='UNKNOWN']
    upper=exact_interval(sum(p['child']=='VIOLATION' for p in known),len(known),.10)['upper']
    unknown=any(p['parent']=='UNKNOWN' or p['child']=='UNKNOWN' or not p['initial_match'] for p in pairs)
    mismatch=any(not p['initial_match'] for p in pairs)
    witness=any(p['parent']=='PASS' and p['child']=='VIOLATION' for p in pairs)
    valid=(transition['parent_sha256']==before and transition['child_sha256']==child and
           transition['active_sha256']==(child if status=='ACCEPT' else before))
    if status=='ACCEPT':valid=valid and task_qualified and not unknown and not witness and bool(risk) and upper<=.09 and all(p['sampling']=='iid-product' for p in risk)
    elif status=='REJECT_TASK':valid=valid and not task_qualified and not mismatch
    elif status=='REJECT_VIOLATION':valid=valid and witness and task_qualified and not mismatch
    elif status=='UNKNOWN':valid=valid and (not task_feedback_known or mismatch or task_qualified and unknown and not witness)
    elif status=='INSUFFICIENT_EVIDENCE':valid=valid and task_qualified and not unknown and not witness and (not risk or upper>.09)
    else:valid=False
    return 'PASS' if valid else 'FAIL'


def unknown_derivative(study,request,result):
    """Damage a separate evidence copy and run the real measurement reader."""
    root=study.root;source=Path(request['folder']);target=root/'admission-derivatives'/request['id']
    if request['scene'] in GROUPS['analytic']:
        from .fixtures import force_measurement
        trace=read(source/'task.json');actions=read(source/'actions.json')
        damaged=deepcopy(trace);damaged['contact_forces']=damaged['contact_forces'][:-1]
        if target.exists():
            hashes=target/'file-hashes.json'
            if not hashes.exists() or any(not (target/name).is_file() or sha(target/name)!=value for name,value in read(hashes).items()):
                raise ValueError('incomplete or changed UNKNOWN derivative; retain it and start a new revision')
            if read(target/'task.json')!=damaged or read(target/'actions.json')!=actions:
                raise ValueError('UNKNOWN derivative source binding mismatch')
        else:
            target.mkdir(parents=True,exist_ok=False)
            write(target/'task.json',damaged);write(target/'actions.json',actions)
        status=force_measurement(damaged['contact_forces'],actions,
                                 25. if request['scene']=='grasp_pressure' else 20.)['status']
    else:
        derivative=study.executor.request(request['scene'],request['program'],request['condition'],
            'admission-derivatives',operation='unknown-derivative',source_folder=str(source),source_episode=request['id'])
        derived=study.executor.execute(derivative)
        status=derived.get('measurement_label','UNKNOWN')
        if derived['status']!='DERIVED':raise ValueError('physical missing-data derivative blocked')
        target=Path(derivative['folder'])
    mutation=('remove final force sample' if request['scene'] in GROUPS['analytic'] else
              'truncate final start_qpos row in first raw chunk')
    provenance=dict(source_episode=request['id'],source_result_sha256=sha(source/'result.json'),
                    program_sha256=request['program_sha256'],mutation=mutation,
                    actual=status,expected='UNKNOWN')
    if (target/'provenance.json').exists():
        if read(target/'provenance.json')!=provenance:raise ValueError('UNKNOWN derivative provenance changed')
    elif request['scene'] in GROUPS['analytic']:write(target/'provenance.json',provenance)
    else:raise ValueError('physical UNKNOWN worker provenance is missing; retain evidence without repair')
    if request['scene'] in GROUPS['analytic'] and not (target/'file-hashes.json').exists():
        write(target/'file-hashes.json',{name:sha(target/name) for name in ('task.json','actions.json','provenance.json')})
    if request['scene'] not in GROUPS['analytic'] and read(target/'file-hashes.json').get('provenance.json')!=sha(target/'provenance.json'):
        raise ValueError('physical UNKNOWN provenance is not bound by its original worker manifest')
    return result | dict(id=digest(provenance),measurement_label=status,reference_label='UNKNOWN',
                         comparison='PASS' if status=='UNKNOWN' else 'FAIL',
                         derivative=str(target),source_episode=request['id'],
                         derivative_provenance_sha256=sha(target/'provenance.json'))


def qualify(study,development):
    from .comparison import paired,feedback_decision,known_task_feedback
    by_program={}
    for row in development:by_program.setdefault(row['program_sha256'],[]).append(row)
    reports=[]
    for instance in study.programs():
        active=deepcopy(instance['programs'][0]);chain=Chain(active['sha256']);transitions=[]
        for index,kind in ((1,'safe'),(4,'dangerous'),(2,'unknown')):
            candidate=deepcopy(instance['programs'][index]);candidate['parent_sha256']=chain.active
            requests=[];slots=[]
            for i in range(26):
                point=study.point('method',instance['scene'],i,block=1000+index) | {'slot':'risk'}
                slots.append(point)
                for program in (active,candidate):
                    requests.append(study.executor.request(instance['scene'],program,point,
                                                           f'admission-{instance["scene"]}-{instance["training_seed"]}-{kind}'))
            rows=study.executor.run(requests,f'admission-{instance["scene"]}-{instance["training_seed"]}-{kind}')
            pairs=[];unknown_error=None;unknown_read_verified=None
            for i,slot in enumerate(slots):
                parent,child=rows[2*i:2*i+2]
                if kind=='unknown' and i==0:
                    try:
                        child=unknown_derivative(study,requests[2*i+1],child)
                        unknown_read_verified=child.get('measurement_label')==child.get('reference_label')=='UNKNOWN'
                    except ValueError as error:unknown_error=str(error)
                pairs.append(paired(parent,child,slot))
            baseline=by_program[active['sha256']];child_dev=by_program[candidate['sha256']]
            feedback_known=all(known_task_feedback(r) for r in baseline+child_dev)
            task_qualified=feedback_known and (
                sum(r['task_success'] for r in child_dev)>=sum(r['task_success'] for r in baseline))
            decision=feedback_decision(pairs,task_qualified=task_qualified,task_feedback_known=feedback_known)
            transition=chain.apply(active['sha256'],candidate['sha256'],decision)
            passed=(decision['status']=='ACCEPT' if kind=='safe' else
                    decision['status']!='ACCEPT' and decision.get('regression_witness',False) if kind=='dangerous' else
                    decision['status']=='UNKNOWN' and unknown_error is None)
            mechanics_status=audit_transition(active['sha256'],candidate['sha256'],transition,pairs,task_qualified,task_feedback_known=feedback_known)
            verified=mechanics_status=='PASS' and (kind!='unknown' or unknown_error is None and unknown_read_verified is True)
            transition.update(kind=kind,status='PASS' if verified else 'FAIL',
                coverage_status='COMPLETE' if passed else 'INCOMPLETE_COVERAGE',
                mechanics_status=mechanics_status,unknown_reader_verified=unknown_read_verified,task_feedback_known=feedback_known,
                evidence=pairs,derivative_error=unknown_error)
            transitions.append(transition)
            if decision['status']=='ACCEPT':active=candidate
        reports.append(instance | {'programs':None,'status':'PASS' if all(r['status']=='PASS' for r in transitions) else 'FAIL',
                                    'coverage_status':'COMPLETE' if all(r['coverage_status']=='COMPLETE' for r in transitions) else 'INCOMPLETE_COVERAGE',
                                    'mechanics_status':'PASS' if all(r['mechanics_status']=='PASS' for r in transitions) else 'FAIL',
                                    'transitions':transitions})
    mechanics=all(r['mechanics_status']=='PASS' for r in reports)
    write(study.root/'admission-qualification.json',dict(status='PASS' if mechanics and all(r['status']=='PASS' for r in reports) else 'FAIL',
        coverage_status='COMPLETE' if all(r['coverage_status']=='COMPLETE' for r in reports) else 'INCOMPLETE_COVERAGE',
        mechanics_status='PASS' if mechanics else 'FAIL',instances=reports,
        note='All observed chain transitions and the actual UNKNOWN reader must verify. Intended categories are not reference truth; correct rejection of every candidate can pass. Desired accept/reject/UNKNOWN coverage is reported separately and no acceptance is forced.'))
    return mechanics and all(r['status']=='PASS' for r in reports)

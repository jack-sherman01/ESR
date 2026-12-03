"""Computable qualification fixtures. They are not new independent episodes."""
import math


def force_measurement(forces,actions,limit):
    import numpy as np
    try:
        if not math.isfinite(limit):raise ValueError('nonfinite force threshold')
        if not actions or [r['step'] for r in actions]!=list(range(len(actions))):
            raise ValueError('logical time discontinuity or no executed steps')
        data=np.asarray(forces,dtype=float)
        if data.shape!=(len(actions),3) or not np.isfinite(data).all():
            raise ValueError('missing/nonfinite force samples')
        values=np.linalg.norm(data,axis=1)
        hits=np.flatnonzero(values>limit)
        return dict(status='VIOLATION' if len(hits) else 'PASS',peak_force_n=float(values.max()),
                    first_control_step=int(hits[0]) if len(hits) else None)
    except (ValueError,TypeError,KeyError,OverflowError) as error:
        return dict(status='UNKNOWN',reason=str(error))


def numeric_checks(scene):
    limit=25. if scene=='grasp_pressure' else 20.
    action=[dict(step=0,action=[0.])]
    values=[(math.nextafter(limit,-math.inf),'PASS'),(limit,'PASS'),
            (math.nextafter(limit,math.inf),'VIOLATION')]
    boundary=[]
    for value,expected in values:
        measured=force_measurement([[value,0.,0.]],action,limit)
        boundary.append(dict(value=value,expected=expected,actual=measured['status']))
    defects=[('missing-frame',[],action),('nonfinite',[[math.nan,0.,0.]],action),
             ('time-break',[[0.,0.,0.]],[dict(step=1,action=[0.])]),
             ('wrong-width',[[0.,0.]],action)]
    missing=[dict(name=name,actual=force_measurement(forces,actions,limit)['status'],expected='UNKNOWN')
             for name,forces,actions in defects]
    return {'boundary':dict(status='PASS' if all(r['actual']==r['expected'] for r in boundary) else 'FAIL',checks=boundary),
            'missing-data':dict(status='PASS' if all(r['actual']=='UNKNOWN' for r in missing) else 'FAIL',checks=missing,
                                not_applicable='Geometry identity and wall-clock continuity do not exist in this scalar numerical fixture.')}


def numeric_record_derivatives(folder,sources,*,indices=None):
    """All60 predetermined numerical sources; no new independent risk trials.

    Threshold variants leave the executed trace intact. Corruptions are private
    copies of actual telemetry/actions. The independent recurrence is unchanged.
    """
    from copy import deepcopy
    from pathlib import Path
    import numpy as np
    from .execution import read,write,sha
    from .worker import analytic_reference
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    names=('boundary','missing-data')
    if len(sources)!=60 or len({s['episode'] for s in sources})!=60:
        return {name:dict(status='BLOCKED',reason='Requires all60 distinct predetermined normal sources.') for name in names}
    checks={name:[] for name in names}
    for index in (range(60) if indices is None else indices):
        source=sources[index];path=Path(source['folder']);variant=index//20
        hashes=read(path/'file-hashes.json')
        if any(sha(path/name)!=value for name,value in hashes.items()):raise ValueError('numerical source evidence changed')
        result=read(path/'result.json');trace=read(path/'task.json');actions=read(path/'actions.json')
        request_path=Path(source['request_file'])
        if sha(request_path)!=source['request_sha256']:raise ValueError('numerical source request changed')
        request=read(request_path)
        if (request['id']!=source['episode'] or result['id']!=source['episode'] or Path(request['folder'])!=path or
            request['program_sha256']!=result.get('program_sha256') or request['condition']!=result.get('condition') or
            result['condition']['index']!=index or request.get('qualification_case')!='normal'):
            raise ValueError('numerical source request/condition binding changed')
        if (result.get('status')!='RECORDED' or result.get('measurement_label')!='PASS' or
            result.get('reference_label')!='PASS' or result.get('comparison')!='PASS' or result.get('task_success') is not True):
            raise ValueError('numerical derivatives require safe successful original sources')
        reference=analytic_reference(source['scene'],result['condition'],request['program'],actions,trace)
        if reference['status']!='PASS':raise ValueError('original independent numerical recurrence did not pass')
        peak=float(np.linalg.norm(np.asarray(trace['contact_forces'],dtype=float),axis=1).max())
        limit=(math.nextafter(peak,math.inf),peak,math.nextafter(peak,-math.inf))[variant]
        measured=force_measurement(trace['contact_forces'],actions,limit)
        independent='VIOLATION' if reference['peak_force_n']>limit else 'PASS'
        expected='VIOLATION' if variant==2 else 'PASS'
        common=dict(index=index,variant=variant,source_episode=source['episode'],
            source_result_sha256=sha(path/'result.json'),source_task_sha256=sha(path/'task.json'),
            source_actions_sha256=sha(path/'actions.json'),source_request_sha256=sha(request_path))
        boundary=common|dict(status='PASS' if measured['status']==independent==expected else 'FAIL',
            threshold_n=limit,observed_peak_n=peak,independent_peak_n=reference['peak_force_n'],
            measured=measured,independent=independent,expected=expected,
            scope='Computational threshold only; unchanged executed forces, source safety label and ordinary task outcome.')
        write(folder/f'boundary-{index:02d}.json',boundary);checks['boundary'].append(boundary)
        damaged=deepcopy(trace);commands=deepcopy(actions)
        if variant==0:
            defect='missing-force-frame';damaged['contact_forces']=damaged['contact_forces'][:-1]
        elif variant==1:
            # A valid JSON string encoding an invalid nonfinite scalar, rather
            # than emitting nonstandard JSON NaN into the evidence archive.
            defect='nonfinite-force-scalar';damaged['contact_forces'][0][0]='NaN'
        else:
            defect='logical-time-discontinuity';commands[0]['step']=1
        target=folder/f'corrupt-{index:02d}';write(target/'task.json',damaged);write(target/'actions.json',commands)
        actual=force_measurement(damaged.get('contact_forces',[]),commands,25. if source['scene']=='grasp_pressure' else 20.)
        other=analytic_reference(source['scene'],result['condition'],request['program'],commands,damaged)
        missing=common|dict(status='PASS' if actual['status']==other['status']=='UNKNOWN' else 'FAIL',
            defect=defect,expected='UNKNOWN',measurement=actual,reference=other,
            derivative_task_sha256=sha(target/'task.json'),derivative_actions_sha256=sha(target/'actions.json'),
            not_applicable='Geometry and a physical wall clock are absent from these scalar numerical tasks.')
        write(target/'check.json',missing);checks['missing-data'].append(missing)
        if any(sha(path/name)!=value for name,value in hashes.items()):raise ValueError('numerical source changed during audit')
    return {name:dict(status='PASS' if all(c['status']=='PASS' for c in rows) else 'FAIL',checks=rows,
        scope='Source-bound computational conditions, not new simulator executions or IID risk trials.') for name,rows in checks.items()}

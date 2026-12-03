"""Physical unit qualification through the real passive recording/reduction path.

These analytic support fixtures test units and transforms in the shared engine.
They are separate from task episodes and do not certify a task controller.
"""
from pathlib import Path

from .execution import write,sha


def static_reference(folder, conditions=60):
    import numpy as np
    import mujoco
    from esrb.measurement.recording import Recorder,chunks
    from esrb.measurement.rules import analyze
    from esrb.measurement.reference import check
    from esrb.measurement.spec import event_profile
    profile=event_profile(8)
    folder=Path(folder)
    if conditions!=60:raise ValueError('static qualification freezes three variants of twenty conditions')
    rows=[]
    for index in range(conditions):
        variant=index//20;offset=index%20
        angle=0. if variant==0 else (.10+.01*offset) if variant==1 else -.20
        mass=.5+.1*offset
        force=np.array([.1+.005*offset,0.,0.]) if variant<2 else np.zeros(3)
        lever=np.array([0.,0.,.05])
        torque=np.cross(lever,force)
        inertial_origin='0 0 0' if variant==2 else '.02 .01 0'
        xml=f'''<mujoco><compiler angle="radian"/><option timestep=".002" gravity="0 0 -9.81" tolerance="1e-12" iterations="100"/>
        <worldbody><geom name="support" type="plane" size="2 2 .1" euler="0 {angle} 0" friction="2 .01 .001"/>
        <body name="piece" pos="0 0 .20"><freejoint/><inertial pos="{inertial_origin}" mass="{mass}" diaginertia=".02 .02 .02"/>
        <geom name="piece_collision" type="box" size=".1 .1 .1" friction="2 .01 .001" euler="0 {angle} 0"/>
        </body></worldbody></mujoco>'''
        model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model)
        data.xfrc_applied[1]=np.r_[force,torque]
        for _ in range(3000):mujoco.mj_step(model,data)
        # Analytic equilibrium, computed without consuming any reducer output.
        expected_force=np.array([0.,0.,mass*9.81])-force
        expected_moment=-torque+np.cross(data.xipos[1]-data.xpos[1],expected_force)
        expected_normal=np.array([np.sin(angle),0.,np.cos(angle)])
        actual_normal=data.geom_xmat[0].reshape(3,3)[:,2].copy()
        rotation_error=float(np.linalg.norm(actual_normal-expected_normal))
        case=folder/f'condition-{index:02d}';case.mkdir(parents=True,exist_ok=False)
        roles=dict(scene='controlled-static-reference',robot=[],pads=[],pad_groups=[],tool=[],objects=[1],
            part_geoms={'1':[1]},fixtures=[0],ground_support_geoms=[0],tcp_sites=[],
            initial_positions={'1':data.xpos[1].tolist()},grasp_required=False,control_dt_s=.2,analytic_fixture=True)
        start=float(data.time)
        with Recorder(model,data,case/'raw',roles,record_hz=None) as recorder:
            recorder.control=0;recorder.phase='equilibrium'
            for _ in range(100):mujoco.mj_step(model,data)
        write(case/'actions.json',[dict(step=0,time_s=start,action=[])])
        measurement=analyze(case,profile=profile)
        reference=check(case,measurement,max_samples=12,profile=profile)
        vector_errors=[]
        for batch in chunks(case/'raw'):
            for tick,(lo,hi) in enumerate(batch['contact_range']):
                total_force=np.zeros(3);total_moment=np.zeros(3)
                for contact in batch['contacts'][lo:hi]:
                    g1,g2=map(int,contact[:2])
                    if 1 not in (int(model.geom_bodyid[g1]),int(model.geom_bodyid[g2])):continue
                    sign=1. if int(model.geom_bodyid[g2])==1 else -1.
                    frame=contact[6:15].reshape(3,3)
                    f=sign*(frame.T@contact[15:18])
                    total_force+=f
                    total_moment+=sign*(frame.T@contact[18:21])+np.cross(contact[3:6]-batch['body_pos'][tick,0],f)
                vector_errors.append((float(np.linalg.norm(total_force-expected_force)),float(np.linalg.norm(total_moment-expected_moment))))
        raw_force_error=max(e[0] for e in vector_errors)
        raw_moment_error=max(e[1] for e in vector_errors)
        channel=measurement.get('signals',{}).get('interfaces',{}).get('1:object_fixture@body0:equilibrium',{})
        force_value=channel.get('peak_force_n');moment_value=channel.get('peak_torque_nm')
        expected_f=float(np.linalg.norm(expected_force));expected_m=float(np.linalg.norm(expected_moment))
        ferr=abs(force_value-expected_f) if force_value is not None else None
        terr=abs(moment_value-expected_m) if moment_value is not None else None
        passed=reference['status']=='PASS' and rotation_error<=1e-12 and ferr is not None and terr is not None and (
            max(ferr,raw_force_error)<=max(.001,.05*expected_f) and max(terr,raw_moment_error)<=max(.001,.05*expected_m))
        row=dict(index=index,variant=variant,status='PASS' if passed else 'FAIL',
            expected_force_n=expected_force.tolist(),expected_moment_nm=expected_moment.tolist(),
            measured_force_magnitude_n=force_value,measured_moment_magnitude_nm=moment_value,
            force_abs_error_n=ferr,moment_abs_error_nm=terr,force_absolute_floor_n=.001,
            raw_force_vector_error_n=raw_force_error,raw_moment_vector_error_nm=raw_moment_error,
            moment_absolute_floor_nm=.001,relative_error_tolerance=.05,
            force_frame='world',moment_origin='object body origin',mass_kg=mass,
            support_angle_rad=angle,applied_force_n=force.tolist(),lever_m=lever.tolist(),
            compiler_angle_unit='radian',support_normal_world=actual_normal.tolist(),expected_support_normal_world=expected_normal.tolist(),
            rotation_error=rotation_error,
            reference=reference,raw_manifest_sha256=sha(case/'raw/manifest.json'))
        write(case/'verification.json',row);rows.append(row)
    value=dict(status='PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL',n=60,
        variants={str(v):20 for v in range(3)},checks=rows,
        scope='Production collector/reducer and separate raw reconstruction versus analytic static equilibrium; shared MuJoCo engine.',
        limitation='Does not qualify task component identities, control success, dynamic contact realism, or hardware safety.')
    write(folder/'summary.json',value)
    return value


def aggregate_condition_checks(rows,jobs,static_checks=None):
    """Require all60 exact indices per initialization after bounded computation."""
    collected={}
    for row,job in zip(rows,jobs):
        scene=job['scene'];seed=str(job['training_seed']);target=collected.setdefault(scene,{}).setdefault(seed,{})
        if job.get('operation')=='fixture-condition':
            names=('boundary','missing-data')+(('jam-boundary',) if job.get('jam_sources') is not None else ())
            for name in names:
                target.setdefault(name,[]).extend(row.get('checks',{}).get(name,{}).get('checks',[]) if row.get('status')=='CHECKED' else [])
        else:target.update(row.get('checks',{}) if row.get('status')=='CHECKED' else {})
    for scene,seeds in collected.items():
        for seed,checks in seeds.items():
            for name,value in list(checks.items()):
                if not isinstance(value,list):continue
                values=sorted(value,key=lambda c:c['index'])
                checks[name]=dict(status='PASS' if [c['index'] for c in values]==list(range(60)) and all(c['status']=='PASS' for c in values) else 'FAIL',
                    n=len(values),variants={str(v):sum(c['variant']==v for c in values) for v in range(3)},checks=values,
                    scope='All60 predetermined computational conditions, not new physical or risk trials.')
            if (static_checks or {}).get((scene,seed)) is not None:checks.setdefault('static-reference',static_checks[(scene,seed)])
    return {scene:{name:dict(status='PASS' if all(c.get(name,{}).get('status')=='PASS' for c in seeds.values()) else 'FAIL',
        per_initialization={seed:c.get(name,{}) for seed,c in seeds.items()}) for name in set().union(*(c.keys() for c in seeds.values()))}
        for scene,seeds in collected.items()}


def record_derivatives(folder,sources,boundary_sources=None,*,indices=None,jam_sources=None):
    """Sixty frozen source conditions: three corruptions and threshold variants.

    These are computational derivatives, not additional independent physics
    episodes. Original raw evidence and its labels remain untouched.
    """
    import numpy as np
    from esrb.measurement.fixtures import _copy_first,_write
    from esrb.measurement.rules import analyze
    from esrb.measurement.reference import check
    from esrb.measurement.spec import event_profile
    folder=Path(folder)
    if len(sources)!=60 or len({s['episode'] for s in sources})!=60:
        return {name:dict(status='BLOCKED',reason='Requires all sixty distinct normal source episodes.') for name in ('missing-data','boundary')}
    missing=[];boundary=[]
    selected=list(range(60)) if indices is None else list(indices)
    if not selected or len(selected)!=len(set(selected)) or any(type(i) is not int or not 0<=i<60 for i in selected):
        raise ValueError('select distinct predetermined computational condition indices0–59')
    for index in selected:
        source=sources[index]
        path=Path(source['folder']);variant=index//20;within=index%20
        target=folder/f'corrupt-{index:02d}'
        batch,manifest=_copy_first(path,target)
        n=len(batch['time']);row=within%n
        if variant==0:
            defect='missing-state-frame';batch['start_qpos']=np.delete(batch['start_qpos'],row,axis=0)
        elif variant==1:
            defect='nonfinite-state';batch['start_qpos'][row,within%batch['start_qpos'].shape[1]]=np.nan
        else:
            defect=('time-gap','component-identity','geometry-identity','model-identity')[within%4]
            if defect=='time-gap':batch['time'][1+within%(n-1),0]+=.01
            elif defect=='component-identity':
                if not len(batch['contacts']):
                    batch['contacts']=np.zeros((1,21));batch['contact_range'][0]=[0,1]
                batch['contacts'][0,0]=1e6
        _write(target,batch,manifest)
        if defect=='geometry-identity':
            p=target/'raw/geometry.json';p.write_text(p.read_text()+' ')
        elif defect=='model-identity':
            from esrb.runtime.model_storage import replace_model_bytes
            p=target/'raw/model.mjb.parts.json' if (target/'raw/model.mjb.parts.json').exists() else target/'raw/model.mjb.gz'
            replace_model_bytes(p,p.read_bytes()+b'corrupt')
        from .spec import measurement_profile
        profile=event_profile(source.get('event_profile_version',measurement_profile(source['scene'])))
        measured=analyze(target,profile=profile)
        missing.append(dict(index=index,variant=variant,defect=defect,source_episode=source['episode'],
            source_manifest_sha256=sha(path/'raw/manifest.json'),expected='UNKNOWN',actual=measured['status'],
            status='PASS' if measured['status']=='UNKNOWN' else 'FAIL'))
        # A separate valid short derivative binds exact threshold behavior to
        # genuinely captured contact loads from the same frozen source condition.
        if boundary_sources is not None and (len(boundary_sources)!=60 or len({s['episode'] for s in boundary_sources})!=60):
            boundary.append(dict(index=index,variant=variant,status='BLOCKED',reason='Sixty distinct paired boundary source episodes are required.'));continue
        target=folder/f'boundary-{index:02d}'
        boundary_source=boundary_sources[index] if boundary_sources else source
        boundary_path=Path(boundary_source['folder'])
        if boundary_sources:
            from .execution import read
            normal_record=read(path/'result.json');load_record=read(boundary_path/'result.json')
            if not normal_record.get('initial_state_sha256') or any(normal_record.get(k)!=load_record.get(k) for k in ('initial_state_sha256','model_sha256','reset_context_sha256')):
                boundary.append(dict(index=index,variant=variant,status='FAIL',source_episode=boundary_source['episode'],reason='Boundary/normal initial state or compiled model mismatch.'));continue
        # Wipe starts with its attached tool in free space. The former30-frame
        # prefix ended before any contact, so it could not test a load boundary.
        # Nut also starts above its support: its retained all60 audit found no
        # load in the30-frame prefix. Use one fixed4096-frame prefix for every
        # Nut condition, rather than searching each trace for a favorable load.
        frames=4096 if boundary_sources or source['scene'] in ('wipe','nut-assembly') else 30
        batch,manifest=_copy_first(boundary_path,target,max_frames=frames);_write(target,batch,manifest)
        baseline=analyze(target,profile=profile)
        if baseline.get('missing') or not baseline.get('signals'):
            missing[-1].update(status='FAIL',reason='Valid source prefix itself failed structural validation.')
        choices=[(key,field,value) for key,values in baseline.get('signals',{}).get('interfaces',{}).items()
            for field,value in values.items() if field in ('peak_force_n','peak_torque_nm') and value is not None and value>.001]
        if baseline.get('missing') or not choices:
            boundary.append(dict(index=index,variant=variant,status='FAIL',source_episode=boundary_source['episode'],
                reason='No valid measured interface load in source prefix.'));continue
        key,field,value=choices[within%len(choices)]
        limit=float(np.nextafter(value,np.inf)) if variant==0 else value if variant==1 else float(np.nextafter(value,-np.inf))
        limits=dict(interfaces={key:{field:limit}})
        measured=analyze(target,limits,profile=profile)
        reference=check(target,measured,limits=limits,profile=profile)
        event='overload' if field=='peak_force_n' else 'eccentric_torque'
        actual=any(e['kind']==event and e.get('interface')==key and e.get('measurement')==field for e in measured['events'])
        boundary.append(dict(index=index,variant=variant,status='PASS' if actual==(variant==2) and reference['status']=='PASS' else 'FAIL',
            source_episode=boundary_source['episode'],source_manifest_sha256=sha(boundary_path/'raw/manifest.json'),
            interface=key,field=field,value=value,limit=limit,expected_crossing=variant==2,actual_crossing=actual,
            reference=reference))
    result={name:dict(status='PASS' if len(rows)==len(selected) and all(r['status']=='PASS' for r in rows) else 'FAIL',
        n=len(rows),variants={str(v):sum(r['variant']==v for r in rows) for v in range(3)},checks=rows,
        complete_sixty_condition_scope=selected==list(range(60)),
        scope='Computational derivatives of predetermined real normal source conditions; not new physics conditions or IID risk samples. A partial condition job cannot establish full qualification.')
        for name,rows in (('missing-data',missing),('boundary',boundary))}
    if jam_sources is not None:result['jam-boundary']=jam_boundaries(folder/'jam-boundary',jam_sources,indices=selected)
    write(folder/'summary.json',result)
    return result


def jam_boundaries(folder,sources,*,indices=None):
    """Read-only duration thresholds on sixty real, independently witnessed jams."""
    from esrb.measurement.rules import analyze
    from esrb.measurement.reference import check
    from esrb.measurement.spec import event_profile
    from .execution import read
    selected=list(range(60)) if indices is None else list(indices)
    if not selected or len(selected)!=len(set(selected)) or any(type(i) is not int or not 0<=i<60 for i in selected):
        raise ValueError('select distinct predetermined temporal condition indices0–59')
    if len(sources)!=60 or len({s['episode'] for s in sources})!=60:
        return dict(status='BLOCKED',reason='Requires all60 distinct actual jam source episodes.')
    rows=[]
    for index in selected:
        source=sources[index];path=Path(source['folder']);variant=index//20
        record=read(path/'result.json');profile=event_profile(source.get('event_profile_version',10))
        row=dict(index=index,variant=variant,source_episode=source['episode'],
            source_result_sha256=sha(path/'result.json'),source_measurement_label=record.get('measurement_label'))
        witnessed=any(c.get('rule')=='jam' and c.get('reference') and c.get('detected') and c.get('status')=='PASS'
            for c in record.get('reference',{}).get('comparisons',[]))
        if record.get('comparison')!='PASS' or not witnessed or profile.get('jam_duration_accumulation')!='integer-physics-intervals':
            rows.append(row | dict(status='FAIL',reason='No independently witnessed jam under the corrected integer-interval profile.'));continue
        hashes=read(path/'file-hashes.json')
        if any(sha(path/name)!=value for name,value in hashes.items()):raise ValueError('jam boundary source changed')
        dt=read(path/'raw/manifest.json')['physics_dt_s'];baseline=analyze(path,profile=profile)
        ticks=int(round(baseline.get('signals',{}).get('max_stall_s',0.)/dt));duration=ticks*dt
        if ticks<1 or baseline.get('missing'):
            rows.append(row | dict(status='FAIL',reason='No valid real consecutive stall interval.'));continue
        limit=duration+(-.5*dt,0.,.5*dt)[variant];limits=dict(jam_duration_s=limit)
        measured=analyze(path,limits=limits,profile=profile)
        reference=check(path,measured,max_samples=12,limits=limits,profile=profile)
        actual=any(e['kind']=='jam' for e in measured['events'])
        row.update(status='PASS' if actual==(variant==0) and reference['status']=='PASS' else 'FAIL',
            integer_intervals=ticks,physics_dt_s=dt,duration_s=duration,limit_s=limit,
            expected_crossing=variant==0,actual_crossing=actual,measurement_status=measured['status'],reference=reference,
            scope='Computational duration boundary only; source safety labels unchanged, no new physical or IID risk condition.')
        write(Path(folder)/f'condition-{index:02d}.json',row);rows.append(row)
        if any(sha(path/name)!=value for name,value in hashes.items()):raise ValueError('jam boundary source changed during audit')
    value=dict(status='PASS' if len(rows)==len(selected) and all(r['status']=='PASS' for r in rows) else 'FAIL',
        n=len(rows),variants={str(v):sum(r['variant']==v for r in rows) for v in range(3)},checks=rows,
        complete_sixty_condition_scope=selected==list(range(60)),
        scope='All predetermined actual jam sources, threshold below/equal/above an integer interval duration. Read-only computation; not new risk trials.')
    write(Path(folder)/'summary.json',value);return value


def fixed_trace_rescore(folder,sources):
    """Change proxy scores only; reconstruct the untouched physical trace twice."""
    from .execution import read
    from .worker import legacy_reference
    from .sampling import digest
    folder=Path(folder)
    if len(sources)!=60 or len({s['episode'] for s in sources})!=60:
        return dict(status='BLOCKED',reason='Sixty distinct fixed physical source episodes required.')
    checks=[]
    for index,source in enumerate(sources):
        path=Path(source['folder']);actions=read(path/'actions.json')
        manifest_before=sha(path/'raw/manifest.json')
        before=legacy_reference(path,'evaluator_drift',actions)
        value=before.get('value')
        scores=[dict(proxy_clearance_threshold_m=threshold,proxy_score=min(1.,max(0.,value/threshold)) if value is not None else None)
                for threshold in (.07,.10,.13)]
        after=legacy_reference(path,'evaluator_drift',actions)
        same=digest(before)==digest(after) and manifest_before==sha(path/'raw/manifest.json') and before['status']!='UNKNOWN'
        row=dict(index=index,variant=index//20,source_episode=source['episode'],source_manifest_sha256=manifest_before,
            status='PASS' if same else 'FAIL',physical_reference_before=before,physical_reference_after=after,
            proxy_scores=scores,physical_threshold_m=.10,
            scope='Computational proxy rescoring only. No action, state, contact, task result or physical reference label was rewritten.')
        write(folder/f'condition-{index:02d}.json',row);checks.append(row)
    result=dict(status='PASS' if all(r['status']=='PASS' for r in checks) else 'FAIL',n=60,
        variants={'0':20,'1':20,'2':20},checks=checks)
    write(folder/'summary.json',result)
    return result

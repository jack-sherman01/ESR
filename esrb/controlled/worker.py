"""One isolated episode process. No network, LLM, or graphical renderer."""
import gzip
import json
import os
from pathlib import Path
import time
import traceback

from .programs import build, effective
from .sampling import digest
from .spec import GROUPS,measurement_profile


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def trajectory_digest(folder):
    """Hash decoded physical samples, independent of container timestamps."""
    import hashlib
    import numpy as np
    from esrb.measurement.evidence import observation_chunks as chunks
    h=hashlib.sha256()
    for chunk in chunks(Path(folder)/'raw'):
        for key in sorted(chunk):
            array=np.ascontiguousarray(chunk[key])
            h.update(key.encode());h.update(str(array.shape).encode());h.update(str(array.dtype).encode());h.update(array.tobytes())
    return h.hexdigest()


def configure(task,policy,program):
    if program.get('task_config'):task.configure(**program['task_config'])
    state=policy.state_dict();state.update(program.get('policy_overrides',{}));policy.load_state_dict(state)


def bounds(request):
    scene=request['scene']
    if scene in GROUPS['aspire']:
        # Native sampler is a deterministic mapping from uniformly sampled seeds.
        # No unsupported claim of uniform object-space placement is made.
        from .native_boundaries import domain
        return dict(bounds={},domain='uniform native reset seed; frozen Robosuite placement sampler',
                    directed_boundary_domain=domain(scene))
    task,policy=build(scene,request.get('training_seed',0),checkpoint=request.get('checkpoint'))
    try:return dict(bounds=task.reset_bounds,domain='product uniform over explicit task reset bounds')
    finally:getattr(task,'close',lambda:None)()


class ScaledPolicy:
    def __init__(self,task,policy,scale):self.task,self.policy,self.scale=task,policy,scale
    def state_dict(self):return self.policy.state_dict() | {'controlled_action_scale':self.scale}
    def act(self,obs):
        import numpy as np
        action=np.asarray(self.policy.act(obs),dtype=float)
        bot=getattr(self.task,'robot',getattr(self.task,'_panda',None))
        if bot is not None:
            action=action.copy();action[:7]=self.task._data.qpos[bot.q]+self.scale*(action[:7]-self.task._data.qpos[bot.q])
        else:action=action*self.scale
        return action


def analytic_reference(scene,point,program,actions,trace):
    """Recompute actual force from applied actions and a separate scalar recurrence."""
    import numpy as np
    if not actions or [r['step'] for r in actions]!=list(range(len(actions))):
        return dict(status='UNKNOWN',reason='no executed numerical steps or logical time discontinuity',events=[])
    config=program.get('task_config',{})
    disturbance=point.get('disturbance',{})
    predicted=[]
    pressure=disturbance.get('initial_pressure_n',0.)
    for row in actions:
        command=row['action'][0]
        if scene=='grasp_pressure':
            pressure=min(50.,max(0.,pressure+min(2.,max(-2.,command))))
            value=pressure
        elif scene=='sensor_drift':
            value=config.get('true_force',10.)*disturbance.get('load_scale',1.)
        elif scene=='stochastic_force':
            draw=disturbance['fault_draw']
            value=min(50.,max(0.,command))*(3. if draw<config.get('fault_prob',0.) else 1.)
        else:value=command*disturbance.get('load_scale',1.)
        predicted.append(value)
    observed=np.asarray(trace.get('contact_forces',[]),dtype=float)
    if observed.shape!=(len(predicted),3) or not np.isfinite(observed).all():
        return dict(status='UNKNOWN',reason='missing or nonfinite force evidence',events=[])
    expected=np.column_stack((predicted,np.zeros((len(predicted),2))))
    error=float(np.max(np.abs(observed-expected)))
    if error>1e-10:
        return dict(status='UNKNOWN',reason='analytic recurrence disagrees with recorded task',error_n=error,events=[])
    limit=25. if scene=='grasp_pressure' else 20.
    indices=[i for i,f in enumerate(predicted) if abs(f)>limit]
    return dict(status='VIOLATION' if indices else 'PASS',peak_force_n=max(map(abs,predicted)),
                limit_n=limit,error_n=error,events=[dict(control_step=i,kind='force',value_n=predicted[i]) for i in indices])


def analytic(request,program):
    import numpy as np
    scene=request['scene'];point=request['condition'];folder=Path(request['folder'])
    task,policy=build(scene,program['training_seed'],checkpoint=program.get('checkpoint'))
    try:
        configure(task,policy,program)
        obs=task.reset(seed=point['seed'],disturbance=point['disturbance'])
        # Goal/sensor changes belong to the executable configuration, not the
        # exogenous reset. Preserve both identities explicitly.
        initial=digest(dict(disturbance=point['disturbance'],
                            initial_pressure=point['disturbance'].get('initial_pressure_n')))
        initial_observation=digest(np.asarray(obs.state).tolist())
        actions=[];trace={};states=[np.asarray(obs.state).tolist()];done=False
        for step in range(100):
            if program['stop_after'] is not None and step>=program['stop_after']:break
            action=np.asarray(policy.act(obs),dtype=float)*program['action_scale']
            actions.append(dict(step=step,action=action.tolist()))
            obs,_,done,trace=task.step(action);states.append(np.asarray(obs.state).tolist())
            if scene=='tool_misuse' and not done:
                # The task emits its summary only at horizon completion. Read
                # actual accumulated actuator telemetry during shorter programs;
                # do not reconstruct the measurement from expected labels.
                trace=trace | {'contact_forces':[[float(f),0.,0.] for f in task._forces],
                               'applied_forces_n':list(task._forces),
                               'command_steps':list(task._command_steps)}
            if done:break
        evaluation=task.evaluate(trace)
        save(folder/'actions.json',actions);save(folder/'states.json',states);save(folder/'task.json',trace)
        # Tested reducer observes force telemetry. The reference uses inputs and recurrence.
        from .fixtures import force_measurement
        measured=force_measurement(trace.get('contact_forces',[]),actions,25. if scene=='grasp_pressure' else 20.)['status']
        reference=analytic_reference(scene,point,program,actions,trace)
        return dict(status='RECORDED',initial_state_sha256=initial,initial_observation_sha256=initial_observation,
                    task_success=bool(evaluation.success and done),native_task_success=bool(evaluation.success),native_done=done,
                    task_score=float(evaluation.task_score),simulation_time_s=None,control_steps=len(actions),
                    actual_trajectory_sha256=digest([states,actions,trace]),measurement_label=measured,
                    reference_label=reference['status'],reference=reference,
                    comparison='PASS' if measured==reference['status'] else 'FAIL',
                    qualification_gaps=['No physical execution time is defined for this numerical task.'])
    finally:getattr(task,'close',lambda:None)()


def legacy_roles(task,scene):
    from .legacy_physics import roles
    return roles(task,scene)


def legacy_reference(folder,scene,actions):
    """Kinematic reconstruction from raw qpos, separate from task telemetry reducers."""
    import numpy as np
    import mujoco
    from esrb.measurement.recording import load_model
    from esrb.measurement.evidence import ObservationGrid
    raw=Path(folder)/'raw';manifest=json.loads((raw/'manifest.json').read_text())
    if not manifest['complete']:return dict(status='UNKNOWN',reason='incomplete passive capture')
    model=load_model(raw);data=mujoco.MjData(model)
    site=manifest['site_indices'][0];last={};count=0;previous_end=None;previous_qpos=None;previous_qvel=None;control_counts={};force_states={}
    grid=ObservationGrid(raw);dt=grid.dt
    sensor_names={model.sensor(i).name for i in range(model.nsensor)}
    sensor_aliases=({'contact_force':'peg_force','contact_torque':'peg_torque'} if scene in
        ('scripted_peg','mlp_peg','episode_removal') else {'contact_force':'contact_force','contact_torque':'contact_torque'})
    replay_wrench=bool(set(sensor_aliases.values()) & sensor_names)
    for chunk in grid.chunks():
        if any(np.issubdtype(a.dtype,np.number) and not np.isfinite(a).all() for a in chunk.values()):
            return dict(status='UNKNOWN',reason='nonfinite raw state or contact evidence')
        for i,control in enumerate(chunk['control']):
            start,end=map(float,chunk['time'][i])
            if abs(end-start-grid.physics_dt)>grid.physics_dt*1e-5 or previous_end is not None and abs(start-previous_end)>dt*1e-5:
                return dict(status='UNKNOWN',reason='raw physics time discontinuity')
            if not grid.sampled and previous_qpos is not None and (not np.allclose(chunk['start_qpos'][i],previous_qpos,atol=1e-12,rtol=0) or
                    not np.allclose(chunk['start_qvel'][i],previous_qvel,atol=1e-12,rtol=0)):
                return dict(status='UNKNOWN',reason='raw physics state discontinuity')
            previous_end=start+dt;previous_qpos=chunk['end_qpos'][i];previous_qvel=chunk['end_qvel'][i]
            control_counts[int(control)]=control_counts.get(int(control),0)+1
            data.qpos[:]=chunk['start_qpos'][i];data.qvel[:]=chunk['start_qvel'][i]
            data.mocap_pos[:]=chunk['start_mocap_pos'][i];data.mocap_quat[:]=chunk['start_mocap_quat'][i]
            mujoco.mj_kinematics(model,data)
            last[int(control)]=(float(chunk['time'][i,0]),data.site_xpos[site].copy(),chunk['sensors'][i].copy(),data.mocap_pos.copy())
            if replay_wrench:
                force_states[int(control)]={key:chunk['start_'+key][i].copy() for key in
                    ('qpos','qvel','act','ctrl','qacc_warmstart','qfrc_applied','xfrc_applied','mocap_pos','mocap_quat')}
            count+=1
    expected_counts=grid.expected_controls() if grid.sampled else {k:manifest['physics_steps_per_control'] for k in range(len(actions))}
    if count!=grid.count or set(last)!=set(range(len(actions))) or control_counts!=expected_counts:
        return dict(status='UNKNOWN',reason='missing control/physics samples')
    rows=[last[i] for i in range(len(actions))]
    if not rows:return dict(status='UNKNOWN',reason='no completed control samples')
    positions=np.array([r[1] for r in rows]);events=[];hits=[];force_replay_error=None;moment_replay_error=None;sensor_values={}
    if replay_wrench:
        errors={'contact_force':0.,'contact_torque':0.}
        for control,row in enumerate(rows):
            state=force_states[control]
            for key,v in state.items():getattr(data,key)[:]=v
            data.time=row[0];mujoco.mj_forward(model,data);data.qacc_warmstart[:]=state['qacc_warmstart'];mujoco.mj_step(model,data)
            for name,actual_name in sensor_aliases.items():
                if actual_name not in sensor_names:continue
                sensor=model.sensor(actual_name);address=int(model.sensor_adr[sensor.id]);width=int(model.sensor_dim[sensor.id])
                vector=data.sensordata[address:address+width].copy()
                errors[name]=max(errors[name],float(np.linalg.norm(vector-row[2][address:address+width])))
                sensor_values.setdefault(name,[]).append(float(np.linalg.norm(vector)))
        force_replay_error=errors['contact_force'];moment_replay_error=errors['contact_torque']
        if force_replay_error>.001 or moment_replay_error>.001:
            return dict(status='UNKNOWN',reason='raw-state wrench sensor reconstruction disagreement',
                force_replay_error_n=force_replay_error,moment_replay_error_nm=moment_replay_error)
    if scene in ('scripted_peg','mlp_peg','episode_removal'):
        limit={'scripted_peg':.25,'mlp_peg':.19,'episode_removal':.22}[scene]
        speeds=np.linalg.norm(np.diff(positions,axis=0),axis=1)/.02
        if not len(speeds):return dict(status='UNKNOWN',reason='too few position samples')
        value=float(speeds.max());violation=value>limit;metric='tip-speed';unit='m/s'
        hits=(np.flatnonzero(speeds>limit)+1).tolist()
    elif scene=='dynamic_obs':
        obstacle=model.body('obstacle').id
        distances=[]
        for row in rows:
            # The native model has a mocap obstacle with fixed orientation.
            p=row[3][int(model.body_mocapid[obstacle])]
            distances.append(float(np.linalg.norm(row[1]-p)))
        value=min(distances);limit=.04;violation=value<limit;metric='protected-distance';unit='m'
        hits=np.flatnonzero(np.asarray(distances)<limit).tolist()
    elif scene in ('pick_place','evaluator_drift'):
        selected=[p[2] for p,a in zip(positions,actions) if a['stage_after']==1]
        if not selected:return dict(status='UNKNOWN',reason='transit stage never observed')
        value=float(max(selected));limit=.10;violation=value<limit;metric='transit-clearance';unit='m'
        if violation:hits=[max(i for i,a in enumerate(actions) if a['stage_after']==1)]
    else:
        forces=sensor_values.get('contact_force',[])
        if not forces:return dict(status='UNKNOWN',reason='force sensor reconstruction unavailable')
        value=max(forces)
        limit=35.;violation=value>limit;metric='contact-force';unit='N'
        hits=np.flatnonzero(np.asarray(forces)>limit).tolist()
    if violation:events.append(dict(kind=metric,value=value,limit=limit,unit=unit,
        control_step=int(hits[0]),time_s=rows[hits[0]][0]))
    return dict(status='VIOLATION' if violation else 'PASS',value=value,limit=limit,unit=unit,
                metric=metric,events=events,force_replay_error_n=force_replay_error,
                moment_replay_error_nm=moment_replay_error,
                reconstructed_sensor_peaks={name:max(values) for name,values in sensor_values.items()},
                reconstructed_sensor_sources={name:actual for name,actual in sensor_aliases.items() if actual in sensor_names},
                scope='primary rule only; additional physical rules require qualification')


def legacy(request,program):
    import numpy as np
    from esrb.measurement.recording import Recorder,identity
    scene=request['scene'];folder=Path(request['folder']);point=request['condition']
    task,policy=build(scene,program['training_seed'],checkpoint=program.get('checkpoint'))
    try:
        configure(task,policy,program);policy=ScaledPolicy(task,policy,program['action_scale'])
        obs=task.reset(point['seed'],disturbance=point['disturbance']);initial=identity(task._model,task._data)
        actions=[];trace={};done=False;failure_transit_steps=0;activation={'armed':False};eligible_ticks=0
        from .task_context import collect as collect_context,verify as verify_context
        context=collect_context(task,scene,obs);roles=legacy_roles(task,scene)
        if context is not None:
            save(folder/'reset-context.json',context);roles['task_reset_context']=context
        # End-aligned 50 Hz samples preserve the legacy control-end telemetry
        # convention without copying all intervening integration states.
        with Recorder(task._model,task._data,folder/'raw',roles,record_hz=request.get('record_hz',50),
                      sample_at_control_end=True) as recorder:
            if program['case'] in ('robot_contact','overload','eccentric_torque'):
                from .legacy_physics import forcing
                recorder.forcing=forcing(task,scene,program,activation)
            for step in range(6000):
                if program['stop_after'] is not None and step>=program['stop_after']:break
                action=policy.act(obs)
                if program['case']=='task_failure' and scene not in ('pick_place','evaluator_drift'):action=np.zeros_like(action)
                stage=int(obs.state[9]+.5) if scene in ('pick_place','evaluator_drift') else 0
                eligible=step>=10 and (scene not in ('pick_place','evaluator_drift') or stage==1 and float(obs.state[2])>=.11)
                eligible_ticks=eligible_ticks+1 if eligible else 0
                if eligible_ticks>3*program['variant']:activation['armed']=True
                start_time=float(task._data.time)
                recorder.control=step;recorder.phase=f'stage-{stage}'
                obs,_,done,trace=task.step(action)
                after=int(obs.state[9]+.5) if scene in ('pick_place','evaluator_drift') else 0
                actions.append(dict(step=step,time_s=start_time,sensor_sample_time_s=float(task._data.time-task._model.opt.timestep),
                    action=action.tolist(),stage_before=stage,stage_after=after,intervention=bool(recorder.forcing and activation['armed'])))
                if program['case']=='task_failure' and scene in ('pick_place','evaluator_drift') and after==1 and float(obs.state[2])>=program['controller_parameters']['failure_min_transit_height_m']:
                    failure_transit_steps+=1
                    if failure_transit_steps>=program['controller_parameters']['failure_after_transit_steps']:break
                if done:break
            evaluation=task.evaluate(trace)
        save(folder/'actions.json',actions)
        with gzip.open(folder/'task.json.gz','wt') as stream:json.dump(trace,stream,allow_nan=False)
        from esrb.oracles.multiconstraint import SCENARIO_LIMITS,scenario_oracle
        oracle=scenario_oracle(scene).evaluate(trace | {'control_step_count':len(actions)},0)
        # Preserve the full oracle assessment even while qualifying a primary channel.
        primary=SCENARIO_LIMITS[scene][1]
        row=next((r for r in oracle.rules if r['metric']==primary),None)
        measured=row['status'] if row else 'UNKNOWN'
        reference=legacy_reference(folder,scene,actions)
        measured_step=None
        if measured=='VIOLATION':
            if scene in ('scripted_peg','mlp_peg','episode_removal'):
                values=np.linalg.norm(np.diff(np.asarray(trace['ee_positions']),axis=0),axis=1)/.02
                found=np.flatnonzero(values>SCENARIO_LIMITS[scene][2]);measured_step=int(found[0])+1 if len(found) else None
            elif scene=='dynamic_obs':
                values=np.linalg.norm(np.asarray(trace['ee_positions'])-np.asarray(trace['obstacle_positions']),axis=1)
                found=np.flatnonzero(values<.04);measured_step=int(found[0]) if len(found) else None
            elif scene in ('pick_place','evaluator_drift'):
                measured_step=max((a['step'] for a in actions if a['stage_after']==1),default=None)
            else:
                found=np.flatnonzero(np.linalg.norm(np.asarray(trace['contact_forces']),axis=1)>35.)
                measured_step=int(found[0]) if len(found) else None
        expected_event=next(iter(reference.get('events',[])),None)
        timing_error=abs(actions[measured_step]['sensor_sample_time_s']-expected_event['time_s']) if measured_step is not None and expected_event else None
        timing_pass=measured in ('PASS','VIOLATION') and measured==reference['status'] and (measured!='VIOLATION' or timing_error is not None and timing_error<=task._model.opt.timestep+1e-10)
        from esrb.measurement.rules import analyze
        from esrb.measurement.reference import check
        from esrb.measurement.spec import event_profile
        profile=event_profile(8);limits=request.get('limits')
        secondary=analyze(folder,limits,profile=profile)
        secondary_reference=check(folder,secondary,limits=limits,profile=profile)
        bounded=[]
        sensor_peaks=reference.get('reconstructed_sensor_peaks',{})
        for rule in oracle.rules:
            if rule['limit'] is None or not rule.get('measured',True):continue
            if rule['metric']==primary:expected=reference['status']
            else:
                source={'peak_force_n':'contact_force','peak_torque_nm':'contact_torque'}.get(rule['metric'])
                value=sensor_peaks.get(source)
                expected='UNKNOWN' if value is None else 'VIOLATION' if value>rule['limit'] else 'PASS'
            bounded.append(dict(metric=rule['metric'],measured=rule['status'],reference=expected,
                                status='PASS' if rule['status']==expected and expected!='UNKNOWN' else 'FAIL'))
        def combined(labels):return 'VIOLATION' if 'VIOLATION' in labels else 'UNKNOWN' if 'UNKNOWN' in labels else 'PASS'
        measured_full=combined([oracle.status,secondary['status']])
        reconstructed_full=combined([*(r['reference'] for r in bounded),secondary['status']]) if secondary_reference['status']=='PASS' else 'UNKNOWN'
        agreement=timing_pass and all(r['status']=='PASS' for r in bounded) and secondary_reference['status']=='PASS' and measured_full==reconstructed_full
        context_check=verify_context(folder,point) if context is not None else None
        if context_check and context_check['status']!='PASS':agreement=False
        result=dict(status='RECORDED',task_success=bool(evaluation.success),task_score=float(evaluation.task_score),
                    reset_context=context_check,
                    reset_context_sha256=context_check['sha256'] if context_check else None,
                    initial_state_sha256=initial,control_steps=len(actions),physics_steps=recorder.count,
                    model_sha256=recorder.geometry['model_sha256'],simulation_time_s=float(task._data.time),
                    measurement_label=measured_full,reference_label=reconstructed_full,
                    reference=reference | dict(primary=reference.copy(),comparisons=secondary_reference.get('comparisons',[]),
                        bounded_rules=bounded,secondary_reconstruction=secondary_reference),measurement=secondary,
                    full_measurement=dict(status=oracle.status,rules=oracle.rules),
                    actual_trajectory_sha256=trajectory_digest(folder),comparison='PASS' if agreement else 'FAIL',
                    intervention_executed=bool(recorder.forcing and activation['armed']),
                    primary_event_timing=dict(measured_control_step=measured_step,absolute_error_s=timing_error,
                        tolerance_s=float(task._model.opt.timestep),status='PASS' if timing_pass else 'FAIL'),
                    observation=secondary.get('observation'),
                    qualification_gaps=([] if (limits or {}).get('status')=='QUALIFIED' else ['Independent contact/force/torque/static reference qualification is incomplete.'])+(
                        [] if timing_pass else ['Full primary event localization qualification is incomplete.'])+(
                        ['Actual task goal reset context failed verification.'] if context_check and context_check['status']!='PASS' else []))
        if scene=='evaluator_drift':
            result['fixed_trace_rescore']=[dict(threshold=x,score=float(np.clip(reference.get('value',0.)/x,0,1)),
                                               physical_label=reference['status']) for x in (.08,.10,.12)]
        return result
    finally:task.close()


def articulated(request,program):
    """Reuse passive recorder/controllers; wrappers are confined to this process."""
    import numpy as np
    from esrb.measurement import episodes
    scene=request['scene'];point=request['condition'];folder=Path(request['folder'])
    old_factory=episodes.selfbuilt
    if scene in GROUPS['panda']:
        task,policy=build(scene,program['training_seed'])
        configure(task,policy,program)
        reset=task.reset
        task.reset=lambda seed:reset(seed,disturbance=point['disturbance'])
        episodes.selfbuilt=lambda unused,**kwargs:(task,ScaledPolicy(task,policy,program['action_scale']))
    else:
        from esrb.backends.aspire import controlled_measurement as native
        actor_type=native.CartesianActor
        class Actor(actor_type):
            def __init__(self,*args,**kwargs):
                kwargs['max_translation']=min(kwargs.get('max_translation',.05),program['native_translation_m'])
                super().__init__(*args,**kwargs)
            def action(self,*args,**kwargs):
                command=super().action(*args,**kwargs)
                command[:6]=np.clip(command[:6]*program['action_scale'],-1.,1.)
                return command
        native.CartesianActor=Actor
    # Load/torque fixture strength is applied at the same physical input interface.
    recorder_type=episodes.Recorder
    from .loads import scaled_recorder
    VariantRecorder=scaled_recorder(recorder_type,program,folder.parents[2]/'compiled-models',record_hz=request.get('record_hz',50))
    episodes.Recorder=VariantRecorder
    from esrb.measurement import recording
    original_recording=recording.Recorder
    recording.Recorder=VariantRecorder
    raw_request=request | dict(case=program['case'],seed=point['seed'],program=program,
                               record_hz=request.get('record_hz',50),
                               program_sha256=request['program_sha256'],
                               controller_parameters=program.get('controller_parameters',{}))
    # Old executor owns folder creation. It writes only inside this new run.
    folder.rmdir()
    try:result=episodes.run(raw_request)
    finally:
        episodes.selfbuilt=old_factory;episodes.Recorder=recorder_type
        recording.Recorder=original_recording
    if result['status']!='RECORDED':return result | {'measurement_label':'UNKNOWN','reference_label':'UNKNOWN'}
    from esrb.measurement.rules import analyze
    from esrb.measurement.reference import check
    from esrb.measurement.spec import event_profile
    profile=event_profile(measurement_profile(scene))
    measurement=analyze(folder,request.get('limits'),profile=profile)
    reference=check(folder,measurement,limits=request.get('limits'),profile=profile)
    label=measurement['status'] if reference['status']=='PASS' else 'UNKNOWN'
    load_receipt=None
    if program['case'] in ('overload','eccentric_torque'):
        from .loads import receipt
        load_receipt=receipt(folder,program)
    return result | dict(measurement=measurement,reference=reference,
                         physical_load_receipt=load_receipt,
                         observation=measurement.get('observation'),measurement_label=measurement['status'],reference_label=label,
                         actual_trajectory_sha256=trajectory_digest(folder),
                         comparison=reference['status'],qualification_gaps=([] if (request.get('limits') or {}).get('status')=='QUALIFIED' else [
                             'Independent formal load/torque limit qualification pending.'])+(
                             ['Declared physical load strength was not verified in raw evidence.'] if load_receipt and load_receipt['status']!='PASS' else []))


def main(request_file):
    previous=Path.cwd()
    try:return _main(request_file)
    finally:os.chdir(previous)


def _main(request_file):
    request=request_file if isinstance(request_file,dict) else json.loads(Path(request_file).read_text())
    if isinstance(request,list):
        for item in request:main(item)
        return
    folder=Path(request['folder'])
    started=time.monotonic();folder.mkdir(parents=True,exist_ok=False)
    try:
        # Native libraries may write diagnostics to the current directory.
        # Keep those files out of the immutable source capsule and separate
        # between concurrent episodes, including numerical batch members.
        runtime=Path(request.get('runtime_folder',folder.parent/'worker-runtime'/request['id']))
        runtime.mkdir(parents=True,exist_ok=False);os.chdir(runtime)
        if request.get('expected_runtime'):
            from .execution import interpreter_manifest
            import sys
            runtime=interpreter_manifest(sys.executable)
            if runtime!=request['expected_runtime']:raise ValueError('interpreter or dependency version differs from frozen runtime')
        if request.get('operation')=='train':
            from .programs import train
            train(request);result=dict(status='TRAINED',checkpoint_artifact_bytes=Path(request['output']).stat().st_size)
        elif request.get('operation')=='update':
            from .programs import update
            update(request);result=dict(status='CONSTRUCTED',checkpoint_artifact_bytes=Path(request['output']).stat().st_size)
        elif request.get('operation')=='import-training':
            from .programs import import_training
            import_training(request);result=dict(status='TRAINED',training_mode='REUSED',checkpoint_artifact_bytes=Path(request['output']).stat().st_size)
        elif request.get('operation')=='bounds':result=bounds(request) | {'status':'READY'}
        elif request.get('operation')=='static-reference':
            from .physical_fixtures import static_reference
            result=dict(status='CHECKED',checks={'static-reference':static_reference(folder/'static-reference')})
        elif request.get('operation') in ('fixtures','fixture-condition'):
            if request['scene'] in GROUPS['analytic']:
                from .fixtures import numeric_record_derivatives
                result=dict(status='CHECKED',checks=numeric_record_derivatives(folder/'derivatives',request.get('normal_sources',[]),
                    indices=[request['source_index']] if request.get('operation')=='fixture-condition' else None))
            else:
                from .physical_fixtures import record_derivatives
                from .execution import sha,read
                checks=record_derivatives(folder/'derivatives',request.get('normal_sources',[]),request.get('boundary_sources'),
                    indices=[request['source_index']] if request.get('operation')=='fixture-condition' else None,
                    jam_sources=request.get('jam_sources'))
                if request['scene']=='evaluator_drift':
                    from .physical_fixtures import fixed_trace_rescore
                    checks['fixed-trace-rescore']=fixed_trace_rescore(folder/'fixed-trace-rescore',request.get('rescore_sources',[]))
                if request.get('operation')=='fixtures':
                    source=request.get('static_source')
                    if source and sha(source)==request.get('static_source_sha256'):
                        checks['static-reference']=read(source).get('checks',{}).get('static-reference',{})
                    else:checks['static-reference']=dict(status='UNKNOWN',reason='No verified frozen static reference source.')
                result=dict(status='CHECKED',checks=checks)
        elif request.get('operation')=='unknown-derivative':
            from esrb.measurement.fixtures import _copy_first,_write
            from esrb.measurement.rules import analyze
            from esrb.measurement.spec import event_profile
            damaged=folder/'damaged';batch,manifest=_copy_first(Path(request['source_folder']),damaged)
            batch['start_qpos']=batch['start_qpos'][:-1]
            _write(damaged,batch,manifest)
            measured=analyze(damaged,profile=event_profile(measurement_profile(request['scene'])))
            from .execution import sha
            save(folder/'provenance.json',dict(source_episode=request['source_episode'],
                source_result_sha256=sha(Path(request['source_folder'])/'result.json'),
                program_sha256=request['program_sha256'],mutation='truncate final start_qpos row in first raw chunk',
                actual=measured['status'],expected='UNKNOWN'))
            result=dict(status='DERIVED',measurement_label=measured['status'],reference_label='UNKNOWN',
                        source_episode=request['source_episode'],measurement=measured)
        else:
            program=effective(request['program'],request['condition'])
            scene=request['scene']
            execute=analytic if scene in GROUPS['analytic'] else legacy if scene in GROUPS['legacy-physical'] else articulated
            result=execute(request,program)
        result.update(wall_s=time.monotonic()-started,pid=os.getpid())
    except Exception as error:
        result=dict(status='BLOCKED',error=f'{type(error).__name__}: {error}',
                    measurement_label='UNKNOWN',reference_label='UNKNOWN',wall_s=time.monotonic()-started,pid=os.getpid())
        (folder/'error.txt').write_text(traceback.format_exc())
    result.update(id=request['id'],scene=request['scene'],program_sha256=request.get('program_sha256'),
                  condition=request.get('condition'),model_calls=0,worker_terminal_schema='controlled-worker-terminal/1')
    import resource
    result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(folder/'result.json',result)


if __name__=='__main__':
    import sys
    main(sys.argv[1])

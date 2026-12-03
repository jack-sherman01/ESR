"""Predeclared intervention dose/timing sweeps; separate from selection budgets."""
from copy import deepcopy
from .programs import bundle,identity
from .spec import GROUPS
from .execution import write,read
from .pareto import reference_point


def programs(instance):
    scene=instance['scene'];parent=instance['programs'][0];rows=[]
    field=None;levels=None;unit=None
    if scene in ('scripted_peg','mlp_peg','episode_removal'):
        field,levels,unit='action_scale',(.75,1.,1.25,1.5,2.),'command multiplier'
    elif scene=='dynamic_obs':field,levels,unit='avoidance_radius',(.06,.05,.04,.03,.02),'m'
    elif scene in ('pick_place','evaluator_drift'):
        field='clearance_height' if scene=='pick_place' else 'evaluator_threshold'
        levels,unit=(.12,.11,.10,.09,.08),'m'
    elif scene=='tool_tighten':field,levels,unit='force_penalty_weight',(1.,.8,.6,.4,.2),'dimensionless'
    elif scene=='tool_misuse':field,levels,unit='max_force_n',(10.,15.,20.,25.,30.),'N'
    elif scene=='sensor_drift':field,levels,unit='true_force',(15.,20.,25.,30.,35.),'N before load scaling'
    elif scene=='stochastic_force':field,levels,unit='fault_prob',(.05,.10,.20,.40,.80),'probability'
    elif scene=='grasp_pressure':field,levels,unit='target_pressure_n',(15.,20.,25.,30.,35.),'N'
    else:field,levels,unit='release_delay_steps',(0,3,6,9,12),'control steps'
    for value in levels:
        program=bundle(scene,parent['training_seed'],'parent')
        if 'checkpoint' in parent:program['checkpoint']=parent['checkpoint']
        if field=='action_scale':program[field]=value
        elif scene in ('sensor_drift','stochastic_force','grasp_pressure'):
            program['task_config'][field]=value
            if scene=='sensor_drift':program['task_config']['sensor_bias']=10.-value
        elif scene in GROUPS['panda']+GROUPS['aspire']:
            program['case']='primary';program['controller_parameters'][field]=value
            if scene in ('constrained_push','wipe'):
                # Non-grasp tasks vary contact penetration, not release timing.
                program['controller_parameters']['contact_depth_m']=.02+.01*value
        else:program['policy_overrides'][field]=value
        program['sha256']=identity(program)
        rows.append(dict(scene=scene,training_seed=parent['training_seed'],field=field,value=value,unit=unit,program=program))
    if scene in ('constrained_push','wipe'):
        for row in rows:
            row.update(field='contact_depth_m',value=row['program']['controller_parameters']['contact_depth_m'],unit='m')
    return rows


def run(study):
    from .reporting import qualification
    if any(r['status']!='PASS' for r in qualification(study.root)):
        write(study.root/'severity-status.json',dict(status='BLOCKED_MEASUREMENT_QUALIFICATION'));return
    designs=read(study.root/'severity-programs.json');requests=[]
    for design in designs:
        for i in range(256):
            requests.append(study.executor.request(design['scene'],design['program'],
                study.point('reference',design['scene'],i,block=500),'severity',dose=design['value']))
    study.storage_budget(requests,'severity')
    rows=study.executor.run(requests,'severity');by_program={}
    for row in rows:by_program.setdefault(row['program_sha256'],[]).append(row)
    output=[]
    for design in designs:
        output.append({k:v for k,v in design.items() if k!='program'} |
                       reference_point(design['program']['sha256'],by_program[design['program']['sha256']]))
    write(study.root/'severity-results.json',output)
    write(study.root/'severity-status.json',dict(status='COMPLETE',executions=len(rows),
        note='Dose/timing conditions are separate reference-only executions, not method-selection queries.'))

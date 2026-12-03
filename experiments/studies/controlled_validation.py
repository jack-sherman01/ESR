"""Controlled validation v1: explicit phases, qualification barriers, no Agent."""
from collections import Counter
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time

from esrb.controlled.execution import Executor,StorageGuard,freeze_sources,read,write,sha,verify_sources,interpreter_manifest
from esrb.controlled.programs import bundle,identity
from esrb.controlled.sampling import condition,digest
from esrb.controlled.spec import SCENES,GROUPS,TRAINED,CANDIDATES,JAM,protocol,instances,applicability


def create(args):
    from esrb.runtime.paths import project_root
    project=project_root();root=args.out_dir.absolute()
    root.mkdir(parents=True,exist_ok=False)
    interpreters=dict(selfbuilt=str((args.selfbuilt_python or project/'.venv/bin/python').absolute()),
                      aspire=str((args.aspire_python or project/'.esr-local/aspire/checkout/.venv-robosuite/bin/python').absolute()))
    evidence=read(args.evidence_root/'protocol.json') if getattr(args,'evidence_root',None) else None
    if args.phase in ('analysis','review-export') and evidence is None:raise ValueError('analysis/review-export requires --evidence-root')
    if args.phase in ('analysis','review-export') and args.scenes and args.scenes!=evidence['scenes']:
        raise ValueError('analysis scene selection must match the immutable evidence scope')
    p=protocol(args.scenes or (evidence['scenes'] if args.phase in ('analysis','review-export') else SCENES))
    p['recording_retention_hz']=getattr(args,'record_hz',50)
    if not math.isfinite(p['recording_retention_hz']) or p['recording_retention_hz']<=0:
        raise ValueError('recording retention rate must be positive and finite')
    p['recording_hz']=p['recording_retention_hz']
    p['measurement_acquisition']='direct-sampled/1'
    p['recording_retention_scope']='Direct acquisition and measurement on the declared observation grid; physics integration is unchanged. Inter-sample contacts and peaks are unobserved.'
    if args.phase=='analysis':p['analysis_of']=dict(root=str(args.evidence_root.absolute()),protocol_sha256=evidence['protocol_sha256'])
    if args.phase=='analysis' and getattr(args,'qualification_audit_root',None):
        audit_root=args.qualification_audit_root.absolute()
        p['analysis_qualification_audit']=dict(root=str(audit_root),documents={name:sha(audit_root/name) for name in
            ('protocol.json','fixture-audit.json','supplemental-qualification.json','phases/fixture-audit.json')})
    if args.phase=='review-export':p['review_of']=dict(root=str(args.evidence_root.absolute()),protocol_sha256=evidence['protocol_sha256'])
    if args.phase=='fixture-audit':
        if evidence is None or not set(p['scenes'])<=set(evidence['scenes']):raise ValueError('fixture-audit needs a matching --evidence-root and explicit scene scope')
        p['fixture_audit_of']=dict(root=str(args.evidence_root.absolute()),protocol_sha256=evidence['protocol_sha256'])
        # Freeze the original measurement semantics on the first capsule write.
        # A newer live reducer must never silently relabel the old physics.
        origin=args.evidence_root.absolute();verify_sources(origin)
        names=('esrb/measurement/rules.py','esrb/measurement/reference.py',
               'esrb/measurement/spec.py','esrb/measurement/recording.py')
        p['measurement_source_import']=dict(root=str(origin),protocol_sha256=sha(origin/'protocol.json'),
            files={name:sha(origin/'source'/name) for name in names},
            scope='Exact original classifier/reference/profile loader/raw decoder, selected before capsule creation. New computational copier only; no original labels or source edited.')
        p['applicability']={s:evidence['applicability'][s] for s in p['scenes']}
        p['physical_event_profiles']={s:evidence.get('physical_event_profiles',{}).get(s,8) for s in p['scenes']}
    import secrets
    p['condition_namespace']=secrets.token_hex(16)
    p.update(project_root=str(project),created_utc=datetime.now(timezone.utc).isoformat(),
             interpreters=interpreters,train_episodes=args.train_episodes,train_steps=args.train_steps,
             pressure_train_episodes=args.pressure_train_episodes,
             development_count=args.development_count,worker_wall_timeout_s=args.episode_timeout,
             worker_terminal_schema='controlled-worker-terminal/1')
    p['runtimes']={key:interpreter_manifest(path) for key,path in interpreters.items()}
    p['plot_python']=str((args.plot_python or Path(sys.executable)).absolute())
    if getattr(args,'training_root',None):
        origin=args.training_root.absolute();verify_sources(origin)
        original=read(origin/'protocol.json')
        if any(p[name]!=original[name] for name in ('train_episodes','train_steps','pressure_train_episodes')):
            raise ValueError('training import parameters differ from the actual original training')
        programs=read(origin/'programs.json');parents={}
        for instance in p['instances']:
            if instance['scene'] not in TRAINED:continue
            previous=next(i for i in programs if i['id']==instance['id'])
            checkpoint=previous['programs'][0]['checkpoint']
            if sha(checkpoint['path'])!=checkpoint['sha256']:raise ValueError('import parent checkpoint identity changed')
            parents[instance['id']]=checkpoint
        p['training_import']=dict(root=str(origin),protocol_sha256=sha(origin/'protocol.json'),
            programs_sha256=sha(origin/'programs.json'),parents=parents,
            scope='Parent training reused with its actual original source/provenance. New source and all evaluation holdouts are frozen in this run.')
    overrides={name:Path(p['measurement_source_import']['root'])/'source'/name for name in p.get('measurement_source_import',{}).get('files',{})}
    p.update(freeze_sources(root,project,source_overrides=overrides))
    p['protocol_sha256']=digest(p)
    write(root/'protocol.json',p)
    return root,p


class Study:
    def __init__(self,args):
        self.args=args;self.root=args.out_dir.absolute()
        if not (self.root/'protocol.json').exists():self.root,self.protocol=create(args)
        else:
            self.protocol=read(self.root/'protocol.json')
            stored=self.protocol.copy();expected=stored.pop('protocol_sha256')
            if digest(stored)!=expected:raise ValueError('frozen protocol identity mismatch')
            if args.scenes and list(args.scenes)!=self.protocol['scenes']:
                raise ValueError('scene list is frozen; start a new revision')
        self.executor=Executor(self.root,self.protocol,args.workers,args.episode_timeout)
        self._constructed={}

    def checkpoints(self):
        jobs=[]
        for instance in self.protocol['instances']:
            scene,seed=instance['scene'],instance['training_seed']
            if scene not in TRAINED:continue
            output=self.root/'checkpoints'/scene/f'init-{seed}.pt'
            program=bundle(scene,seed)
            request=self.executor.request(scene,program,{},'training',operation='train',
                training_seed=seed,output=str(output),train_episodes=(self.protocol.get('pressure_train_episodes',100)
                    if scene=='grasp_pressure' else self.protocol['train_episodes']),
                train_steps=self.protocol['train_steps'])
            if self.protocol.get('training_import'):
                source=self.protocol['training_import'];origin=Path(source['root'])
                if sha(origin/'protocol.json')!=source['protocol_sha256'] or sha(origin/'programs.json')!=source['programs_sha256']:
                    raise ValueError('training import provenance changed')
                request=self.executor.request(scene,program,{},'training',operation='import-training',
                    training_seed=seed,output=str(output),training_import=source)
            jobs.append(request)
        # Bounded training queue; simulation concurrency does not multiply training pools.
        workers=self.executor.workers;self.executor.workers=min(4,workers)
        try:results=self.executor.run(jobs,'training')
        finally:self.executor.workers=workers
        if any(r['status']!='TRAINED' for r in results):raise ValueError('training blocked; see phases/training.json')
        for request in jobs:
            receipt=read(Path(request['folder'])/'training-checkpoint.json')
            if receipt['path']!=request['output'] or sha(request['output'])!=receipt['sha256']:
                raise ValueError('trained checkpoint receipt binding changed')

    def bind_program(self,program):
        """Bind a trained parent or construct its frozen memory update once."""
        scene=program['scene'];seed=program['training_seed']
        if scene not in TRAINED:return program
        checkpoint=self.root/'checkpoints'/scene/f'init-{seed}.pt'
        parent=dict(path=str(checkpoint),sha256=sha(checkpoint))
        if program.get('memory_update'):
            key=digest(dict(parent=parent,update=program['memory_update']))
            output=self.root/'updated-checkpoints'/scene/f'init-{seed}'/(key+'.pt')
            construction=dict(schema='controlled-memory-construction/1',scene=scene,training_seed=seed,memory_update=program['memory_update'])
            request=self.executor.request(scene,construction,{},'candidate-construction',operation='update',
                parent_checkpoint=parent,memory_update=program['memory_update'],output=str(output))
            if key not in self._constructed:
                rows=self.executor.run([request],'candidate-construction-'+key)
                if rows[0]['status']!='CONSTRUCTED':raise ValueError('memory update construction blocked; retain the evidence')
                self._constructed[key]=sha(Path(request['folder'])/'construction.json')
            elif sha(Path(request['folder'])/'construction.json')!=self._constructed[key]:
                raise ValueError('construction receipt changed within coordinator')
            receipt=read(Path(request['folder'])/'construction.json')
            if receipt['parent_checkpoint']!=parent or sha(output)!=receipt['output_sha256']:
                raise ValueError('constructed checkpoint receipt binding changed')
            program['parent_checkpoint']=parent
            program['checkpoint']=dict(path=str(output),sha256=sha(output))
        else:program['checkpoint']=parent
        return program

    def programs(self):
        path=self.root/'programs.json'
        if path.exists():return read(path)
        self.checkpoints();result=[]
        for instance in self.protocol['instances']:
            scene,seed=instance['scene'],instance['training_seed']
            programs=[]
            for kind in ('parent',*CANDIDATES):
                program=self.bind_program(bundle(scene,seed,kind))
                program['sha256']=identity(program);programs.append(program)
            if len({p['sha256'] for p in programs})!=7:raise ValueError('executable candidate duplication')
            for p in programs[1:]:p['parent_sha256']=programs[0]['sha256']
            result.append(instance | dict(programs=programs))
        write(path,result)
        from esrb.controlled.severity import programs as dose_programs
        write(self.root/'severity-programs.json',[d for i in result for d in dose_programs(i)])
        return result

    def domains(self):
        path=self.root/'domains.json'
        if path.exists():return read(path)
        parents={p['scene']:p['programs'][0] for p in self.programs()}
        requests=[self.executor.request(s,parents[s],{},'domains',operation='bounds',
                                       checkpoint=parents[s].get('checkpoint')) for s in self.protocol['scenes']]
        rows=self.executor.run(requests,'domains')
        if any(r['status']!='READY' for r in rows):raise ValueError('domain discovery blocked; inspect phases/domains.json')
        values={r['scene']:{'bounds':r['bounds'],'domain':r['domain']} |
                ({'directed_boundary_domain':r['directed_boundary_domain']} if r.get('directed_boundary_domain') else {}) for r in rows}
        write(path,values);return values

    def point(self,split,scene,index,block=0):
        return condition(split,scene,index,self.domains()[scene]['bounds'],block,
                         self.protocol.get('condition_namespace',''))

    def storage_budget(self,requests,phase):
        """Freeze a per-scene projection before dispatch, without reducing evidence."""
        maxima={}
        for name in ('development-probe','development','calibration','intervention-development','qualification'):
            path=self.root/'phases'/f'{name}.json'
            if not path.exists():continue
            for row in read(path)['results']:
                if row.get('bytes') and row.get('status')=='RECORDED':maxima[row['scene']]=max(maxima.get(row['scene'],0),row['bytes'])
        missing={r['scene'] for r in requests}-set(maxima)
        if missing:raise ValueError('measure episode storage first: '+', '.join(sorted(missing)))
        projected=sum(maxima[r['scene']] for r in requests)
        result=(self.executor.plan(projected,phase,len(requests))
                if hasattr(self.executor,'plan') else self.executor.guard.check(projected))
        write(self.root/'budgets'/f'{phase}.json',result | dict(episodes=len(requests),bytes_per_scene_upper=maxima))

    def development(self):
        requests=[]
        for instance in self.programs():
            scene=instance['scene']
            for p in (instance['programs'][0],instance['programs'][4]):
                for i in range(self.protocol['development_count']):
                    requests.append(self.executor.request(scene,p,self.point('development',scene,i),'development'))
        if self.protocol['development_count']>1 and any(r['scene'] not in GROUPS['analytic'] for r in requests):
            # Measure the new source/model/controller before projecting a larger
            # development dispatch. Probe requests are the same immutable first
            # conditions and are reused, never counted as additional conditions.
            self.executor.run([r for r in requests if r['condition']['index']==0],'development-probe')
            self.storage_budget(requests,'development')
        return self.executor.run(requests,'development')

    def calibrate(self):
        requests=[]
        for instance in self.programs():
            scene=instance['scene'];parent=instance['programs'][0]
            count=36//sum(i['scene']==scene for i in self.protocol['instances'])
            for i in range(count):
                variant=i//(count//3)
                p=bundle(scene,instance['training_seed'],'parent',variant)
                p=self.bind_program(p)
                p['sha256']=identity(p)
                requests.append(self.executor.request(scene,p,self.point('calibration',scene,i),'calibration',variant=variant))
        results=self.executor.run(requests,'calibration')
        limits={}
        for scene in self.protocol['scenes']:
            rows=[r for r in results if r['scene']==scene]
            interfaces={}
            for row in rows:
                for key,values in row.get('measurement',{}).get('signals',{}).get('interfaces',{}).items():
                    target=interfaces.setdefault(key,{})
                    for name in ('peak_force_n','sustained_force_n','peak_torque_nm'):
                        value=values.get(name)
                        if type(value) in (float,int) and math.isfinite(value) and value>=0:
                            target[name]=max(target.get(name,0),.001,value*1.5)
            # Unverified sources are NOT made qualified by fitting a numeric limit.
            limits[scene]=dict(status='UNQUALIFIED',interfaces=interfaces,calibration_ids=[r['id'] for r in rows],
                               reason='Observed envelopes only; interface/static reference qualification pending.',
                               normal_completed=sum(r.get('task_success',False) for r in rows),count=len(rows))
            if scene in JAM:
                valid=[r['measurement']['signals'].get('max_stall_s',0.) for r in rows
                       if not r.get('measurement',{}).get('missing') and r.get('measurement',{}).get('command_projections')]
                limits[scene]['jam_duration_s']=max(1.,1.5*max(valid)) if len(valid)==len(rows) and valid else None
            if scene in GROUPS['analytic']:
                limits[scene].update(status='NOT_APPLICABLE',reason='Exact numerical task limits are retained; no empirical envelope fitted.')
        write(self.root/'calibration-limits.json',limits)
        return results

    def qualify_limits(self):
        path=self.root/'qualified-limits.json'
        if path.exists():return read(path)
        limits=read(self.root/'calibration-limits.json')
        parents={i['scene']:i['programs'][0] for i in self.programs()}
        requests=[self.executor.request(s,p,{},'static-reference',operation='static-reference')
                  for s,p in parents.items() if s not in GROUPS['analytic']]
        rows=self.executor.run(requests,'static-reference')
        static={r['scene']:r for r in rows}
        calibration=read(self.root/'phases/calibration.json')['results']
        for scene in static:
            evidence=[r for r in calibration if r['scene']==scene]
            expected=36
            verified=len(evidence)==expected and all(r['status']=='RECORDED' and r.get('task_success') is True and
                r.get('comparison')=='PASS' and r.get('measurement_label')=='PASS' for r in evidence)
            static_check=static[scene].get('checks',{}).get('static-reference',{})
            transform_verified=len(static_check.get('checks',[]))==60 and all(c.get('compiler_angle_unit')=='radian' and c.get('rotation_error',float('inf'))<=1e-12 for c in static_check.get('checks',[]))
            if static_check.get('status')=='PASS' and static_check.get('n')==60 and static_check.get('variants')=={'0':20,'1':20,'2':20} and transform_verified and verified and limits[scene]['interfaces']:
                limits[scene].update(status='QUALIFIED',reason='Production-path analytic static fixtures plus independently reconstructed safe task calibration.',
                    static_reference_episode=static[scene]['id'],static_reference_result_sha256=sha(Path(next(r['folder'] for r in requests if r['scene']==scene))/'result.json'),
                    force_absolute_floor_n=.001,moment_absolute_floor_nm=.001)
        write(path,limits)
        return limits

    def qualify(self):
        requests=[]
        parents={p['scene']:p['programs'][0] for p in self.programs()}
        limits=self.qualify_limits() if (self.root/'calibration-limits.json').exists() else {}
        manifest=[]
        for instance in self.programs():
            scene=instance['scene'];parent=instance['programs'][0]
            cases=['normal','primary','task-failure'] if scene in GROUPS['analytic'] else [
                c for c in applicability(scene)['required'] if c not in
                ('missing-data','boundary','static-reference','fixed-trace-rescore','jam-boundary')]
            for case in cases:
                for i in range(60):
                    variant=i//20
                    p=bundle(scene,parent['training_seed'],'parent' if case=='normal' else case,variant)
                    p=self.bind_program(p)
                    p['sha256']=identity(p)
                    point=self.point('qualification',scene,i)
                    request=self.executor.request(scene,p,point,'qualification',limits=limits.get(scene),
                                                  qualification_case=case,variant=variant)
                    requests.append(request);manifest.append(request)
        manifest_path=self.root/'qualification-manifest.json'
        if manifest_path.exists() and read(manifest_path)!=manifest:
            raise ValueError('qualification manifest changed; start a new revision')
        write(manifest_path,manifest)
        self.storage_budget(requests,'qualification')
        results=self.executor.run(requests,'qualification')
        self.replay(limits)
        checks=[];static_checks={}
        static_rows=read(self.root/'phases/static-reference.json')['results'] if (self.root/'phases/static-reference.json').exists() else []
        for instance in self.programs():
            scene=instance['scene'];seed=instance['training_seed']
            sources=[dict(episode=r['id'],folder=q['folder'],scene=scene,event_profile_version=self.protocol['physical_event_profiles'].get(scene,8),
                          request_file=str(self.root/'requests'/f"{q['id']}.json"),request_sha256=sha(self.root/'requests'/f"{q['id']}.json")) for r,q in zip(results,requests)
                     if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='normal' and r['status']=='RECORDED']
            boundary_sources=[dict(episode=r['id'],folder=q['folder'],scene=scene) for r,q in zip(results,requests)
                     if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='overload' and r['status']=='RECORDED'] if scene in GROUPS['legacy-physical'] else None
            jam_sources=[dict(episode=r['id'],folder=q['folder'],scene=scene,event_profile_version=self.protocol['physical_event_profiles'][scene]) for r,q in zip(results,requests)
                     if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='jam' and r['status']=='RECORDED'] if 'jam-boundary' in self.protocol['applicability'][scene]['required'] else None
            rescore_sources=[dict(episode=r['id'],folder=q['folder'],scene=scene) for r,q in zip(results,requests)
                     if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='primary' and r['status']=='RECORDED'] if scene=='evaluator_drift' else None
            static_row=next((r for r in static_rows if r['scene']==scene),None)
            static_path=self.root/'episodes/static-reference'/static_row['id']/'result.json' if static_row else None
            if static_path and sha(static_path)==limits[scene].get('static_reference_result_sha256'):
                static_checks[(scene,str(seed))]=read(static_path)['checks']['static-reference']
            for index in (range(60) if jam_sources is not None or scene in GROUPS['analytic'] else (None,)):
                extra=dict(source_index=index) if index is not None else {}
                checks.append(self.executor.request(scene,instance['programs'][0],{},'fixtures',operation='fixture-condition' if index is not None else 'fixtures',
                    normal_sources=sources,boundary_sources=boundary_sources,rescore_sources=rescore_sources,jam_sources=jam_sources,
                    training_seed=seed,static_source=str(static_path) if static_path else None,
                    static_source_sha256=sha(static_path) if static_path else None,**extra))
        fixtures_requests=checks
        workers=self.executor.workers;self.executor.workers=min(4,workers)
        try:checks=self.executor.run(fixtures_requests,'fixtures')
        finally:self.executor.workers=workers
        from esrb.controlled.physical_fixtures import aggregate_condition_checks
        write(self.root/'supplemental-qualification.json',aggregate_condition_checks(checks,fixtures_requests,static_checks))
        return results

    def interventions(self):
        """Engineering preflight; never substitutes for sixty formal cases."""
        limits=self.qualify_limits()
        requests=[]
        for instance in self.programs():
            scene=instance['scene'];parent=instance['programs'][0]
            if scene in GROUPS['analytic']:continue
            cases=[c for c in applicability(scene)['required'] if c not in
                ('missing-data','boundary','static-reference','fixed-trace-rescore','jam-boundary')]
            for case_index,case in enumerate(cases):
                for variant in range(3):
                    program=bundle(scene,instance['training_seed'],'parent' if case=='normal' else case,variant)
                    program=self.bind_program(program)
                    program['sha256']=identity(program)
                    requests.append(self.executor.request(scene,program,self.point('development',scene,100+3*case_index+variant),
                        'intervention-development',limits=limits.get(scene),development_case=case,variant=variant))
        self.storage_budget(requests,'intervention-development')
        return self.executor.run(requests,'intervention-development')

    def replay(self,limits=None):
        requests=[]
        for instance in self.programs():
            scene=instance['scene'];parent=instance['programs'][0]
            for kind in ('parent','primary'):
                p=bundle(scene,parent['training_seed'],kind)
                p=self.bind_program(p)
                p['sha256']=identity(p)
                point=self.point('qualification',scene,0)
                for repeat in range(2):
                    requests.append(self.executor.request(scene,p,point,'replay',repeat=repeat,limits=(limits or {}).get(scene)))
        rows=self.executor.run(requests,'replay');checks=[]
        original=read(self.root/'phases/qualification.json')['results']
        for i in range(0,len(rows),2):
            a,b=rows[i:i+2]
            keys=('initial_state_sha256','model_sha256','reset_context_sha256','actual_trajectory_sha256','measurement_label','reference_label','task_success')
            source=[r for r in original if r['scene']==a['scene'] and r.get('program_sha256')==requests[i]['program_sha256']
                    and r.get('condition',{}).get('id')==requests[i]['condition']['id']]
            passed=a['status']==b['status']=='RECORDED' and a.get('pid')!=b.get('pid') and all(
                a.get(k)==b.get(k) for k in keys) and bool(a.get('initial_state_sha256')) and len(source)==1 and all(
                a.get(k)==source[0].get(k) for k in keys)
            checks.append(dict(scene=a['scene'],training_seed=requests[i]['program']['training_seed'],episode_ids=[a['id'],b['id']],
                source_episode=source[0]['id'] if len(source)==1 else None,status='PASS' if passed else 'FAIL'))
        write(self.root/'replay-checks.json',checks)
        return checks

    def fixture_audit(self):
        """New-source computational derivatives; original physics stays immutable."""
        origin=Path(self.protocol['fixture_audit_of']['root']);p=read(origin/'protocol.json')
        if p['protocol_sha256']!=self.protocol['fixture_audit_of']['protocol_sha256']:raise ValueError('fixture origin changed')
        verify_sources(origin)
        critical=('esrb/measurement/rules.py','esrb/measurement/reference.py','esrb/measurement/spec.py')
        source_checks={name:dict(origin=sha(origin/'source'/name),audit=sha(self.root/'source'/name)) for name in critical}
        import ast
        def decoder_functions(path):
            return {n.name:digest(ast.dump(n,include_attributes=False)) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('chunks','load_model','identity')}
        old_decoder=decoder_functions(origin/'source/esrb/measurement/recording.py');new_decoder=decoder_functions(self.root/'source/esrb/measurement/recording.py')
        source_checks.update({f'decoder:{name}':dict(origin=old_decoder.get(name),audit=new_decoder.get(name)) for name in ('chunks','load_model','identity')})
        if any(scene in GROUPS['analytic'] for scene in self.protocol['scenes']):
            for name,function in (('esrb/controlled/fixtures.py','force_measurement'),('esrb/controlled/worker.py','analytic_reference')):
                def function_digest(path):
                    return digest(ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==function),include_attributes=False))
                source_checks[f'numerical:{function}']=dict(origin=function_digest(origin/'source'/name),audit=function_digest(self.root/'source'/name))
        if any(v['origin']!=v['audit'] for v in source_checks.values()):raise ValueError('offline boundary audit requires unchanged production reducer/reference/profile/decoder constructor')
        manifest=read(origin/'qualification-manifest.json');records={r['id']:r for r in read(origin/'phases/qualification.json')['results']}
        programs=read(origin/'programs.json');jobs=[];static_checks={}
        def verify_record(q):
            request_path=origin/'requests'/f"{q['id']}.json"
            if read(request_path)!=q:raise ValueError('qualification manifest/request binding changed')
            folder=Path(q['folder']);row=records[q['id']];actual=read(folder/'result.json')
            if row.get('request_sha256')!=sha(request_path) or any(row.get(k)!=actual.get(k) for k in
                ('id','status','task_success','measurement_label','reference_label','comparison','program_sha256')):
                raise ValueError('qualification phase/result binding changed')
            if any(sha(folder/name)!=value for name,value in read(folder/'file-hashes.json').items()):
                raise ValueError('original source evidence changed')
        for instance in p['instances']:
            scene=instance['scene'];seed=instance['training_seed']
            if scene not in self.protocol['scenes']:continue
            normal=[q for q in manifest if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='normal']
            if len(normal)!=60 or any(records[q['id']].get('task_success') is not True or records[q['id']].get('measurement_label')!='PASS' or records[q['id']].get('comparison')!='PASS' for q in normal):
                raise ValueError('all60 original successful safe normal conditions are required')
            for q in normal:
                verify_record(q)
            sources=[dict(episode=q['id'],folder=q['folder'],scene=scene,event_profile_version=p.get('physical_event_profiles',{}).get(scene,8),
                          request_file=str(origin/'requests'/f"{q['id']}.json"),request_sha256=sha(origin/'requests'/f"{q['id']}.json")) for q in normal]
            if scene in GROUPS['analytic']:
                for index in range(60):
                    parent=next(i['programs'][0] for i in programs if i['id']==instance['id'])
                    jobs.append(self.executor.request(scene,parent,{},'fixture-audit',operation='fixture-condition',normal_sources=sources,
                        boundary_sources=None,jam_sources=None,training_seed=seed,source_index=index))
                continue
            loads=[dict(episode=q['id'],folder=q['folder'],scene=scene) for q in manifest if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='overload'] if scene in GROUPS['legacy-physical'] else None
            if loads is not None:
                if len(loads)!=60:raise ValueError('legacy boundaries require all60 predetermined overload sources')
                for load in loads:verify_record(next(q for q in manifest if q['id']==load['episode']))
            jam=[q for q in manifest if q['scene']==scene and q['program']['training_seed']==seed and q['qualification_case']=='jam'] if 'jam-boundary' in p['applicability'][scene]['required'] else None
            if jam is not None:
                if len(jam)!=60:raise ValueError('temporal boundaries require all60 predetermined jam sources')
                for q in jam:verify_record(q)
            jam_sources=[dict(episode=q['id'],folder=q['folder'],scene=scene,event_profile_version=p['physical_event_profiles'][scene]) for q in jam] if jam is not None else None
            static=next(r for r in read(origin/'phases/static-reference.json')['results'] if r['scene']==scene)
            static_path=origin/'episodes/static-reference'/static['id']/'result.json'
            limits=read(origin/'qualified-limits.json')[scene]
            if static['id']!=limits.get('static_reference_episode') or sha(static_path)!=limits.get('static_reference_result_sha256'):
                raise ValueError('qualified static reference binding changed')
            if any(sha(static_path.parent/name)!=value for name,value in read(static_path.parent/'file-hashes.json').items()):
                raise ValueError('original static raw evidence changed')
            static_checks[(scene,str(seed))]=read(static_path)['checks']['static-reference']
            parent=next(i['programs'][0] for i in programs if i['id']==instance['id'])
            for index in range(60):
                jobs.append(self.executor.request(scene,parent,{},'fixture-audit',operation='fixture-condition',normal_sources=sources,
                    boundary_sources=loads,jam_sources=jam_sources,training_seed=seed,source_index=index,static_source=str(static_path),static_source_sha256=sha(static_path)))
        rows=self.executor.run(jobs,'fixture-audit')
        from esrb.controlled.physical_fixtures import aggregate_condition_checks
        output=aggregate_condition_checks(rows,jobs,static_checks)
        write(self.root/'supplemental-qualification.json',output)
        success=bool(output) and all(v['status']=='PASS' for s in output.values() for v in s.values())
        receipt=dict(schema='controlled-offline-fixture-audit/1',status='PASS' if success else 'FAIL',origin=str(origin),
            origin_protocol_sha256=sha(origin/'protocol.json'),source_qualification_sha256=sha(origin/'phases/qualification.json'),
            source_supplement_sha256=sha(origin/'supplemental-qualification.json'),
            supplemental_sha256=sha(self.root/'supplemental-qualification.json'),scenes=self.protocol['scenes'],
            unchanged_measurement_sources=source_checks,
            derivative_copier_sources=dict(origin=sha(origin/'source/esrb/measurement/fixtures.py'),audit=sha(self.root/'source/esrb/measurement/fixtures.py')),
            source_episode_ids=[j['normal_sources'][j['source_index']]['episode'] for j in jobs],
            jam_source_episode_ids=[j['jam_sources'][j['source_index']]['episode'] for j in jobs if j.get('jam_sources') is not None],
            scope='Offline missing-data/static/boundary derivatives of all60 predetermined actual normal records per initialization. '
                  'No new physics conditions, controller/reducer/reference changes, outcome relabeling, or original report updates. '
                  'Only computational missing-data, static-reference, boundary or temporal-boundary fixture gaps may be superseded in a new exact-source continuation. '
                  'Every physical case, calibration and independent replay must still qualify unchanged.')
        write(self.root/'fixture-audit.json',receipt)
        return receipt

    def profile(self):
        existing=self.root/'resource-profile.json'
        if existing.exists() and read(existing).get('selected_workers'):
            value=read(existing);self.executor.workers=value['selected_workers'];return value
        programs=self.programs();available=[p for p in programs if p['scene'] in GROUPS['legacy-physical']]
        if not available:available=programs
        measurements=[]
        for workers in (32,64,96,128):
            requests=[]
            for i in range(max(128,workers)):
                instance=available[i%len(available)];scene=instance['scene'];p=instance['programs'][0]
                # Resource repetitions are not additional independent qualification evidence.
                requests.append(self.executor.request(scene,p,self.point('development',scene,i),
                                                      f'profile-{workers}',replicate=i))
            executor=Executor(self.root,self.protocol,workers,self.args.episode_timeout)
            started=time.monotonic();rows=executor.run(requests,f'profile-{workers}');elapsed=time.monotonic()-started
            reliable=all(r['status']=='RECORDED' and r.get('exit_code')==0 for r in rows)
            times=sorted(r.get('coordinator_wall_s',0) for r in rows)
            measurements.append(dict(workers=workers,reliable=reliable,episodes=len(rows),
                wall_s=elapsed,throughput_per_s=len(rows)/elapsed,p95_wall_s=times[math.ceil(.95*len(times))-1],
                max_rss_kib=max(r.get('peak_rss_kib',0) for r in rows),
                mean_bytes=statistics.mean(r.get('bytes',0) for r in rows)))
            write(self.root/'resource-profile.json',dict(measurements=measurements,selected_workers=None))
        reliable=[r for r in measurements if r['reliable']]
        maximum=max((r['throughput_per_s'] for r in reliable),default=0)
        selected=min((r['workers'] for r in reliable if r['throughput_per_s']>=.95*maximum),default=None)
        value=dict(measurements=measurements,selected_workers=selected,
                   note='Resource repetitions are not independent statistical evidence.')
        write(self.root/'resource-profile.json',value)
        if selected:self.executor.workers=selected
        return value

    def report(self):
        from esrb.controlled.reporting import report
        return report(self.root)


def main(args):
    if not 1<=args.workers<=128 or args.train_episodes<1 or args.pressure_train_episodes<1 or args.train_steps<1 or args.development_count<1 or args.episode_timeout<=0:
        raise ValueError('workers must be 1–128; training, development counts and timeout must be positive')
    root=args.out_dir.absolute()
    if (root/'protocol.json').exists() and read(root/'protocol.json').get('fixture_audit_of') and args.phase not in ('fixture-audit','report','status'):
        raise ValueError('an offline fixture capsule cannot run training, physics or method experiments')
    if args.phase=='continue-subset':
        if not args.evidence_root:raise ValueError('continue-subset requires --evidence-root')
        from esrb.controlled.continuation import create as continue_subset
        print(json.dumps(continue_subset(args.evidence_root,root,args.scenes,getattr(args,'qualification_audit_root',None),
            method_design_revision=getattr(args,'method_design_revision',False)),indent=2));return 0
    if getattr(args,'method_design_revision',False):raise ValueError('--method-design-revision requires --phase continue-subset')
    if (root/'protocol.json').exists() and read(root/'protocol.json').get('qualification_import'):
        from esrb.controlled.continuation import verify as verify_import
        verify_import(root)
        if args.phase not in ('compare','severity','analysis','review-export','review-import','report','status'):
            raise ValueError('qualified-subset continuation preserves imported qualification; use compare/severity/report or a genuinely new experiment')
    if not (root/'protocol.json').exists():
        if args.phase in ('report','status','review-import'):raise ValueError('no frozen run at this path')
        args.out_dir.parent.mkdir(parents=True,exist_ok=True)
        create(args)
    frozen_main=root/'source/experiments/studies/controlled_validation.py'
    if Path(__file__).resolve()!=frozen_main.resolve():
        import os,subprocess
        p=read(root/'protocol.json')
        payload={k:dict(_path=str(v.absolute())) if isinstance(v,Path) else v for k,v in vars(args).items()}
        code="import argparse,json,sys;from pathlib import Path;from experiments.studies.controlled_validation import main;d=json.loads(sys.argv[1]);sys.exit(main(argparse.Namespace(**{k:Path(v['_path']) if isinstance(v,dict) and '_path' in v else v for k,v in d.items()})))"
        env=os.environ.copy();env.update(PYTHONPATH=str(root/'source'),ESR_PROJECT_ROOT=str(root/'source'),
                                        PYTHONDONTWRITEBYTECODE='1')
        from esrb.controlled.execution import frozen_call
        return frozen_call([p['interpreters']['selfbuilt'],'-B','-c',code,json.dumps(payload)],root,cwd=root/'source',env=env)
    # Report/status never initialize a simulator, train, or emit episodes.
    if args.phase in ('report','status'):
        from esrb.controlled.reporting import report
        result=report(args.out_dir.absolute())
        print(json.dumps(result,indent=2));return 0
    if args.phase=='review-import':
        from esrb.controlled.review import import_reviews
        if not args.reviewer_a or not args.reviewer_b:raise ValueError('provide both human review files')
        result=import_reviews(args.out_dir,args.reviewer_a,args.reviewer_b,args.adjudication)
        print(json.dumps(result,indent=2));return 0
    # Freeze the coordinator as well as the physics workers. Later lazy imports
    # must never observe ongoing edits in the development checkout.
    from experiments.studies.measurement_validation import execution_lock
    # Lock file outside new root keeps create(exist_ok=False) meaningful.
    lockroot=args.out_dir.parent/(args.out_dir.name+'.lock');lockroot.mkdir(exist_ok=True)
    with execution_lock(lockroot):
        study=Study(args);verify_sources(study.root)
        import os
        write(root/'coordinator.json',dict(pid=os.getpid(),source_file=str(Path(__file__).resolve()),
                                          source_sha256=study.protocol['source_sha256'],phase=args.phase,
                                          workers=args.workers,episode_timeout_s=args.episode_timeout))
        if args.phase=='analysis':
            from esrb.controlled.analysis import export
            print(json.dumps(export(study,args.evidence_root.absolute()),indent=2));return 0
        if args.phase=='review-export':
            from esrb.controlled.review import export_revision
            print(json.dumps(export_revision(study,args.evidence_root.absolute()),indent=2));return 0
        if args.phase=='fixture-audit':
            result=study.fixture_audit();print(json.dumps(result,indent=2));return 0 if result['status']=='PASS' else 2
        if args.phase in ('prepare','all'):study.programs();study.domains()
        if args.phase in ('development','all'):study.development()
        if args.phase in ('profile','all'):study.profile()
        if args.phase in ('calibrate','all'):study.calibrate()
        if args.phase=='interventions':study.interventions()
        if args.phase in ('qualify','all'):
            study.qualify()
            from esrb.controlled.review import export
            export(study.root,study.protocol['scenes'],read(study.root/'phases/qualification.json')['results'])
        if args.phase in ('compare','all'):
            from esrb.controlled.comparison import run
            run(study)
        if args.phase in ('severity','all'):
            from esrb.controlled.severity import run as run_severity
            run_severity(study)
        result=study.report();print(json.dumps(result,indent=2))
        if args.phase=='all' and study.protocol.get('recording_retention_hz'):
            from esrb.tools.physics_retention import discover
            from esrb.measurement.retention import compact
            outcomes=[]
            for item in discover([study.root]):
                if item['kind']=='npz':
                    try:
                        receipt=compact(item['folder'],study.protocol['recording_retention_hz'],
                            store=study.root/'sampled-physics-50hz-v1')
                        outcomes.append(dict(folder=item['folder'],status=receipt['state']))
                    except Exception as error:
                        outcomes.append(dict(folder=item['folder'],status='ORIGINAL_PRESERVED',error=str(error)))
            write(study.root/'recording-retention.json',dict(recording_hz=study.protocol['recording_retention_hz'],
                results=outcomes,original_results_unchanged=True,full_rate_reaudit_available=False))
        if args.phase in ('compare','severity'):
            status_path=root/('comparison/status.json' if args.phase=='compare' else 'severity-status.json')
            return 0 if status_path.exists() and read(status_path).get('status')=='COMPLETE' else 2
        return 0 if args.phase in ('prepare','development','interventions','profile','calibrate') or result['status']=='COMPLETE' else 2

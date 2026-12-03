"""Qualified continuations and explicit method-only coordinator revisions."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import secrets
import shutil

from .execution import read,write,sha,verify_sources
from .sampling import digest
from .reporting import qualification
from .spec import GROUPS


def method_source_overrides(origin,destination):
    """Change method scheduling/mechanics, retaining executable workers."""
    import ast
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    original=Path(origin)/'source';live=Path(__file__).parent
    path=original/'esrb/controlled/sampling.py';text=path.read_text()
    old=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='schedule')
    current=(live/'sampling.py').read_text()
    new=next(n for n in ast.parse(current).body if isinstance(n,ast.FunctionDef) and n.name=='schedule')
    lines=text.splitlines(keepends=True);lines[old.lineno-1:old.end_lineno]=current.splitlines(keepends=True)[new.lineno-1:new.end_lineno]
    updated=''.join(lines)
    def other_functions(value):
        tree=ast.parse(value);tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!='schedule']
        return ast.dump(tree,include_attributes=False)
    if other_functions(text)!=other_functions(updated):raise ValueError('method revision changed worker sampling functions')
    sampling=destination/'method-sampling.py';sampling.write_text(updated)
    # This is coordinator code, never imported by physics workers. Use the
    # audited conservative query reader, no-success-loss efficiency predicate,
    # complete admission/storage accounting and optional-phase guards together.
    comparison=destination/'method-comparison.py';comparison.write_bytes((live/'comparison.py').read_bytes())
    reporting=destination/'method-reporting.py';reporting.write_bytes((live/'reporting.py').read_bytes())
    # A method-only revision may target a capsule predating shared metric helpers.
    # Freeze the same frontier body inside this already-declared analysis file,
    # rather than introducing an unbound dependency into the original worker source.
    import inspect
    from esrb.metrics.pareto import observed_frontier
    text=(live/'pareto.py').read_text()
    old=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='frontier')
    lines=text.splitlines(keepends=True)
    lines[old.lineno-1:old.end_lineno]=inspect.getsource(observed_frontier).replace(
        'def observed_frontier(', 'def frontier(', 1).splitlines(keepends=True)
    pareto=destination/'method-pareto.py';pareto.write_text(''.join(lines))
    text=(original/'esrb/controlled/admission.py').read_text()
    current=(live/'admission.py').read_text();lines=text.splitlines(keepends=True)
    nodes={n.name:n for n in ast.parse(current).body if isinstance(n,ast.FunctionDef)}
    old=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='qualify')
    node=nodes['qualify'];lines[old.lineno-1:old.end_lineno]=current.splitlines(keepends=True)[node.lineno-1:node.end_lineno]
    updated=''.join(lines)
    if not any(isinstance(n,ast.FunctionDef) and n.name=='audit_transition' for n in ast.parse(updated).body):
        node=nodes['audit_transition'];updated+='\n\n'+''.join(current.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
    else:
        lines=updated.splitlines(keepends=True);old=next(n for n in ast.parse(updated).body if isinstance(n,ast.FunctionDef) and n.name=='audit_transition');node=nodes['audit_transition']
        lines[old.lineno-1:old.end_lineno]=current.splitlines(keepends=True)[node.lineno-1:node.end_lineno];updated=''.join(lines)
    def other_admission(value):
        tree=ast.parse(value);tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in ('qualify','audit_transition')]
        return ast.dump(tree,include_attributes=False)
    if other_admission(text)!=other_admission(updated):raise ValueError('method revision changed the actual UNKNOWN reader or other admission functions')
    admission=destination/'method-admission.py';admission.write_text(updated)
    return {'esrb/controlled/sampling.py':sampling,'esrb/controlled/comparison.py':comparison,
            'esrb/controlled/admission.py':admission,'esrb/controlled/reporting.py':reporting,'esrb/controlled/pareto.py':pareto}


def verify(root):
    root=Path(root);p=read(root/'protocol.json');binding=p.get('qualification_import')
    if not binding:return
    manifest=root/'qualification-import.json'
    if sha(manifest)!=binding['manifest_sha256']:raise ValueError('qualification import manifest changed')
    receipt=read(manifest);origin=Path(receipt['origin'])
    if sha(origin/'protocol.json')!=receipt['origin_protocol_sha256']:raise ValueError('qualification origin changed')
    for name,value in receipt['origin_documents'].items():
        if sha(origin/name)!=value:raise ValueError('qualification origin document changed: '+name)
    for name,value in receipt['documents'].items():
        if sha(root/name)!=value:raise ValueError('imported qualification document changed: '+name)
    for name,value in receipt['builder_sources'].items():
        if sha(root/'derivation-source'/name)!=value:raise ValueError('continuation builder source changed')
    audit=receipt.get('offline_fixture_audit')
    if audit:
        path=Path(audit['root']);verify_sources(path)
        for name,value in audit['documents'].items():
            if sha(path/name)!=value:raise ValueError('offline qualification audit changed')


COMPUTATIONAL_FIXTURES=('boundary','missing-data','static-reference','jam-boundary')


def fixture_names(protocol,scene):
    if scene in GROUPS['analytic']:return ('boundary','missing-data')
    return tuple(name for name in COMPUTATIONAL_FIXTURES if name!='jam-boundary' or name in protocol.get('applicability',{}).get(scene,{}).get('required',[]))


def validate_fixture_supplements(protocol,scenes,manifest,supplements,matrix):
    """Accept complete computational proofs only; preserve all physical failures."""
    for row in matrix:
        if row['scene'] not in scenes:continue
        if row['status']!='PASS' and (not row.get('pending') or any(
            not any(gap.startswith(name+':') for name in COMPUTATIONAL_FIXTURES) for gap in row['pending'])):
            raise ValueError('offline fixture audit cannot replace physical or replay qualifications')
    for scene in scenes:
        seeds={str(i['training_seed']) for i in protocol['instances'] if i['scene']==scene}
        for name in fixture_names(protocol,scene):
            item=supplements.get(scene,{}).get(name,{})
            evidence=item.get('per_initialization',{})
            if item.get('status')!='PASS' or set(evidence)!=seeds:
                raise ValueError('offline fixture audit omits complete training initializations')
            for seed,proof in evidence.items():
                checks=proof.get('checks',[])
                if proof.get('status')!='PASS' or proof.get('n')!=60 or proof.get('variants')!={'0':20,'1':20,'2':20} or len(checks)!=60 or any(c.get('status')!='PASS' for c in checks):
                    raise ValueError('offline fixture audit requires all60 successful predetermined conditions')
                if {c.get('index') for c in checks}!=set(range(60)) or any(c.get('variant')!=c['index']//20 for c in checks):
                    raise ValueError('offline fixture audit condition/variant binding changed')
                if name=='static-reference':
                    if any(c.get('compiler_angle_unit')!='radian' or c.get('rotation_error',float('inf'))>1e-12 for c in checks):
                        raise ValueError('offline static reference lacks verified frame rotations')
                else:
                    source_case='jam' if name=='jam-boundary' else 'overload' if name=='boundary' and scene in GROUPS['legacy-physical'] else 'normal'
                    normal=[q for q in manifest if q['scene']==scene and str(q['program']['training_seed'])==seed and q['qualification_case']==source_case]
                    if len(normal)!=60 or {c.get('source_episode') for c in checks}!={q['id'] for q in normal}:
                        raise ValueError('offline fixture audit omits predetermined normal source conditions')
                    # Every index is bound to the original manifest order, rather
                    # than a newly selected successful source or intervention.
                    if any(c.get('source_episode')!=normal[c['index']]['id'] for c in checks):
                        raise ValueError('offline fixture audit source index binding changed')


def create(origin,root,scenes,qualification_audit_root=None,*,method_design_revision=False,
           source_project=None,source_revision=None):
    origin,root=Path(origin).absolute(),Path(root).absolute()
    if not scenes or len(scenes)!=len(set(scenes)):raise ValueError('select distinct configurations')
    original=read(origin/'protocol.json');verify_sources(origin)
    stored=original.copy();expected=stored.pop('protocol_sha256')
    if digest(stored)!=expected:raise ValueError('origin protocol digest changed')
    if not set(scenes)<=set(original['scenes']):raise ValueError('configuration outside origin scope')
    matrix=qualification(origin)
    audit_binding=None;audit_supplements=None;audit_root=None
    if qualification_audit_root is not None:
        audit_root=Path(qualification_audit_root).absolute();verify_sources(audit_root)
        audit=read(audit_root/'fixture-audit.json')
        critical=audit.get('unchanged_measurement_sources',{})
        if not {'esrb/measurement/rules.py','esrb/measurement/reference.py','esrb/measurement/spec.py'}<=set(critical) or any(v['origin']!=v['audit'] for v in critical.values()):
            raise ValueError('offline fixture audit changed measurement classification/reference semantics')
        if audit.get('status')!='PASS' or audit.get('origin_protocol_sha256')!=sha(origin/'protocol.json') or audit.get('source_qualification_sha256')!=sha(origin/'phases/qualification.json') or audit.get('source_supplement_sha256')!=sha(origin/'supplemental-qualification.json'):
            raise ValueError('offline fixture audit does not match the unchanged qualification origin')
        if not set(scenes)<=set(audit.get('scenes',[])):
            raise ValueError('offline fixture audit omits selected configurations')
        if sha(audit_root/'supplemental-qualification.json')!=audit['supplemental_sha256']:raise ValueError('offline fixture evidence changed')
        audit_supplements=read(audit_root/'supplemental-qualification.json')
        validate_fixture_supplements(original,scenes,read(origin/'qualification-manifest.json'),audit_supplements,matrix)
        audit_binding=dict(root=str(audit_root),documents={name:sha(audit_root/name) for name in ('protocol.json','fixture-audit.json','supplemental-qualification.json','phases/fixture-audit.json')})
    if audit_binding is None and any(r['status']!='PASS' for r in matrix if r['scene'] in scenes):
        raise ValueError('every selected configuration and all its training initializations must already qualify')
    if (origin/'qualification-import.json').exists():raise ValueError('continue directly from the original qualification root')
    programs=[r for r in read(origin/'programs.json') if r['scene'] in scenes]
    expected_instances={(r['scene'],r['training_seed']) for r in original['instances'] if r['scene'] in scenes}
    if {(r['scene'],r['training_seed']) for r in programs}!=expected_instances or len(programs)!=len(expected_instances):
        raise ValueError('continuation must retain every selected training initialization')
    from .programs import identity
    for instance in programs:
        pool=instance['programs']
        if len(pool)!=7 or len({p['sha256'] for p in pool})!=7 or any(identity(p)!=p['sha256'] for p in pool):
            raise ValueError('original seven-program candidate pool changed')
    for path in (origin/'requests').glob('*.json'):
        q=read(path)
        if not method_design_revision and (q.get('phase') in ('history','common-development','method','reference','severity') or q.get('phase','').startswith('admission-')) and q['scene'] in scenes:
            raise ValueError('method/reference/admission dispatch already started; retain that original experiment')
    # Verify every imported record before creating any derivative evidence path.
    phases={};requests={};episodes={};origin_documents={}
    for path in sorted((origin/'phases').glob('*.json')):
        if method_design_revision and path.stem not in ('training','domains','calibration','static-reference','intervention-development','qualification','fixtures','replay'):
            continue
        value=read(path)
        rows=[r for r in value.get('results',[]) if r.get('scene') in scenes]
        if not rows:continue
        origin_documents[str(path.relative_to(origin))]=sha(path)
        for row in rows:
            qpath=origin/'requests'/f"{row['id']}.json";q=read(qpath);folder=Path(q['folder'])
            if row.get('request_sha256')!=sha(qpath):raise ValueError('import request binding changed')
            hashes=read(folder/'file-hashes.json')
            if any(not (folder/name).is_file() or sha(folder/name)!=value for name,value in hashes.items()):
                raise ValueError('qualification evidence changed or incomplete')
            actual=read(folder/'result.json')
            if any(row.get(k)!=actual.get(k) for k in ('id','status','task_success','measurement_label','reference_label','comparison','program_sha256')):
                raise ValueError('phase/result scientific fields differ')
            requests[row['id']]=qpath;episodes[(q['phase'],row['id'])]=folder
        phases[path.name]=dict(value,results=[dict(r,cache_hit=True,imported_evidence=True) for r in rows],
            wall_s=0.,origin_wall_s=value.get('wall_s'),origin_phase_sha256=sha(path),
            execution_scope='Previously recorded once at the immutable qualification origin; no simulations repeated.')
    root.mkdir(parents=True,exist_ok=False)
    revised_source=None
    if method_design_revision:
        from .execution import freeze_sources
        overrides=method_source_overrides(origin,root/'derivation-source')
        revision=source_revision or {}
        if source_project is not None and not revision:
            raise ValueError('a staged source revision requires an explicit provenance declaration')
        revised_source=freeze_sources(root,source_project or origin/'source',source_overrides=overrides)
        old_hashes,new_hashes=read(origin/'source-hashes.json'),read(root/'source-hashes.json')
        declared=set(revision.get('changed_files',[]))
        if set(old_hashes)-set(new_hashes) or set(new_hashes)-set(old_hashes)-declared or any(new_hashes[n]!=old_hashes[n] for n in old_hashes if n not in set(overrides)|declared):
            raise ValueError('method revision changed source outside the five declared coordinator/schedule/analysis files')
    else:
        shutil.copytree(origin/'source',root/'source',symlinks=True)
        for name in ('source-hashes.json','external-hashes.json','source.tar.gz'):
            shutil.copyfile(origin/name,root/name)
    p=deepcopy(original);p.pop('protocol_sha256')
    p.update(scenes=list(scenes),instances=[i for i in p['instances'] if i['scene'] in scenes],
        condition_namespace=secrets.token_hex(16),created_utc=datetime.now(timezone.utc).isoformat(),capsule=str(root/'source'))
    if revised_source:
        p.update(revised_source,method_directed_policy='boundary-required-v2')
        p['method_design_revision']=dict(origin_source_sha256=original['source_sha256'],
            changed_files=['esrb/controlled/sampling.py','esrb/controlled/comparison.py','esrb/controlled/admission.py','esrb/controlled/reporting.py','esrb/controlled/pareto.py'],
            scope='Only schedule function and comparison/admission/reporting/Pareto coordinators changed: strict directed slots, conservative queried labels, missing task feedback remainsUNKNOWN, no-success-loss efficiency, complete storage accounting, optional-phase guards and independent mechanics/coverage. No required acceptance outcome. Actual UNKNOWN reader, all other worker functions and files identical. New namespace; no old method/history/development/reference outcomes or caches imported.')
        if source_revision:
            p['storage_source_revision']=deepcopy(source_revision)
            if source_revision.get('phased_storage'):
                p['phased_storage']=deepcopy(source_revision['phased_storage'])
            if source_revision.get('model_storage_protocol'):
                p['compiled_model_storage']=deepcopy(source_revision['model_storage_protocol'])
            p['method_design_revision']['changed_files']=sorted(set(p['method_design_revision']['changed_files'])|set(source_revision['changed_files']))
            p['method_design_revision']['scope']+=' Additional explicitly declared storage/resource revision; see storage_source_revision. Original qualification truth is retained; storage conformance must pass before new method queries.'
    for name in ('applicability','environment_repairs','physical_event_profiles'):
        p[name]={k:v for k,v in p.get(name,{}).items() if k in scenes}
    if p.get('training_import'):
        p['training_import']['parents']={k:v for k,v in p['training_import']['parents'].items() if k.split('/')[0] in scenes}
    documents={}
    def save(name,value):
        write(root/name,value);documents[name]=sha(root/name)
    for name in ('programs.json','severity-programs.json','qualification-manifest.json','replay-checks.json'):
        origin_documents[name]=sha(origin/name)
        save(name,[r for r in read(origin/name) if r.get('scene') in scenes])
    for name in ('domains.json','calibration-limits.json','qualified-limits.json','supplemental-qualification.json'):
        if name=='qualified-limits.json' and not (origin/name).exists() and all(s in GROUPS['analytic'] for s in scenes):
            # Numerical rules use their frozen analytic absolute force limits;
            # they have no physical interface calibration file to import.
            save(name,{})
            continue
        origin_documents[name]=sha(origin/name)
        value={k:v for k,v in read(origin/name).items() if k in scenes}
        if name=='domains.json' and source_revision:
            for scene,addition in source_revision.get('domain_additions',{}).items():
                if scene not in scenes or set(addition)!={'directed_boundary_domain'} or value[scene].get('bounds'):
                    raise ValueError('native endpoint revision must retain the original empty IID seed bounds')
                value[scene]=dict(value[scene],**addition)
        if name=='supplemental-qualification.json' and audit_supplements:
            for scene in scenes:
                for fixture_name in fixture_names(original,scene):value[scene][fixture_name]=audit_supplements[scene][fixture_name]
        save(name,value)
    if audit_root:
        value=read(audit_root/'phases/fixture-audit.json')
        for row in value['results']:
            path=audit_root/'requests'/f"{row['id']}.json";q=read(path);folder=Path(q['folder'])
            if any(sha(folder/name)!=expected for name,expected in read(folder/'file-hashes.json').items()):raise ValueError('offline fixture audit files changed')
            requests[row['id']]=path;episodes[(q['phase'],row['id'])]=folder
        phases['fixture-audit.json']=dict(value,results=[dict(r,cache_hit=True,imported_evidence=True) for r in value['results']],wall_s=0.,origin_wall_s=value.get('wall_s'),origin_phase_sha256=sha(audit_root/'phases/fixture-audit.json'))
    for name,value in phases.items():save('phases/'+name,value)
    for identifier,path in requests.items():
        target=root/'requests'/path.name;target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
        documents[str(target.relative_to(root))]=sha(target)
    for (phase,identifier),folder in episodes.items():
        target=root/'episodes'/phase/identifier;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(folder)
    if (origin/'checkpoints').exists():(root/'checkpoints').symlink_to(origin/'checkpoints')
    builder_sources={}
    for name in ('continuation.py','reporting.py','execution.py','sampling.py','spec.py','statistics.py'):
        source=Path(__file__).parent/name;target=root/'derivation-source'/name
        target.parent.mkdir(exist_ok=True);shutil.copyfile(source,target);builder_sources[name]=sha(target)
    if revised_source:
        for name in ('method-sampling.py','method-comparison.py','method-admission.py','method-reporting.py','method-pareto.py'):
            builder_sources[name]=sha(root/'derivation-source'/name)
    receipt=dict(schema='controlled-qualified-subset-continuation/1',origin=str(origin),
        origin_protocol_sha256=sha(origin/'protocol.json'),origin_namespace=original['condition_namespace'],
        selected_scenes=list(scenes),origin_measurement_matrix=matrix,documents=documents,origin_documents=origin_documents,builder_sources=builder_sources,
        worker_source_sha256=original['source_sha256'],imported_episode_ids=sorted(requests),
        offline_fixture_audit=audit_binding,
        scope='Exact original frozen worker/coordinator source, complete selected training initializations and unchanged programs/qualified measurements. '
              'No controller or measurement correction. New method/history/development/reference conditions use a fresh namespace. '
              'Other configurations, including their first failures, remain unchanged at origin. Imported evidence is not charged as repeated simulation.')
    if revised_source:
        receipt['scope']=p['method_design_revision']['scope']+' Complete selected original measurement qualifications and programs remain linked; previous methods and first failures remain at origin.'
        receipt['method_design_revision']=p['method_design_revision']
    write(root/'qualification-import.json',receipt)
    p['qualification_import']=dict(origin=str(origin),manifest_sha256=sha(root/'qualification-import.json'),
        imported_condition_namespace=original['condition_namespace'],new_condition_namespace=p['condition_namespace'],scope=receipt['scope'])
    p['protocol_sha256']=digest(p);write(root/'protocol.json',p)
    verify_sources(root);verify(root)
    return dict(root=str(root),scenes=list(scenes),instances=p['instances'],source_sha256=p['source_sha256'],
        new_condition_namespace=p['condition_namespace'],status='QUALIFIED_SUBSET_READY_FOR_NEW_METHOD_DISPATCH')

"""Corruption and threshold checks on derivative evidence, never the originals."""
import json
import shutil
from pathlib import Path
import numpy as np
from .recording import sha
from .evidence import ObservationGrid
from .rules import analyze
from esrb.runtime.model_storage import link_model_evidence,replace_model_bytes


def _copy_first(source,target,max_frames=30):
    target.mkdir(parents=True,exist_ok=False);(target/'raw').mkdir()
    m=json.loads((source/'raw/manifest.json').read_text())
    batches=[];steps=0;contact_offset=0
    grid=ObservationGrid(source/'raw')
    for chunk in grid.chunks():
        chunk={k:v.copy() for k,v in chunk.items()}
        chunk['contact_range']+=contact_offset;contact_offset+=len(chunk['contacts'])
        batches.append(chunk);steps+=len(chunk['time'])
        if steps>=max_frames:break
    batch={key:np.concatenate([b[key] for b in batches],axis=0) for key in batches[0]}
    # A short, self-contained derivative is enough for structural fault tests.
    n=min(max_frames,len(batch['time']))
    controls=batch['control'][:n];last_control=controls[-1]
    if len(set(map(int,controls)))>1:
        expected=grid.expected_controls().get(int(last_control)) if grid.sampled else m.get('physics_steps_per_control')
        if expected and int(np.count_nonzero(controls==last_control))<expected:
            n=int(np.flatnonzero(controls==last_control)[0])
    stop=int(batch['contact_range'][n-1,1])
    batch={k:(v[:stop].copy() if k=='contacts' else v[:n].copy()) for k,v in batch.items()}
    # Most derivatives change states only; share the untouched model. Identity
    # corruptions atomically replace their own path below, never its shared inode.
    if (source/'raw/model.mjb.parts.json').exists():
        from esrb.runtime.model_parts import copy_model_parts
        copy_model_parts(source/'raw',target/'raw')
    else:
        model_file='model.mjb.gz' if (source/'raw/model.mjb.gz').exists() else 'model.mjb'
        link_model_evidence(source/'raw'/model_file,target/'raw'/model_file)
    shutil.copy2(source/'raw/geometry.json',target/'raw/geometry.json')
    if (source/'raw/initial.npz').exists():shutil.copy2(source/'raw/initial.npz',target/'raw/initial.npz')
    actions=json.loads((source/'actions.json').read_text())
    controls=sorted(set(map(int,batch['control'])))
    actions=[a for a in actions if a['step'] in controls]
    # Preserve actual control IDs; segment starts at zero for every source trajectory.
    physical_steps=(int(controls[-1])+1)*m['physics_steps_per_control'] if grid.sampled else n
    m.update(physics_steps=physical_steps,control_steps=len(controls),complete=True,chunks=[])
    if grid.sampled:m['recorded_samples']=n
    m['source_model_storage']=m.get('model_storage','self-contained archive')
    m['model_storage']='immutable model reference; model corruption uses atomic copy-on-write'
    # This derivative ends on a full control boundary when available.
    counts=[int(np.count_nonzero(batch['control']==c)) for c in controls]
    if not grid.sampled and len(set(counts))==1:m['physics_steps_per_control']=counts[0]
    (target/'actions.json').write_text(json.dumps(actions))
    (target/'provenance.json').write_text(json.dumps(dict(source=str(source),source_manifest_sha256=sha(source/'raw/manifest.json'),
        kind='computational derivative, not a physical episode')))
    return batch,m


def _write(target,batch,manifest):
    file=target/'raw/physics-00000.npz';np.savez_compressed(file,**batch)
    manifest['chunks']=[dict(file=file.name,sha256=sha(file),steps=len(batch['time']))]
    if manifest.get('acquisition_mode')=='direct-sampled/1':
        from .retention import SCHEMA,LIMITATION
        (target/'raw/retention.json').write_text(json.dumps(dict(schema=SCHEMA,state='COMPLETE',
            producer='direct sampled recorder',target_hz=manifest['recording_hz'],recorded_hz=manifest['recording_hz'],
            stride=manifest['record_stride'],offset=manifest.get('record_offset',0),
            source_physics_steps=manifest['physics_steps'],recorded_samples=manifest['recorded_samples'],
            chunks=manifest['chunks'],original_chunks=[],full_rate_reaudit_available=False,limitation=LIMITATION)))
    (target/'raw/manifest.json').write_text(json.dumps(manifest))


def validate_copies(root,rows):
    root=Path(root);results=[]
    for scene in sorted({r['scene'] for r in rows}):
        candidates=[r for r in rows if r['scene']==scene and r['case']=='baseline' and r['seed']==0 and r.get('status')=='RECORDED']
        if not candidates:
            results.append(dict(scene=scene,status='BLOCKED',reason='no nominal source trace'));continue
        source=root/candidates[0]['file']
        for kind in ('missing_frame','nonfinite','time_gap','wrong_component','geometry_identity','model_identity'):
            target=root/'fixtures'/scene/kind
            if (target/'verification.json').exists():
                results.append(json.loads((target/'verification.json').read_text()));continue
            batch,m=_copy_first(source,target)
            if kind=='missing_frame':
                batch['start_qpos']=batch['start_qpos'][:-1]
            elif kind=='nonfinite':batch['start_qpos'][0,0]=np.nan
            elif kind=='time_gap':batch['time'][1,0]+=.01
            elif kind=='wrong_component':
                if not len(batch['contacts']):
                    batch['contacts']=np.zeros((1,21));batch['contact_range'][0]=[0,1]
                batch['contacts'][0,0]=1e6
            _write(target,batch,m)
            if kind=='geometry_identity':
                p=target/'raw/geometry.json';p.write_text(p.read_text()+' ')
            elif kind=='model_identity':
                p=target/'raw/model.mjb.parts.json' if (target/'raw/model.mjb.parts.json').exists() else target/'raw/model.mjb.gz'
                if not p.exists():p=target/'raw/model.mjb'
                replace_model_bytes(p,p.read_bytes()+b'changed')
            verdict=analyze(target)
            row=dict(scene=scene,case=kind,expected='UNKNOWN',actual=verdict['primary_status'],
                     status='PASS' if verdict['primary_status']=='UNKNOWN' else 'FAIL',file=str(target.relative_to(root)))
            (target/'verification.json').write_text(json.dumps(row,indent=2)+'\n');results.append(row)
        # Numeric threshold boundaries are computational fixtures, never counted
        # as executed physical contacts or inserted into the 648-episode budget.
        from .limits import exceeds
        for value,expected in ((.999999,False),(1.,False),(1.000001,True)):
            result=exceeds(value,1.)
            results.append(dict(scene=scene,case='threshold_boundary',value=value,limit=1.,expected=expected,
                                actual=result,status='PASS' if result==expected else 'FAIL'))
    return results

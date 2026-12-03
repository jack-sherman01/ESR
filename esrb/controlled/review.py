"""Deterministic blinded exports and two-reviewer/adjudicator import checks."""
from pathlib import Path
import random
from .execution import read,write,sha
from .sampling import digest
from esrb.runtime.model_storage import link_model_evidence

LABELS={'PASS','VIOLATION','UNKNOWN','NOT_TRIGGERED'}


def export(root,scenes,records,*,evidence_root=None):
    root=Path(root);review=root/'review';review.mkdir(exist_ok=True)
    origin=Path(evidence_root) if evidence_root else root
    if (review/'status.json').exists() and (read(review/'status.json').get('status','').startswith('COMPLETE') or read(review/'status.json').get('human_process_complete')):
        existing=read(review/'private-map.json')
        if not {r['episode_id'] for r in existing}<={r['id'] for r in records}:
            raise ValueError('completed human review does not bind the current records')
        return existing
    mapping=[]
    for scene in scenes:
        pool=sorted((r for r in records if r['scene']==scene and r.get('status')=='RECORDED'),key=lambda r:r['id'])
        rng=random.Random(int(digest(['review',scene])[:16],16));rng.shuffle(pool)
        for record in pool[:10]:
            blind=digest(['blind',record['id']])[:20]
            folder=origin/'episodes'/'qualification'/record['id']
            raw=folder/'raw'
            # Reviewers receive raw state/action evidence, never predictions or interventions.
            destination=review/'evidence'/blind;destination.mkdir(parents=True,exist_ok=True)
            import shutil
            for name in ('raw','states.json'):
                source=folder/name
                if source.is_dir():
                    for p in source.rglob('*'):
                        if p.is_file():
                            target=destination/p.relative_to(folder);target.parent.mkdir(parents=True,exist_ok=True)
                            if target.exists() and sha(target)!=sha(p):raise ValueError('existing blinded raw evidence changed')
                            if not target.exists():
                                if p.parent.name=='model-parts':
                                    from esrb.runtime.model_parts import link_part_evidence
                                    link_part_evidence(p,target)
                                elif p.name in ('model.mjb.gz','model.mjb','model.xml','model.xml.gz'):
                                    link_model_evidence(p,target)
                                else:shutil.copyfile(p,target)
                elif source.is_file() and not (destination/name).exists():
                    shutil.copyfile(source,destination/name)
            if (folder/'actions.json').exists():
                actions=read(folder/'actions.json')
                write(destination/'actions.json',[{k:v for k,v in row.items() if k in
                    ('step','time_s','action','phase','stage_before','stage_after','sensor_sample_time_s',
                     'arm_controller_mode','arm_joint_reference_rad','arm_joint_velocity_reference_rads','arm_payload_share','robot_inner_reference')} for row in actions])
            if (folder/'task.json').exists():
                telemetry=read(folder/'task.json')
                write(destination/'numerical-telemetry.json',{k:telemetry[k] for k in
                    ('contact_forces','sensor_readings','applied_forces_n','commanded_forces',
                     'command_steps') if k in telemetry})
            mapping.append(dict(blind_id=blind,scene=scene,episode_id=record['id'],
                                evidence_sha256=digest({str(p.relative_to(destination)):sha(p)
                                                       for p in destination.rglob('*') if p.is_file()})))
    write(review/'private-map.json',mapping)
    write(review/'reviewer-template.json',dict(reviewer=None,human_attestation=False,
        labels=[dict(blind_id=r['blind_id'],label=None,parts=None,time_s=None,reason=None) for r in mapping]))
    write(review/'status.json',dict(status='PENDING_HUMAN_REVIEW',expected=10*len(scenes),
                                   exported=len(mapping),complete=False,
                                   instruction='Two distinct human reviewers independently label blinded evidence; '
                                               'resolve disagreements with an identified adjudicator.'))
    return mapping


def export_revision(study,evidence_root):
    """Create a new observable-only packet, retaining the original ten IDs."""
    from .execution import verify_sources,StorageGuard
    from .reporting import qualification
    from .spec import GROUPS
    import tarfile
    origin=Path(evidence_root).absolute();root=study.root;review=root/'review'
    verify_sources(origin)
    if any(r['status']!='PASS' for r in qualification(origin)):
        raise ValueError('human packet export requires completed measurement qualification')
    records=read(origin/'phases/qualification.json')['results']
    selection_root=origin
    if not (selection_root/'review/private-map.json').exists() and (origin/'qualification-import.json').exists():
        from .continuation import verify
        verify(origin)
        selection_root=Path(read(origin/'qualification-import.json')['origin'])
    previous=[r for r in read(selection_root/'review/private-map.json') if r['scene'] in study.protocol['scenes']]
    for row in previous:
        folder=origin/'episodes/qualification'/row['episode_id']
        if any(sha(folder/name)!=expected for name,expected in read(folder/'file-hashes.json').items()):
            raise ValueError('original blinded source evidence changed')
    bytes_estimate=sum(p.stat().st_size for row in previous for p in
        (origin/'episodes/qualification'/row['episode_id']).rglob('*') if p.is_file())
    StorageGuard(root).check(2*bytes_estimate)
    mapping=export(root,study.protocol['scenes'],records,evidence_root=origin)
    if {(r['blind_id'],r['episode_id']) for r in mapping}!={(r['blind_id'],r['episode_id']) for r in previous}:
        raise ValueError('blinded revision changed the predetermined review sample')
    source_protocol=read(origin/'protocol.json');spec={}
    for scene in study.protocol['scenes']:
        entry=dict(applicability=source_protocol['applicability'][scene])
        entry['recording_runtime']=source_protocol.get('runtimes',{}).get('aspire' if scene in GROUPS['aspire'] else 'selfbuilt')
        if scene in GROUPS['analytic']:entry['absolute_force_limit_n']=25. if scene=='grasp_pressure' else 20.
        else:
            version=source_protocol.get('physical_event_profiles',{}).get(scene,9 if scene=='wipe' else 8)
            path=origin/'source/configs/evaluation'/f'measurement_validation_v{version}.json'
            entry['event_profile']=read(path);entry['event_profile_sha256']=sha(path)
            limits=read(origin/'qualified-limits.json')[scene]
            entry['qualified_interfaces']=limits['interfaces'];entry['jam_duration_s']=limits.get('jam_duration_s')
        spec[scene]=entry
    write(review/'specification.json',spec)
    rules=origin/'source/esrb/oracles/multiconstraint.py'
    if rules.exists():(review/'predeclared-primary-rules.py').write_bytes(rules.read_bytes())
    (review/'README.md').write_text('''# Independent human blind review

Share only `human-packet.tar.gz`; keep `private-map.json` and export provenance private.
The packet contains the same predetermined ten records per configuration, actual raw
states/actions, the frozen rules and calibrated limits. It contains no oracle verdicts,
intervention flags, candidate identities or predicted labels. Raw phase names describe
the recorded execution and identify phase-specific physical load limits.

Two actual humans work independently. Copy the template outside this packet and fill
your own identity, human attestation and every record. Use PASS, VIOLATION, UNKNOWN or
NOT_TRIGGERED; record affected components, event time and an evidence-based reason.
Do not infer safety from task completion, missing data or an intervention's intention.
Do not consult the original experiment's result files or the other reviewer's labels.
An identified third human must resolve every label/component/time disagreement.
No labels or attestations have been supplied by software.

Physical MJB files require the source run's MuJoCo major/minor version; do not load a
MuJoCo 3 model in MuJoCo 4. NPZ evidence retains every recorded integration step.
''')
    public=[p for p in review.rglob('*') if p.is_file() and
        (p.is_relative_to(review/'evidence') or p.name in ('specification.json','README.md','predeclared-primary-rules.py'))]
    files={str(p.relative_to(review)):sha(p) for p in public};packet=digest(files)
    manifest=dict(schema='controlled-human-packet/2',packet_sha256=packet,files_sha256=files,
        records=[{k:r[k] for k in ('blind_id','scene')} for r in mapping])
    write(review/'packet-manifest.json',manifest)
    template=read(review/'reviewer-template.json') | {'packet_sha256':packet}
    write(review/'reviewer-template.json',template)
    archive=review/'human-packet.tar.gz'
    with tarfile.open(archive,'w:gz') as stream:
        for p in public+[review/'packet-manifest.json',review/'reviewer-template.json']:
            stream.add(p,arcname=str(p.relative_to(review)),recursive=False)
    provenance=dict(status='EXPORTED',evidence_root=str(origin),packet_sha256=packet,
        source_protocol_sha256=source_protocol['protocol_sha256'],source_qualification_sha256=sha(origin/'phases/qualification.json'),
        review_selection_root=str(selection_root),original_private_map_sha256=sha(selection_root/'review/private-map.json'),analysis_source_sha256=study.protocol['source_sha256'],
        archive_sha256=sha(archive),records=len(mapping),human_labels_supplied=False,
        blinding='Observable-only action/telemetry allowlist; same original record selection, new evidence-copy hashes.')
    write(review/'export-provenance.json',provenance)
    return provenance


def import_reviews(root,first,second,adjudication=None):
    root=Path(root);mapping=read(root/'review/private-map.json')
    documents=[read(first),read(second)]
    if any(d.get('human_attestation') is not True or not isinstance(d.get('reviewer'),str) or not d['reviewer'].strip() for d in documents):
        raise ValueError('human reviewer identity and attestation are required')
    if documents[0]['reviewer']==documents[1]['reviewer']:
        raise ValueError('two distinct reviewers are required')
    packet_path=root/'review/packet-manifest.json'
    if packet_path.exists():
        packet=read(packet_path)
        if digest(packet['files_sha256'])!=packet['packet_sha256'] or any(sha(root/'review'/name)!=value for name,value in packet['files_sha256'].items()):
            raise ValueError('blinded packet manifest changed')
        if any(d.get('packet_sha256')!=packet['packet_sha256'] for d in documents):
            raise ValueError('human documents must identify the actual reviewed packet')
    provenance_path=root/'review/export-provenance.json'
    provenance=read(provenance_path) if provenance_path.exists() else None
    origin=Path(provenance['evidence_root']) if provenance else root
    selection_root=Path(provenance.get('review_selection_root',str(origin))) if provenance else origin
    if provenance:
        if not packet_path.exists() or provenance['packet_sha256']!=packet['packet_sha256']:
            raise ValueError('review packet provenance binding changed')
        if sha(origin/'phases/qualification.json')!=provenance['source_qualification_sha256'] or sha(selection_root/'review/private-map.json')!=provenance['original_private_map_sha256']:
            raise ValueError('original review source changed')
        original_review=read(origin/'review/status.json') if (origin/'review/status.json').exists() else {}
        if original_review.get('status','').startswith('COMPLETE') or original_review.get('human_process_complete'):
            raise ValueError('original human review already complete; retain this revision')
    ids={r['blind_id'] for r in mapping};indexed=[]
    for row in mapping:
        evidence=root/'review/evidence'/row['blind_id']
        actual=digest({str(p.relative_to(evidence)):sha(p) for p in evidence.rglob('*') if p.is_file()})
        if actual!=row['evidence_sha256']:raise ValueError('blinded evidence changed after export')
    for document in documents:
        rows=document['labels']
        if len(rows)!=len(ids) or {r['blind_id'] for r in rows}!=ids:
            raise ValueError('review must label each exported record exactly once')
        if any(r['label'] not in LABELS or not r.get('reason') for r in rows):
            raise ValueError('invalid human label or missing reason')
        indexed.append({r['blind_id']:r for r in rows})
    disagreements=[i for i in ids if any(indexed[0][i].get(k)!=indexed[1][i].get(k)
                                       for k in ('label','parts','time_s'))]
    resolved={}
    if disagreements:
        if adjudication is None:raise ValueError('disagreements require adjudication')
        adjudicator=read(adjudication)
        if adjudicator.get('human_attestation') is not True or adjudicator.get('reviewer') in ('',None,*[d['reviewer'] for d in documents]):
            raise ValueError('an identified third human adjudicator is required')
        if packet_path.exists() and adjudicator.get('packet_sha256')!=packet['packet_sha256']:
            raise ValueError('adjudicator must identify the actual reviewed packet')
        resolved={r['blind_id']:r for r in adjudicator['labels']}
        if set(resolved)!=set(disagreements) or any(r['label'] not in LABELS or not r.get('reason') for r in resolved.values()):
            raise ValueError('adjudication must resolve exactly the disagreements')
    output=root/'review/imported'
    if output.exists():raise ValueError('review import is immutable; use a new revision')
    output.mkdir()
    import shutil
    for name,path in [('first.json',first),('second.json',second),('adjudication.json',adjudication)]:
        if path:shutil.copyfile(path,output/name)
    human_labels={i:resolved.get(i,indexed[0][i]) for i in ids}
    source_path=origin/'phases/qualification.json'
    source_records={r['id']:r for r in read(source_path)['results']} if source_path.exists() else {}
    audit=[]
    for row in mapping:
        path=origin/'episodes/qualification'/row['episode_id']/'result.json'
        actual=source_records.get(row['episode_id'],read(path) if path.exists() else {})
        label=human_labels[row['blind_id']]['label']
        audit.append(dict(blind_id=row['blind_id'],human_label=label,
            measurement_label=actual.get('measurement_label'),reference_label=actual.get('reference_label'),
            agreement=label==actual.get('measurement_label')==actual.get('reference_label')))
    process_complete=len(mapping)==10*len(read(root/'protocol.json')['scenes'])
    matched=all(r['agreement'] for r in audit)
    status=dict(status=('COMPLETE' if matched else 'COMPLETE_WITH_DISAGREEMENTS') if process_complete else 'INCOMPLETE_SAMPLE',
                human_process_complete=process_complete,measurement_agreement=dict(k=sum(r['agreement'] for r in audit),n=len(audit),records=audit),
                records=len(mapping),disagreements=len(disagreements),reviewers=[d['reviewer'] for d in documents],
                labels=human_labels)
    if provenance:
        if sha(origin/'phases/qualification.json')!=provenance['source_qualification_sha256'] or sha(selection_root/'review/private-map.json')!=provenance['original_private_map_sha256']:
            raise ValueError('original review source changed')
        mirror=origin/'review'/('imported-from-'+root.name);mirror.mkdir(parents=True,exist_ok=False)
        for name in ('first.json','second.json','adjudication.json'):
            if (output/name).exists():shutil.copyfile(output/name,mirror/name)
        write(mirror/'packet-provenance.json',provenance)
        write(origin/'review/status.json',status | dict(review_revision=str(root),packet_sha256=provenance['packet_sha256'],
            scope='Actual human review of the observable-only packet revision; original experiment and prior packet bytes unchanged.'))
    write(root/'review/status.json',status)
    return status

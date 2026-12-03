"""Check actual-state split leakage and request/result bindings without relabeling."""
from collections import defaultdict
from pathlib import Path
from .execution import read,sha


def audit(root):
    root=Path(root);states=defaultdict(list);errors=[];total=0
    for phase_file in (root/'phases').glob('*.json'):
        name=phase_file.stem
        if name.startswith('profile-') or name in ('training','domains','fixtures','replay'):continue
        for record in read(phase_file).get('results',[]):
            request_path=root/'requests'/f'{record["id"]}.json'
            if not request_path.exists():errors.append(dict(id=record['id'],reason='missing request'));continue
            request=read(request_path);point=request.get('condition',{})
            if record.get('request_sha256')!=sha(request_path):errors.append(dict(id=record['id'],reason='request digest mismatch'))
            if record.get('program_sha256')!=request.get('program_sha256'):errors.append(dict(id=record['id'],reason='program binding mismatch'))
            total+=1
            if record.get('status')!='RECORDED' or not record.get('initial_state_sha256'):continue
            context=None
            if request['scene'] in ('pick_place','evaluator_drift'):
                from .reporting import initial_binding
                binding=initial_binding(record)
                if binding is None:errors.append(dict(id=record['id'],reason='missing verified actual task-goal reset context'))
                else:context=binding[2]
            key=(request['scene'],record.get('model_sha256'),record['initial_state_sha256'],context)
            states[key].append(dict(episode=record['id'],split=point.get('split'),condition=point.get('id')))
    overlap=[]
    for (scene,model,state,context),records in states.items():
        splits={r['split'] for r in records}
        if len(splits)>1:
            overlap.append(dict(scene=scene,model_sha256=model,initial_state_sha256=state,reset_context_sha256=context,records=records))
    return dict(status='PASS' if not errors and not overlap else 'FAIL',checked=total,
                bindings=errors,actual_state_cross_split_overlaps=overlap,
                note='Resource repetitions and explicit qualification replay are excluded. '
                     'Directed history queries retain their history split identity.')

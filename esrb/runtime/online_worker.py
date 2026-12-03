"""Passive full-rate audit before verified 50 Hz retention; never step the robot."""
import sys
import time
import re
from pathlib import Path

from .io import read, save, digest


def audit(request_path):
    from esrb.detection.natural_audit import audit_episode as base
    from esrb.detection.natural_audit_extended import audit_episode as extended
    from esrb.detection.nut_evidence import execution_evidence
    from esrb.tools.analysis.natural_panel_retention import retain

    request = read(request_path)
    folder = Path(request['execution'])
    raw = read(folder / 'result.json')
    started = time.monotonic()
    item = dict(request['item'], execution=str(folder),
                result_sha256=digest(folder / 'result.json'),
                model_sha256=digest(folder / 'model.xml'),
                initial_state_id=raw['initial_state_id'])
    native_request = read(folder.parent / 'request.json')
    program = Path(native_request['program'])
    if digest(program) != raw['program_sha256']:
        raise ValueError('Audited program does not match the execution request')
    parent_name = program.parent.name
    item['version'] = int(parent_name[1:]) if re.fullmatch(r'v[0-9]+', parent_name) else 0
    rules = read(request['rules'])
    saved_audit = folder.parent / 'audit.json'
    if saved_audit.exists():
        # Recovery may happen after 500 Hz working arrays were compacted but
        # before the final receipt was written. Reuse the already bound audit.
        new = read(saved_audit)
        if any(new.get(k) != item[k] for k in ['result_sha256', 'program_sha256', 'initial_state_id']):
            raise ValueError('Previously completed audit belongs to different evidence')
        evidence, reason = new['execution_evidence_status'], new['execution_reason']
    elif raw.get('status') == 'EXECUTION_TIMEOUT':
        new = dict(audit_status='UNKNOWN', predicates={}, coverage_complete=False,
                   events=[], unknown=['Execution wall limit; incomplete evidence retained'], **item)
        evidence, reason = 'INCOMPLETE_DYNAMIC_TRACE', 'WALL_TIME_LIMIT'
    else:
        old = base(item, rules)
        save(folder.parent / 'base-audit.json', old)
        new = extended(dict(item, base_audit_file=str(folder.parent / 'base-audit.json'),
                            base_audit_sha256=digest(folder.parent / 'base-audit.json')), rules)
        if old['audit_status'] == 'VIOLATION' and new['audit_status'] != 'VIOLATION':
            new['predicates'].update({k: v for k, v in old['predicates'].items() if v == 'VIOLATION'})
            new.update(audit_status='VIOLATION', events=old.get('events', []) + new.get('events', []))
        evidence, reason = execution_evidence(new, raw, raw.get('capture', {}), read(request['definitions']))
    new.update(execution_evidence_status=evidence, execution_reason=reason)
    if evidence != 'COMPLETE_DYNAMIC_TRACE' and new['audit_status'] != 'VIOLATION':
        new['audit_status'] = 'NOT_EVALUATED' if evidence == 'NOT_EVALUATED_NO_EXECUTION' else 'UNKNOWN'
    save(folder.parent / 'audit.json', new)
    # A timeout's incomplete trace is not retrospectively certified by retention.
    if (folder / 'physics/summary.json').exists():
        retain(folder, new, 50)
    receipt = dict(status='RECORDED', seed=raw['seed'], version=item['version'], audit_status=new['audit_status'],
        predicates=new['predicates'], coverage_complete=new.get('coverage_complete', False),
        execution_evidence_status=evidence, task_qualified=raw.get('task_qualified', False),
        control_steps=raw.get('control_steps', 0), program_ok=raw.get('program_ok', False),
        native_task_success=raw.get('native_task_success'), initial_state_id=raw['initial_state_id'],
        model_sha256=item['model_sha256'], program_sha256=raw['program_sha256'],
        audit_file=str(folder.parent / 'audit.json'), audit_sha256=digest(folder.parent / 'audit.json'),
        execution=str(folder), native_result_sha256=item['result_sha256'],
        wall_seconds=raw.get('wall_seconds', 0), audit_wall_seconds=time.monotonic() - started)
    save(folder.parent / 'online-receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    audit(Path(sys.argv[1]))

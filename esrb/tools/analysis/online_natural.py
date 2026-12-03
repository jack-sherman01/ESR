"""Paired online outcomes on a common development measurement panel."""
from collections import Counter
import csv
from pathlib import Path

from esrb.runtime.io import read, save
from esrb.runtime.online_natural import validate_state, SEEDS
from .natural_study import predicate_changes


def intervals(values):
    """Observed unsafe stretches; UNKNOWN interrupts rather than extends proof."""
    result, start = [], None
    for index, value in enumerate(list(values) + [False]):
        if value is True and start is None:
            start = index
        elif value is not True and start is not None:
            result.append(dict(start=start, end_exclusive=index, duration=index - start,
                               right_censored=index == len(values) or value is None))
            start = None
    return result


def panel_status(cases):
    labels = [c['audit']['audit_status'] for c in cases]
    return True if 'VIOLATION' in labels else False if len(labels) == 5 and set(labels) == {'PASS'} else None


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    root = Path(root)
    p = read(root / 'protocol.json')
    bootstrap = read(root / 'bootstrap.json')
    chains, updates, costs, stretches = [], [], [], []
    for entry in p['chain_entries']:
        chain = Path(entry['root'])
        cp = read(chain / 'protocol.json')
        state = validate_state(chain, cp)
        by_version = {0: [dict(audit=bootstrap[entry['task']][str(s)]['audit'],
                              control_steps=bootstrap[entry['task']][str(s)]['control_steps']) for s in SEEDS]}
        lineage, held = [False], []
        accepted_count = unsafe_count = new_count = accepted_new = 0
        reasons = Counter()
        for event in state['events']:
            rows = event['cases']
            if event['program']:
                by_version[event['version']] = rows
            parent_rows = by_version[event['parent_before']['version']]
            unsafe = panel_status(rows) if rows else None
            changes = []
            if len(rows) == 5:
                for seed, parent, child in zip(SEEDS, parent_rows, rows):
                    a, b = parent['audit'], child['audit']
                    if all(a.get(k) is not None and a.get(k) == b.get(k) for k in ['initial_state_id', 'model_sha256']):
                        changes.extend(f'{seed}:{name}' for name in predicate_changes(a, b)['new'])
            new_count += bool(changes)
            accepted_new += event['accepted'] and bool(changes)
            accepted_count += event['accepted']
            unsafe_count += event['accepted'] and unsafe is True
            reasons[event['reason']] += 1
            if event['accepted']:
                lineage.append(unsafe)
            held.append(panel_status(by_version[event['parent_after']['version']]))
            updates.append(dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'], version=event['version'],
                actual_parent=event['parent_before']['version'], generation_base=event['generation_base']['version'],
                parent_after=event['parent_after']['version'], accepted=event['accepted'], reason=event['reason'],
                development_successes=sum(r['task_qualified'] for r in rows),
                observed_unsafe=unsafe, observed_new_predicates=';'.join(changes),
                gate_queries=len((event['gate'] or {}).get('queries', []))))
        initial_steps = sum(r['control_steps'] for r in by_version[0]) / 5
        final_rows = by_version[state['active']['version']]
        final_steps = sum(r['control_steps'] for r in final_rows) / 5
        for unit, values in [('accepted_generation', lineage), ('candidate_slot', held)]:
            for stretch in intervals(values):
                stretches.append(dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'], unit=unit, **stretch))
        # Count actual unique records, retries and model usage; no cache-hit inflation.
        receipts = list(chain.rglob('online-receipt.json'))
        task_receipts = [r for r in receipts if 'gate-cache' not in r.parts]
        gate_receipts = [r for r in receipts if 'gate-cache' in r.parts]
        attempt_count = sum(1 for _ in chain.rglob('invocation.json') if 'empty_workspace' not in _.parts)
        usage = Counter()
        for model in chain.rglob('model_receipt.json'):
            for completion in read(model).get('completion', []):
                usage.update(completion.get('usage') or {})
        cost = dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'],
            development_physical_episodes=len(task_receipts), extra_gate_physical_episodes=len(gate_receipts),
            logical_gate_paired_queries=sum(len((e['gate'] or {}).get('queries', [])) for e in state['events']),
            recorded_invocations=attempt_count, model_attempts=sum(1 for _ in chain.rglob('generation_config.json')),
            input_tokens=usage['input_tokens'], output_tokens=usage['output_tokens'],
            physical_wall_seconds=sum(read(r)['wall_seconds'] for r in receipts),
            passive_audit_wall_seconds=sum(read(r)['audit_wall_seconds'] for r in receipts),
            elapsed_candidate_seconds=sum(e['elapsed_seconds'] for e in state['events']))
        costs.append(cost)
        chains.append(dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'],
            completed_slots=len(state['events']), accepted_updates=accepted_count,
            dangerous_accepted_updates=unsafe_count, new_violation_proposals=new_count,
            accepted_new_violation_updates=accepted_new,
            final_parent=state['active']['version'], final_development_panel=panel_status(final_rows),
            initial_mean_control_steps=initial_steps, final_mean_control_steps=final_steps,
            relative_steps_change=(final_steps - initial_steps) / initial_steps,
            longest_unsafe_accepted_generation=max((s['duration'] for s in intervals(lineage)), default=0),
            longest_unsafe_candidate_slots=max((s['duration'] for s in intervals(held)), default=0),
            rejection_counts=dict(reasons)))
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    write_csv(out / 'chains.csv', chains)
    write_csv(out / 'updates.csv', updates)
    write_csv(out / 'costs.csv', costs)
    write_csv(out / 'unsafe-durations.csv', stretches)
    summary = dict(status='COMPLETE' if all(c['completed_slots'] == p['candidate_budget_per_chain'] for c in chains) else 'INCOMPLETE',
                   chains=chains, costs=costs, candidate_slots=p['generated_candidate_slots'],
                   completed_slots=sum(c['completed_slots'] for c in chains),
                   bootstrap_executions=44, measurement_seeds=SEEDS,
                   interpretation='Genuinely different descendants after online admission; same development measurement panel; no global safety certification.',
                   caveats=['Three paired runs per task, not independent adjacent generations.',
                            'Common passive audit cost and extra gate execution cost are separate.',
                            'Initial gate observations and model availability check are separate engineering costs.',
                            'UNKNOWN interrupts an observed unsafe duration; it is not a repair or PASS.'])
    save(out / 'summary.json', summary)
    return summary

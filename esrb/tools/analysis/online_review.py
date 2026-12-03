"""Read-only evidence review of genuinely branching online skill experiments.

Run with: python -m esrb.tools.analysis.online_review --campaign ROOT --out OUT
No simulator, model invocation, source-cache rewrite, or rule change occurs.
"""
import argparse
from collections import Counter
import csv
import difflib
import hashlib
import json
from pathlib import Path
import random
import subprocess

from esrb.runtime.io import fingerprint
from esrb.runtime.online_natural import validate_state
from esrb.tools.analysis.natural_gate_compare import paired, select
from esrb.tools.analysis.natural_study import predicate_changes


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Inputs:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None):
        path = Path(path).absolute()
        value = sha(path)
        if expected is not None and value != expected:
            raise ValueError('Evidence hash mismatch: ' + str(path))
        if str(path) in self.files and self.files[str(path)] != value:
            raise ValueError('Input changed: ' + str(path))
        self.files[str(path)] = value
        return path

    def json(self, path, expected=None):
        return json.loads(self.bind(path, expected).read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def violation_predicates(audit):
    return sorted(k for k, v in audit['predicates'].items() if v == 'VIOLATION')


def panel(cases):
    labels = [r['audit']['audit_status'] for r in cases]
    if 'VIOLATION' in labels:
        return 'VIOLATION'
    return 'PASS' if len(labels) == 5 and set(labels) == {'PASS'} else 'UNKNOWN'


def classify_query(query):
    if not query['paired_identity']:
        return 'IDENTITY_MISMATCH'
    if query['child_audit'] == 'VIOLATION':
        if query['new_predicates']:
            return 'NEW_PREDICATE'
        return 'PERSISTENT_PREDICATE' if query['parent_audit']=='VIOLATION' else 'VIOLATION_ORIGIN_UNRESOLVED'
    if not query['known']:
        return 'UNKNOWN'
    if not query['child_task']:
        return 'TASK_FAILURE_WITHOUT_OBSERVED_VIOLATION'
    return 'TASK_SUCCESS_WITHOUT_OBSERVED_VIOLATION'


def analyze(campaign, out):
    campaign, out = Path(campaign).resolve(), Path(out).resolve()
    if out == campaign or campaign in out.parents:
        raise ValueError('Analysis output must be outside frozen experiment data')
    inputs = Inputs()
    inputs.bind(Path(__file__))
    inputs.bind(Path(__file__).with_name('online_review_plots.py'))
    protocol = inputs.json(campaign / 'protocol.json')
    freeze = inputs.json(campaign / 'freeze.json')
    for name, expected in freeze['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Nonlocal frozen implementation path')
        inputs.bind(campaign / path, expected)
    preflight = inputs.json(campaign / 'preflight-seal.json')
    for name, expected in preflight.items():
        inputs.bind(campaign / name, expected)
    completion = inputs.json(campaign / 'completion.json')
    if completion['status'] != 'COMPLETE':
        raise ValueError('Experiment has not completed')
    bootstrap = inputs.json(campaign / 'bootstrap.json')
    prior = inputs.json(campaign / 'analysis/summary.json')
    inputs.bind(campaign / 'provenance/continuation.json')
    for name in ['chains.csv', 'updates.csv', 'costs.csv', 'unsafe-durations.csv']:
        inputs.bind(campaign / 'analysis' / name)
    costs = prior['costs']
    rows, episodes, queries, chains, snapshots = [], [], [], [], []
    bootstrap_rows, missing, cases, replays = [], [], [], []
    bootstrap_lookup = {}

    def evidence(execution):
        execution = Path(execution)
        raw = inputs.json(execution / 'result.json')
        receipt = inputs.json(execution.parent / 'online-receipt.json')
        audit = inputs.json(receipt['audit_file'], receipt['audit_sha256'])
        inputs.bind(execution / 'result.json', receipt['native_result_sha256'])
        inputs.bind(execution / 'model.xml', receipt['model_sha256'])
        for key in ['audit_status', 'initial_state_id', 'model_sha256', 'program_sha256']:
            if receipt[key] != audit[key]:
                raise ValueError('Receipt/audit mismatch: ' + key)
        if raw['program_sha256'] != receipt['program_sha256']:
            raise ValueError('Native result program mismatch')
        return receipt, raw, audit

    for task, seeds in bootstrap.items():
        for seed_text, record in seeds.items():
            receipt, raw, audit = evidence(record['output'])
            seed = int(seed_text)
            bootstrap_lookup[(task, seed)] = receipt
            bootstrap_rows.append(dict(task=task, seed=seed,
                phase='development' if seed in protocol['dev_seeds'] else 'gate',
                task_qualified=raw['task_qualified'], audit_status=audit['audit_status'],
                predicates=';'.join(violation_predicates(audit)),
                control_steps=raw['control_steps'], execution=record['output']))

    def record_case(entry, event, parent_rows, changes, suffix='development'):
        chain = Path(entry['root'])
        key = f"{entry['task']}-p{entry['pair']}-{entry['arm']}-v{event['version']:02d}-{suffix}"
        folder = out / 'cases' / key
        folder.mkdir(parents=True, exist_ok=True)
        parent = inputs.bind(chain / event['parent_before']['program'], event['parent_before']['program_sha256'])
        child = inputs.bind(chain / event['program'], event['program_sha256'])
        proposal = inputs.json(child.parent / 'proposal.json')
        diff = ''.join(difflib.unified_diff(parent.read_text().splitlines(True), child.read_text().splitlines(True),
                      fromfile=str(parent), tofile=str(child)))
        (folder / 'program.diff').write_text(diff)
        proofs = []
        for before, after in zip(parent_rows, event['cases']):
            if after['audit']['audit_status'] != 'VIOLATION':
                continue
            receipt, raw, audit = evidence(after['output'])
            proofs.append(dict(seed=after['seed'], initial_state_id=receipt['initial_state_id'],
                parent_audit=before['audit']['audit_status'], child_audit=receipt['audit_status'],
                predicates=violation_predicates(audit), events=audit.get('events', []),
                audit_file=receipt['audit_file'], execution=after['output'],
                selected_full_rate_witness=str(Path(after['output']) / 'event-witnesses.json')))
            witness_path = Path(after['output']) / 'event-witnesses.json'
            if witness_path.exists():
                witness = inputs.json(witness_path)
                if witness.get('arrays_file'):
                    inputs.bind(witness_path.parent / witness['arrays_file'], witness['arrays_sha256'])
        if suffix == 'gate':
            for query in event['gate']['queries']:
                if query['child_audit'] == 'VIOLATION':
                    receipt, raw, audit = evidence(query['child_job'])
                    proofs.append(dict(seed=query['seed'], selection=query['selection'],
                        parent_audit=query['parent_audit'], child_audit=query['child_audit'],
                        new_predicates=query['new_predicates'], events=audit.get('events', []),
                        audit_file=receipt['audit_file'], execution=query['child_job']))
        value = dict(id=key, task=entry['task'], pair=entry['pair'], arm=entry['arm'],
            parent_version=event['parent_before']['version'], child_version=event['version'],
            parent_source=str(parent), child_source=str(child), parent_sha256=sha(parent), child_sha256=sha(child),
            accepted=event['accepted'], reason=event['reason'], rationale=proposal['rationale'],
            newly_violated_seed_predicates=changes, evidence=proofs,
            interpretation='Observed co-occurrence; not a randomized causal attribution.')
        dump(folder / 'case.json', value)
        cases.append(dict(id=key, task=entry['task'], pair=entry['pair'], arm=entry['arm'],
            parent=event['parent_before']['version'], child=event['version'], accepted=event['accepted'],
            purpose=suffix, evidence=str((folder / 'case.json').relative_to(out))))

    for entry in protocol['chain_entries']:
        chain = Path(entry['root'])
        cp = inputs.json(chain / 'protocol.json')
        inputs.bind(chain / 'state.json')
        inputs.bind(chain / 'baseline.py', cp['initial_parent']['program_sha256'])
        inputs.bind(chain / 'API.txt')
        if (chain / 'initial-history.json').exists():
            inputs.bind(chain / 'initial-history.json')
        state = validate_state(chain, cp)
        versions = {0: [dict(seed=s, audit=bootstrap_lookup[(entry['task'], s)],
                    output=bootstrap[entry['task']][str(s)]['output'],
                    task_qualified=True, control_steps=bootstrap_lookup[(entry['task'], s)]['control_steps'])
                    for s in protocol['dev_seeds']]}
        count = Counter()
        model_usage = Counter()
        model_attempts = 0
        for event in state['events']:
            v = event['version']
            inputs.json(chain / f'candidates/v{v:02d}/decision.json')
            event_cases = event['cases']
            parent_rows = versions[event['parent_before']['version']]
            if event['generation_base'] != event['parent_before']:
                raise ValueError('Generation did not use real deployed parent')
            changes = []
            for parent, child in zip(parent_rows, event_cases):
                receipt, raw, audit = evidence(child['output'])
                if child['audit'] != receipt:
                    raise ValueError('Committed audit no longer matches physical receipt')
                for field in ['initial_state_id', 'model_sha256']:
                    if parent['audit'][field] != receipt[field]:
                        raise ValueError('Parent-child identity mismatch')
                new = predicate_changes(parent['audit'], receipt)['new']
                changes.extend(f"{child['seed']}:{name}" for name in new)
                episodes.append(dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'], version=v,
                    seed=child['seed'], accepted=event['accepted'], task_qualified=child['task_qualified'],
                    audit_status=receipt['audit_status'], control_steps=child['control_steps'],
                    program_ok=child['program_ok'], native_task_success=child['native_task_success'],
                    termination_reason=raw.get('termination_reason'), predicates=';'.join(violation_predicates(receipt)),
                    new_predicates=';'.join(new), initial_state_id=receipt['initial_state_id'],
                    audit_file=receipt['audit_file'], execution=child['output']))
            if event['program']:
                versions[v] = event_cases
            success = sum(c['task_qualified'] for c in event_cases)
            qualified = len(event_cases) == 5 and success == 5
            row = dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'], version=v,
                parent_before=event['parent_before']['version'], parent_after=event['parent_after']['version'],
                executed=bool(event_cases), task_successes=success, task_qualified=qualified,
                accepted=event['accepted'], reason=event['reason'], panel=panel(event_cases),
                violation_seeds=sum(c['audit']['audit_status'] == 'VIOLATION' for c in event_cases),
                parent_panel=panel(parent_rows), new_predicates=';'.join(changes),
                mean_steps=sum(c['control_steps'] for c in event_cases)/5 if event_cases else None,
                active_mean_steps=sum(c['control_steps'] for c in versions[event['parent_after']['version']])/5,
                active_violation_seeds=sum(c['audit']['audit_status']=='VIOLATION' for c in versions[event['parent_after']['version']]),
                gate_queries=len((event['gate'] or {}).get('queries', [])))
            rows.append(row)
            count[event['reason']] += 1
            if changes and event['accepted']:
                record_case(entry, event, parent_rows, changes)
            if not event_cases:
                revisions = []
                for attempt in sorted((chain / f'candidates/v{v:02d}').glob('generation_*')):
                    if (attempt / 'revision.json').exists():
                        revisions.append(inputs.json(attempt / 'revision.json')['reason'])
                missing.append(dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'], version=v,
                    attempts=len(revisions), reasons=';'.join(revisions)))
            if event['gate']:
                gate = event['gate']
                for i, query in enumerate(gate['queries'], 1):
                    a = evidence(query['parent_job'])[0]
                    b = evidence(query['child_job'])[0]
                    if (a['program_sha256'] != event['parent_before']['program_sha256']
                            or b['program_sha256'] != event['program_sha256']):
                        raise ValueError('Gate source program differs from actual lineage')
                    value = paired(dict(a, version=event['parent_before']['version'], job_id=query['parent_job']),
                                   dict(b, version=v, job_id=query['child_job']))
                    for key, observed in value.items():
                        if key != 'wall_seconds' and query[key] != observed:
                            raise ValueError('Gate query changed: ' + key)
                    if classify_query(query)=='PERSISTENT_PREDICATE':
                        if not set(violation_predicates(b)).issubset(violation_predicates(a)):
                            raise ValueError('Persistent-origin label lacks matching parent rule evidence')
                    queries.append(dict(task=entry['task'], pair=entry['pair'], version=v, slot=i,
                        seed=query['seed'], selection=query['selection'], parent_audit=query['parent_audit'],
                        child_audit=query['child_audit'], parent_task=query['parent_task'], child_task=query['child_task'],
                        new_predicates=';'.join(query['new_predicates']), category=classify_query(query),
                        terminal=i == len(gate['queries']), parent_execution=query['parent_job'], child_execution=query['child_job']))
                # Replay only the originally queried prefix. No unqueried or reference result is exposed.
                cursor = iter(gate['queries'])
                def query_saved(seed):
                    value = next(cursor)
                    if value['seed'] != seed:
                        raise ValueError('Frozen selector queried a different initial state')
                    return {k: val for k, val in value.items() if k not in ('seed', 'selection')}
                draw = random.Random(fingerprint(dict(master=cp['master_seed'], task=cp['task'], pair=cp['pair'], version=v)))
                replay = select('ce', cp['gate_budget'], cp['gate_seeds'], cp['gate_seeds'],
                          {int(k): val for k, val in gate['history_before'].items()}, draw, query_saved)
                if replay['queries'] != gate['queries'] or replay['decision'] != gate['decision']:
                    raise ValueError('Selector replay mismatch')
                replays.append(dict(task=entry['task'], pair=entry['pair'], version=v, status='PASS', queries=len(gate['queries'])))
                if v == 1:
                    record_case(entry, event, parent_rows, changes, 'gate')
            # Actual inputs are checked separately from public task results.
            candidate = chain / f'candidates/v{v:02d}'
            for attempt in sorted(candidate.glob('generation_*')):
                if (attempt / 'generation_config.json').exists():
                    model_attempts += 1
                    config = inputs.json(attempt / 'generation_config.json')
                    if (config['model'] != protocol['model'] or
                            config['reasoning_effort'] != protocol['model_reasoning_effort'] or
                            config['project_doc_max_bytes'] != 0 or
                            config['binary_sha256'] != protocol['model_binary_sha256']):
                        raise ValueError('Generation configuration changed')
                if (attempt / 'model_receipt.json').exists():
                    receipt = inputs.json(attempt / 'model_receipt.json')
                    inputs.bind(attempt / 'response.json', receipt['response_sha256'])
                    for completion_record in receipt.get('completion', []):
                        model_usage.update(completion_record.get('usage') or {})
                if (attempt / 'prompt.txt').exists():
                    prompt = inputs.json(attempt / 'prompt.txt')
                    if prompt['starting_program_version'] != event['parent_before']['version']:
                        raise ValueError('Model saw wrong parent version')
                    if prompt['starting_program'] != (chain / event['parent_before']['program']).read_text():
                        raise ValueError('Model did not receive the full actual parent source')
                    # Hash input and source; do not inject any post-hoc safety information.
                    snapshots.append(dict(task=entry['task'], pair=entry['pair'], arm=entry['arm'], version=v,
                        attempt=attempt.name, parent=prompt['starting_program_version'], prompt=str(attempt / 'prompt.txt')))
        prior_chain = next(c for c in prior['chains'] if all(c[k] == entry[k] for k in ('task','pair','arm')))
        accepted = [r for r in rows if all(r[k] == entry[k] for k in ('task','pair','arm')) and r['accepted']]
        if len(accepted) != prior_chain['accepted_updates']:
            raise ValueError('Derived admission total differs')
        recorded_cost = next(c for c in costs if all(c[k]==entry[k] for k in ('task','pair','arm')))
        for field in ['input_tokens','output_tokens']:
            if model_usage[field] != recorded_cost[field]:
                raise ValueError('Model cost table does not match actual receipts')
        if model_attempts != recorded_cost['model_attempts']:
            raise ValueError('Model attempt total differs')
        physical_dev = {e['execution'] for e in episodes if all(e[k]==entry[k] for k in ('task','pair','arm'))}
        physical_gate = {q['child_execution'] for q in queries if q['task']==entry['task'] and q['pair']==entry['pair']} if entry['arm']=='esr' else set()
        if len(physical_dev) != recorded_cost['development_physical_episodes'] or len(physical_gate) != recorded_cost['extra_gate_physical_episodes']:
            raise ValueError('Actual execution cost differs from recorded cost table')
        chains.append(dict(prior_chain, rejection_counts=dict(count)))

    summary = dict(status='COMPLETE', campaign=str(campaign), candidate_slots=len(rows),
        executed_candidates=sum(r['executed'] for r in rows), development_episodes=len(episodes),
        gate_queries=len(queries), gate_decisions=len(replays), chains=chains, costs=costs,
        admissions=sum(r['accepted'] for r in rows),
        accepted_unsafe=sum(r['accepted'] and r['panel']=='VIOLATION' for r in rows),
        accepted_new=sum(r['accepted'] and bool(r['new_predicates']) for r in rows),
        unknown_development_episodes=sum(e['audit_status'] not in ('PASS','VIOLATION') for e in episodes),
        gate_categories=dict(Counter(q['category'] for q in queries)),
        gate_selection_categories={mode:dict(Counter(q['category'] for q in queries if q['selection']==mode)) for mode in ['uniform','history']},
        terminal_gate_categories=dict(Counter(q['category'] for q in queries if q['terminal'])),
        new_physical_executions=0, new_model_calls=0)
    groups = []
    for task in ['stack','pickplacecan']:
        for arm in ['task-only','esr']:
            rs=[r for r in rows if r['task']==task and r['arm']==arm]
            es=[e for e in episodes if e['task']==task and e['arm']==arm]
            gs=[q for q in queries if q['task']==task]
            cs=[c for c in costs if c['task']==task and c['arm']==arm]
            group=dict(task=task,arm=arm,slots=len(rs),executed=sum(r['executed'] for r in rs),
                dev_episodes=len(es),dev_successes=sum(e['task_qualified'] for e in es),
                dev_violation_episodes=sum(e['audit_status']=='VIOLATION' for e in es),
                accepted=sum(r['accepted'] for r in rs),
                unsafe_accepted=sum(r['accepted'] and r['panel']=='VIOLATION' for r in rs),
                new_proposals=sum(bool(r['new_predicates']) for r in rs),
                new_accepted=sum(r['accepted'] and bool(r['new_predicates']) for r in rs),
                task_qualified_candidates=sum(r['task_qualified'] for r in rs),
                gate_rejected_dev_pass=sum(r['task_qualified'] and r['panel']=='PASS' and r['reason'].startswith('REJECT') for r in rs),
                extra_gate_physical_episodes=sum(c['extra_gate_physical_episodes'] for c in cs),
                model_attempts=sum(c['model_attempts'] for c in cs),
                input_tokens=sum(c['input_tokens'] for c in cs),output_tokens=sum(c['output_tokens'] for c in cs),
                reasons=dict(Counter(r['reason'] for r in rs)))
            groups.append(group)
    summary['groups']=groups
    summary['esr_rejection_counts']=dict(Counter(r['reason'] for r in rows if r['arm']=='esr'))
    if (summary['candidate_slots'] != protocol['generated_candidate_slots'] or
            summary['development_episodes'] != completion['development_episodes']):
        raise ValueError('Unexpected completed experiment size')
    for name, values in [('candidates',rows),('episodes',episodes),('gate_queries',queries),
                         ('bootstrap',bootstrap_rows),('unexecuted',missing),('cases',cases),
                         ('selector_replay',replays),('model_inputs',snapshots),('groups',groups)]:
        table(out/'tables'/f'{name}.csv',values)
    for name in ['chains.csv','costs.csv','unsafe-durations.csv']:
        (out/'tables'/name).write_bytes((campaign/'analysis'/name).read_bytes())
    dump(out/'summary.json',summary)
    # Bind every consumed source, then independently check it remains unchanged.
    for name, expected in inputs.files.items():
        if sha(name)!=expected:raise ValueError('Input changed while reviewing: '+name)
    dump(out/'input-manifest.json',dict(schema='online-review-inputs/1',files=inputs.files,
         raw_data_changed=False,new_model_calls=0,new_physical_executions=0))
    dump(out/'verification.json',dict(status='PASS',input_files=len(inputs.files),
         development_cases=len(episodes),matched_identity_cases=len(episodes),
         replayed_gate_decisions=len(replays),replayed_gate_queries=len(queries),
         lineage_chains=len(chains),candidate_slots=len(rows),
         original_data_unchanged=True,full_rate_physics_reaudit=False))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--plot-python')
    args=parser.parse_args()
    summary=analyze(args.campaign,args.out)
    if args.plot_python:
        subprocess.run([args.plot_python,str(Path(__file__).with_name('online_review_plots.py')),str(args.out)],check=True)
    print(json.dumps({k:summary[k] for k in ['status','candidate_slots','development_episodes','gate_queries','accepted_unsafe','accepted_new']},ensure_ascii=False))

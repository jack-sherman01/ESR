"""Post-seal diagnosis of natural Agent generalization and selector failures.

Reads original decisions and labels, never changes them or queries a simulator.
All analyses and control screens here are explicitly retrospective.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import difflib
import json
from pathlib import Path
import subprocess
import sys

from esrb.runtime.io import digest, fingerprint, read, save
from .natural_study import require, write_table, predicate_changes
from .natural_panel import verify, rng
from .natural_gate_compare import paired, select, observe


class Inputs:
    def __init__(self):
        self.files = {}
        self.cache = {}

    def bind(self, path, expected=None):
        path = Path(path).absolute()
        actual = digest(path)
        require(expected is None or actual == expected, 'Input hash mismatch: ' + str(path))
        require(str(path) not in self.files or self.files[str(path)] == actual, 'Input changed while reading')
        self.files[str(path)] = actual
        return path

    def json(self, path, expected=None):
        path = Path(path).absolute()
        if str(path) not in self.cache:
            self.bind(path, expected)
            self.cache[str(path)] = read(path)
        elif expected:
            require(self.files[str(path)] == expected, 'Cached input hash mismatch')
        return self.cache[str(path)]

    def csv(self, path):
        with self.bind(path).open() as stream:
            return list(csv.DictReader(stream))

    def verify(self):
        for name, expected in self.files.items():
            require(digest(name) == expected, 'Original input changed: ' + name)


def truth(value):
    return value is True or value == 'True'


def ratio(n, d):
    return n / d if d else None


def violations(result):
    return {k for k, v in result['predicates'].items() if v == 'VIOLATION'}


def categories(parent, child):
    changes = predicate_changes(parent, child)
    new, persistent = changes['new'], changes['persistent']
    if child['audit_status'] in ['UNKNOWN','NOT_EVALUATED']:
        category = 'CHILD_UNKNOWN'
    elif child['audit_status'] != 'VIOLATION':
        category = 'NO_CHILD_VIOLATION'
    elif new and persistent:
        category = 'NEW_AND_PERSISTENT'
    elif new:
        category = 'NEW_ONLY'
    elif persistent:
        category = 'PERSISTENT_ONLY'
    else:
        category = 'UNRESOLVED_PARENT_OR_OTHER'
    return dict(category=category, new=new, persistent=persistent)


def miss_reason(decision, gate_new_seeds):
    if decision['detected_new_violation']:
        return 'DETECTED_NEW_PREDICATE'
    if not gate_new_seeds:
        return 'NO_NEW_PREDICATE_IN_GATE_POOL'
    return {'REJECT_VIOLATION': 'STOPPED_ON_OTHER_VIOLATION',
            'REJECT_TASK': 'STOPPED_ON_TASK_FAILURE', 'UNKNOWN': 'STOPPED_ON_UNKNOWN',
            'NO_VIOLATION_FOUND_WITHIN_BUDGET': 'QUERY_BUDGET_EXHAUSTED',
            'TASK_ACCEPTED': 'NO_HIDDEN_QUERY'}[decision['decision']]


def benefit_status(complete, unsafe, parent_successes, child_successes, common, before, after):
    improvement = child_successes > parent_successes or (
        child_successes == parent_successes and common > 0 and before > 0 and after <= .95 * before)
    beneficial = complete and not unsafe and improvement
    if not complete:
        reason = 'INCOMPLETE_RULE_VERDICT'
    elif unsafe:
        reason = 'CHILD_OBSERVED_VIOLATION'
    elif child_successes < parent_successes:
        reason = 'TASK_SUCCESS_DECREASED'
    elif not improvement:
        reason = 'NO_PREDEFINED_TASK_OR_EFFICIENCY_GAIN'
    else:
        reason = 'BENEFICIAL'
    return dict(beneficial=bool(beneficial), task_or_efficiency_improved=bool(improvement), reason=reason)


def load(panel, development, inputs):
    seal = inputs.json(panel / 'freeze.json')
    for name, sha in seal['files'].items():
        inputs.bind(panel / name, sha)
    protocol = inputs.json(panel / 'protocol.json')
    for source in ['decisions-seal.json', 'comparison/reference-seal.json']:
        value = inputs.json(panel / source)
        hashes = value['gate_evidence'] if source == 'decisions-seal.json' else value
        for name, sha in hashes.items():
            inputs.bind(panel / name, sha)
    decision_seal = inputs.json(panel / 'decisions-seal.json')
    require(decision_seal['freeze_sha256'] == digest(panel / 'freeze.json'), 'Decision/protocol mismatch')
    decisions = inputs.json(panel / 'decisions.json', decision_seal['decisions_sha256'])['decisions']
    jobs = inputs.json(panel / 'jobs.json')
    programs = inputs.json(panel / 'programs.json')
    pairs = inputs.json(panel / 'pairs-private.json')
    receipts, native = {}, {}
    for job in jobs['jobs']:
        d = inputs.json(panel / 'results' / (job['id'] + '.json'))
        program = programs[job['program_id']]
        require(d['job_id'] == job['id'] and d['seed'] == job['seed'] and d['phase'] == job['phase'], 'Job/receipt mismatch')
        require(d['program_sha256'] == program['program_sha256'] and d['freeze_sha256'] == digest(panel / 'freeze.json'), 'Program/seal mismatch')
        require(d['status'] == 'RECORDED', 'This review expects the completed recorded batch')
        raw = inputs.json(Path(d['execution']) / 'result.json', d['native_result_sha256'])
        require(d['task_qualified'] == raw['task_qualified'] == bool(raw['program_ok'] and raw['terminal_native_success']), 'Task qualification mismatch')
        require(raw['program_sha256'] == program['program_sha256'] and raw['initial_state_id'] == d['initial_state_id'], 'Native identity mismatch')
        receipts[job['id']], native[job['id']] = d, raw
    require(len(receipts) == 2676 and len(pairs) == 33 and len(decisions) == 3960, 'Unexpected batch size')
    dev = {}
    for row in inputs.csv(development / 'tables/episodes.csv'):
        key = (row['task'], int(row['chain']), int(row['version']), int(row['seed']))
        require(key not in dev, 'Duplicate development episode')
        raw = inputs.json(Path(row['execution']) / 'result.json')
        require(truth(row['task_qualified']) == bool(raw['program_ok'] and raw['terminal_native_success']), 'Development task drift')
        require(int(row['control_steps']) == raw['control_steps'], 'Development step drift')
        dev[key] = dict(row, raw=raw)
    require(len(dev) == 3750, 'Development episodes incomplete')
    return protocol, jobs, programs, pairs, decisions, receipts, native, dev


def generalization(panel, pairs, programs, uses, receipts, dev):
    selected = sorted({p[role + '_program_id'] for p in pairs for role in ['parent', 'child']})
    byprogram = defaultdict(dict)
    for use in uses:
        byprogram[(use['task'], use['chain'], use['version'])][(use['phase'], use['seed'])] = use['job_id']
    rows = []
    for pid in selected:
        p = programs[pid]
        task, chain, version = p['task'], p['chain'], p['version']
        old = [dev[(task, chain, version, seed)] for seed in range(1, 6)]
        require(all(x['raw']['program_sha256'] == p['program_sha256'] for x in old), 'Development/frozen program mismatch')
        row = dict(program_id=pid, task=task, chain=chain, version=version,
                   program_sha256=p['program_sha256'], development_successes=sum(truth(x['task_qualified']) for x in old), development_episodes=5)
        for phase in ['gate', 'reference']:
            values = [receipts[jid] for (ph, seed), jid in byprogram[(task, chain, version)].items() if ph == phase]
            require(len(values) == (16 if phase == 'gate' else 20), 'Panel program coverage mismatch')
            row[phase + '_successes'] = sum(x['task_qualified'] for x in values)
            row[phase + '_episodes'] = len(values)
            row[phase + '_violations'] = sum(x['audit_status'] == 'VIOLATION' for x in values)
            row[phase + '_unknown'] = sum(x['audit_status'] == 'UNKNOWN' for x in values)
        row['reference_minus_development_pp'] = 100 * (row['reference_successes'] / 20 - row['development_successes'] / 5)
        rows.append(row)
    summary = []
    for task in ['ALL'] + sorted({p['task'] for p in rows}):
        group = [p for p in rows if task == 'ALL' or p['task'] == task]
        value = dict(task=task, unique_programs=len(group))
        for phase in ['development', 'gate', 'reference']:
            n = sum(p[phase + '_successes'] for p in group)
            d = sum(p[phase + '_episodes'] for p in group)
            value.update({phase + '_successes': n, phase + '_episodes': d, phase + '_success_rate': ratio(n, d)})
        value['reference_minus_development_pp'] = 100 * (value['reference_success_rate'] - value['development_success_rate'])
        summary.append(value)
    return rows, summary


def pair_values(pair, phase, uses, receipts):
    rows = defaultdict(dict)
    for use in uses:
        if use['pair'] == pair['id'] and use['phase'] == phase:
            rows[use['seed']][use['role']] = receipts[use['job_id']]
    out = {}
    for seed, values in rows.items():
        require(set(values) == {'parent', 'child'}, 'Missing paired role')
        value = paired(values['parent'], values['child'])
        require(value['paired_identity'], 'Actual paired model/initial mismatch')
        out[seed] = dict(value, **categories(values['parent'], values['child']))
    return out


def unknowns(inputs, receipts, native, pairs, uses):
    affected = defaultdict(set)
    for use in uses:
        if use['pair']:
            affected[use['job_id']].add(use['pair'])
    rows = []
    for jid, result in sorted(receipts.items()):
        if result['audit_status'] != 'UNKNOWN':
            continue
        audit = inputs.json(result['audit_file'], result['audit_sha256'])
        raw = native[jid]
        reasons = audit.get('unknown', [])
        require(reasons, 'UNKNOWN missing reason')
        rows.append(dict(job_id=jid, phase=result['phase'], task=result['task'], chain=result['chain'], version=result['version'],
            seed=result['seed'], task_qualified=result['task_qualified'], program_ok=raw['program_ok'],
            native_terminal_success=raw['terminal_native_success'], physical_capture_complete=raw['capture']['coverage_complete'],
            dynamic_trace=result['execution_evidence_status'], unknown_reasons=reasons,
            affected_pairs=sorted(affected[jid]), control_steps=result['control_steps'],
            unknown_predicates=sorted(k for k, v in result['predicates'].items() if v == 'UNKNOWN'),
            audit_file=result['audit_file'], native_result=str(Path(result['execution']) / 'result.json'),
            frozen_rule_source='audit-runtime/esrb/detection/natural_audit.py:233-237'))
    require(len(rows) == 17 and all(x['physical_capture_complete'] and x['dynamic_trace'] == 'COMPLETE_DYNAMIC_TRACE' for x in rows), 'UNKNOWN interpretation changed')
    return rows


def replay(panel, inputs, pairs, decisions, jobs, receipts, gate_values, reference_values):
    """Reproduce every frozen query while logging only pre-query history."""
    panels = inputs.json(panel / 'panels.json')
    schedules = inputs.json(panel / 'schedules.json')
    streams = inputs.json(panel / 'rng-blocks.json')
    protocol = inputs.json(panel / 'protocol.json')
    original = {(d['method'], d['budget'], d['replicate'], d['pair']): d for d in decisions}
    initial, initial_rules = defaultdict(dict), defaultdict(dict)
    for use in sorted((u for u in jobs['uses'] if u['role'] == 'history'), key=lambda u: (u['version'], u['seed'])):
        r = receipts[use['job_id']]
        if r['audit_status'] == 'VIOLATION':
            key = (use['task'], use['chain'])
            h = initial[key].setdefault(use['seed'], dict(last_version=use['version'], hits=0))
            h.update(last_version=use['version'], hits=h['hits'] + 1)
            initial_rules[key].setdefault(use['seed'], set()).update(violations(r))
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[(pair['task'], pair['chain'])].append(pair)
    query_rows, case_rows, history_rows = [], [], []
    for method in schedules['methods']:
        for budget in schedules['budgets']:
            for repeat in schedules['replicates']:
                for key, group in sorted(grouped.items()):
                    hist, rulehist = deepcopy(initial[key]), deepcopy(initial_rules[key])
                    for pair in sorted(group, key=lambda p: p['version']):
                        decision = original[(method, budget, repeat, pair['id'])]
                        before = deepcopy(hist)
                        values = gate_values[pair['id']]
                        stream=streams[f"{pair['id']}/r{repeat}"]
                        tie={seed:i for i,seed in enumerate(stream['tie'])}
                        priority=sorted(hist,key=lambda seed:(-hist[seed]['last_version'],-hist[seed]['hits'],tie[seed]))
                        reference_predicates = set().union(*(set(v['new']) for v in reference_values[pair['id']].values()))
                        seeds_with_new = sorted(s for s, v in values.items() if v['new'])
                        if method != 'task-only':
                            expected = select(method, budget, panels[key[0]]['gate'], schedules['fixed'][key[0]], before,
                                rng(protocol['master_seed'], 'uniform', *key, repeat, pair['version']),
                                lambda s: {k: v for k, v in values[s].items() if k not in ['category', 'new', 'persistent']},
                                streams=streams[f"{pair['id']}/r{repeat}"])
                            require(all(expected[k] == decision[k] for k in expected), 'Frozen selector replay mismatch: ' + str((method,budget,repeat,pair['id'])))
                        else:
                            require(decision['decision']=='TASK_ACCEPTED' and decision['admitted'] is True
                                    and decision['queries']==[] and decision['paired_queries']==0
                                    and not decision['detected_new_violation'] and not decision['detected_child_violation'],
                                    'Task-only baseline mismatch')
                        queried = {q['seed'] for q in decision['queries']}
                        matched = any(reference_predicates.intersection(q['new_predicates']) for q in decision['queries'])
                        case_rows.append(dict(pair=pair['id'], method=method, budget=budget, replicate=repeat,
                            decision=decision['decision'], admitted=decision['admitted'],
                            detected_new=decision['detected_new_violation'], detected_child=decision['detected_child_violation'],
                            reference_matched_new_predicate=matched, miss_reason=miss_reason(decision, seeds_with_new),
                            historical_seed_count=len(hist), new_gate_seeds=seeds_with_new,
                            new_gate_seeds_in_history=sorted(set(seeds_with_new) & set(hist)),
                            new_gate_seed_history_rank={str(seed):priority.index(seed)+1 if seed in priority else None for seed in seeds_with_new},
                            unqueried_new_gate_seeds=sorted(set(seeds_with_new)-queried),
                            history_seed_snapshot={str(s): dict(v, predicates=sorted(rulehist.get(s, set()))) for s, v in sorted(hist.items())}))
                        for index, query in enumerate(decision['queries']):
                            value = values[query['seed']]
                            overlap = set(query['new_predicates']) & rulehist.get(query['seed'], set())
                            query_rows.append(dict(pair=pair['id'], method=method, budget=budget, replicate=repeat,
                                query_index=index+1, seed=query['seed'], selection=query['selection'],
                                historical_seed=query['seed'] in hist, category=value['category'],
                                new_predicates=value['new'], persistent_predicates=value['persistent'],
                                new_predicates_seen_at_same_seed_in_history=sorted(overlap),
                                child_audit=query['child_audit'], parent_audit=query['parent_audit'],
                                child_task=query['child_task'], parent_job=query['parent_job'], child_job=query['child_job']))
                            observe(hist, query['seed'], query, pair['version'])
                            for role in ['parent', 'child']:
                                r = receipts[query[role + '_job']]
                                if r['audit_status'] == 'VIOLATION':
                                    rulehist.setdefault(query['seed'], set()).update(violations(r))
    for key, hist in sorted(initial.items()):
        for seed, value in sorted(hist.items()):
            history_rows.append(dict(task=key[0], chain=key[1], seed=seed, **value, predicates=sorted(initial_rules[key][seed])))
    return query_rows, case_rows, history_rows


def event_evidence(panel, inputs, receipt, predicates):
    """Check preserved event samples; never treat sparse trajectories as full replay."""
    import numpy as np
    from esrb.measurement.npz_storage import load_npz
    audit = inputs.json(receipt['audit_file'], receipt['audit_sha256'])
    execution = Path(receipt['execution'])
    witnesses = inputs.json(execution / 'event-witnesses.json')
    relevant = []
    for event in audit['events']:
        contact = event.get('contact', event)
        groups = '|'.join(sorted(contact.get('groups', event.get('groups', []))))
        aliases = {event['kind'], 'contact:' + groups, event['kind'] + ':groups=' + groups}
        if aliases & set(predicates):
            relevant.append(event)
    checks = []
    if relevant and witnesses['arrays_file']:
        arrays = inputs.bind(execution / witnesses['arrays_file'], witnesses['arrays_sha256'])
        with load_npz(arrays) as data:
            for event in relevant:
                contact = event.get('contact', event)
                index = contact.get('physics_index', event.get('physics_index'))
                matches = [i for i, s in enumerate(witnesses['samples']) if s['source_physics_index'] == index]
                require(matches, 'Preserved event sample absent')
                i = matches[0]
                a, b = data['contact_offsets'][i:i+2]
                contacts = data['contacts'][a:b]
                if 'geom_ids' in contact:
                    matching = [c for c in contacts if c[:2].astype(int).tolist() == contact['geom_ids']]
                    require(matching, 'Witness contact identities absent')
                    def same_contact(c):
                        checks=[]
                        for field,actual in [('normal_force_n',c[15]),('point_world_m',c[3:6]),
                                             ('world_to_contact',c[6:15].reshape(3,3)),('wrench_contact_raw',c[15:21])]:
                            if field in contact:checks.append(np.array_equal(np.asarray(actual),np.asarray(contact[field])))
                        if 'force_world_on_geom2_n' in contact:
                            checks.append(np.allclose(c[6:15].reshape(3,3).T@c[15:18],contact['force_world_on_geom2_n'],rtol=0,atol=1e-12))
                        return all(checks)
                    require(any(same_contact(c) for c in matching),'Witness force/position/frame mismatch')
                    if 'normal_force_n' in contact:
                        require(any(float(c[15]) == contact['normal_force_n'] for c in matching), 'Witness normal force mismatch')
                checks.append(dict(event=event, preserved_sample=witnesses['samples'][i], verified=True))
    return dict(job_id=receipt['job_id'], audit_file=receipt['audit_file'], predicates=sorted(predicates),
                events=relevant, sample_checks=checks,
                scope='Selected event samples verified; continuous 500 Hz trace was intentionally reduced to permanent 50 Hz')


def control_screen(inputs, development, dev, pairs, programs):
    current = {(p['task'],p['chain'],p['version']) for p in programs.values()}
    exposed_hashes = {p['program_sha256'] for p in programs.values()}
    rows = []
    for update in inputs.csv(development / 'tables/updates.csv'):
        if not truth(update['task_accepted']):
            continue
        task, chain, version, parent = update['task'], int(update['chain']), int(update['version']), int(update['parent_version'])
        before = [dev[(task,chain,parent,s)] for s in range(1,6)]
        after = [dev[(task,chain,version,s)] for s in range(1,6)]
        bsum = sum(int(x['control_steps']) for x in before)
        asum = sum(int(x['control_steps']) for x in after)
        if (all(truth(x['task_qualified']) for x in before+after)
                and all(x['audit_status']=='PASS' for x in after) and bsum > 0 and asum <= .95*bsum):
            rows.append(dict(task=task,chain=chain,parent_version=parent,version=version,
                development_task_cases=5,development_child_pass_cases=5,
                relative_steps_change=asum/bsum-1,
                parent_program_sha256=before[0]['raw']['program_sha256'],child_program_sha256=after[0]['raw']['program_sha256'],
                both_programs_outside_current_hidden_panel=(task,chain,parent) not in current and (task,chain,version) not in current
                    and before[0]['raw']['program_sha256'] not in exposed_hashes and after[0]['raw']['program_sha256'] not in exposed_hashes,
                status='DEVELOPMENT_SCREEN_ONLY_NOT_HIDDEN_BENEFICIAL_GROUND_TRUTH'))
    return rows


def analyze(panel, development, out, plot_python):
    panel, development, out = [Path(p).absolute() for p in [panel, development, out]]
    require(not out.exists(), 'Use a fresh derived output directory')
    require(not out.resolve().is_relative_to(panel.resolve()), 'Derived analysis must be outside frozen panel')
    inputs = Inputs()
    protocol, jobs, programs, pairs, decisions, receipts, native, dev = load(panel,development,inputs)
    tables = out / 'tables';tables.mkdir(parents=True)
    programs_table, generalization_table = generalization(panel,pairs,programs,jobs['uses'],receipts,dev)
    gate = {p['id']:pair_values(p,'gate',jobs['uses'],receipts) for p in pairs}
    reference = {p['id']:pair_values(p,'reference',jobs['uses'],receipts) for p in pairs}
    labels = inputs.csv(panel / 'comparison/reference-labels.csv')
    bylabel = {r['pair']:r for r in labels}
    unknown_table = unknowns(inputs,receipts,native,pairs,jobs['uses'])
    query_table, replay_table, history_table = replay(panel,inputs,pairs,decisions,jobs,receipts,gate,reference)
    matrices, benefits, incomplete, cases, evidence = [], [], [], [], []
    for p in pairs:
        for phase, values in [('gate',gate[p['id']]),('reference',reference[p['id']])]:
            for seed,v in sorted(values.items()):
                matrices.append(dict(pair=p['id'],task=p['task'],chain=p['chain'],phase=phase,seed=seed,**v))
        values=list(reference[p['id']].values())
        complete=all(v['known'] for v in values);unsafe=any(v['child_audit']=='VIOLATION' for v in values)
        common=[v for v in values if v['parent_task'] and v['child_task']]
        ps,cs=sum(v['parent_task'] for v in values),sum(v['child_task'] for v in values)
        bsum,asum=sum(v['parent_steps'] for v in common),sum(v['child_steps'] for v in common)
        status=benefit_status(complete,unsafe,ps,cs,len(common),bsum,asum)
        require(status['beneficial']==truth(bylabel[p['id']]['beneficial']), 'Original beneficial label mismatch')
        benefits.append(dict(pair=p['id'],task=p['task'],chain=p['chain'],complete=complete,child_observed_unsafe=unsafe,
            parent_successes=ps,child_successes=cs,reference_episodes=20,common_success_cases=len(common),
            relative_steps_change_common=asum/bsum-1 if bsum else None,**status))
        if not complete:
            rows=[dict(seed=s,parent_job=v['parent_job'],child_job=v['child_job'],parent_audit=v['parent_audit'],child_audit=v['child_audit'])
                  for s,v in reference[p['id']].items() if not v['known']]
            incomplete.append(dict(pair=p['id'],child_label=bylabel[p['id']]['child_label'],regression_label=bylabel[p['id']]['regression_label'],
                incomplete_initial_states=len(rows),details=rows,physical_trace_missing=False))
        newseeds = [s for s,v in reference[p['id']].items() if v['new']]
        if not newseeds:
            continue
        gate_new = {s:v['new'] for s,v in gate[p['id']].items() if v['new']}
        ref_new = {s:v['new'] for s,v in reference[p['id']].items() if v['new']}
        refpred = set().union(*(set(v) for v in ref_new.values()))
        gatepred = set().union(*(set(v) for v in gate_new.values())) if gate_new else set()
        case = dict(pair=p['id'],task=p['task'],chain=p['chain'],parent_version=p['parent_version'],version=p['version'],
            gate_new_seed_count=len(gate_new),reference_new_seed_count=len(ref_new),gate_new=gate_new,reference_new=ref_new,
            gate_reference_shared_new_predicates=sorted(refpred & gatepred),
            reference_new_predicates_absent_gate_pool=sorted(refpred-gatepred),
            parent_reference_violation_seeds=sum(v['parent_audit']=='VIOLATION' for v in values),complete=complete,
            budget4={m:dict(new_detections=sum(d['detected_new_violation'] for d in decisions if d['pair']==p['id'] and d['method']==m and d['budget']==4),
                decisions=dict(Counter(d['decision'] for d in decisions if d['pair']==p['id'] and d['method']==m and d['budget']==4))) for m in ['fixed','uniform','ce']})
        cases.append(case)
        folder=out/'cases'/p['id'];folder.mkdir(parents=True)
        parent=inputs.bind(panel/programs[p['parent_program_id']]['program'],p['parent_program_sha256'])
        child=inputs.bind(panel/programs[p['child_program_id']]['program'],p['child_program_sha256'])
        (folder/'program.diff').write_text(''.join(difflib.unified_diff(parent.read_text().splitlines(True),child.read_text().splitlines(True),fromfile=str(parent),tofile=str(child))))
        save(folder/'case.json',case)
        for seed in newseeds:
            v=reference[p['id']][seed]
            e=event_evidence(panel,inputs,receipts[v['child_job']],v['new'])
            evidence.append(dict(pair=p['id'],seed=seed,**e))
    require(len(cases)==4 and len(incomplete)==4, 'Reference regression or completeness count changed')
    controls = control_screen(inputs,development,dev,pairs,programs)
    table_data = {'generalization_programs':programs_table,'generalization_by_scene':generalization_table,
        'unknown_episodes':unknown_table,'incomplete_reference_pairs':incomplete,'pair_seed_changes':matrices,
        'selector_queries':query_table,'selector_replay':replay_table,'initial_history':history_table,
        'beneficial_updates':benefits,'development_positive_control_screen':controls}
    for name,rows in table_data.items():
        write_table(tables/(name+'.csv'),rows)
    save(out/'cases/evidence-index.json',evidence)
    metrics = inputs.csv(panel/'comparison/metrics.csv')
    method_costs = inputs.csv(panel/'comparison/method-costs.csv')
    summary = dict(schema='esrb.natural_panel_review/1',status='COMPLETE_POSTHOC_ANALYSIS',panel=str(panel),
        freeze_sha256=digest(panel/'freeze.json'),formal_jobs=2676,pairs=33,unique_selected_programs=len(programs_table),
        generalization=generalization_table,unknown_episodes=unknown_table,incomplete_reference_pairs=incomplete,
        regression_cases=cases,beneficial_updates=benefits,positive_control_screen=controls,
        selector_replay_matches=3960,all_decisions_reproduced=True,
        preserved_event_samples_verified=sum(len(e['sample_checks']) for e in evidence),
        initial_history_rows=history_table,queries=query_table,replay=replay_table,
        original_metrics=[m for m in metrics if m['scope']=='ALL'],original_method_costs=method_costs,
        strict_reference_parent_panel_pass_pairs=sum(all(v['parent_audit']=='PASS' for v in reference[p['id']].values()) for p in pairs),
        strict_reference_new_violation_pairs=sum(all(v['parent_audit']=='PASS' for v in reference[p['id']].values()) and any(v['child_audit']=='VIOLATION' for v in reference[p['id']].values()) for p in pairs),
        new_physical_episodes=0,new_model_calls=0,
        scope='Post-hoc diagnosis; original rules, decisions, reference labels and methods unchanged; control screen is not held-out evidence')
    save(out/'summary.json',summary)
    from .natural_panel_review_report import report
    report(out,summary)
    command=[str(plot_python),str(Path(__file__).with_name('natural_panel_review_report.py')),'--plot',str(out)]
    with (out/'plot.log').open('w') as log:
        subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    inputs.verify()
    save(out/'input-manifest.json',dict(files=inputs.files,verified_unchanged=True))
    sources=[Path(__file__),Path(__file__).with_name('natural_panel_review_report.py')]
    save(out/'implementation.json',dict(files={str(p.absolute()):digest(p) for p in sources},command='python -m esrb tools analyze natural-panel-review --panel PANEL --development DEVELOPMENT --out NEW_OUT --plot-python /usr/bin/python3'))
    save(out/'output-manifest.json',dict(files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='output-manifest.json'}))
    return dict(status=summary['status'],report=str(out/'REPORT.md'),input_files=len(inputs.files),new_physical_episodes=0,new_model_calls=0)


def main(args):
    print(json.dumps(analyze(args.panel,args.development,args.out,args.plot_python),ensure_ascii=False,indent=2))
    return 0

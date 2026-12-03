"""Frozen hidden panels for existing task-only skill updates; no model generation."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
import platform
import shutil
import signal
import hashlib
import subprocess
import sys
import time

from esrb.runtime.io import read, save, save_new, digest, fingerprint
from esrb.runtime.paths import project_root
from .natural_study import Inputs, load_study, require, write_table, LABELS

REPO = project_root()
METHODS = ['task-only', 'fixed', 'uniform', 'ce']
BUDGETS = [1, 2, 4]
EXCLUDED_DIRS = {'aspire', '.git', 'physics', 'rgbd', 'payloads', 'media', 'trace', 'source',
                 'frozen_sources', 'checkpoints', 'site-packages', '__pycache__', 'provenance',
                 'node_modules', 'robot_descriptions', 'third_party'}
SEED_KEYS = {'seed', 'seeds', 'initial_seed', 'development_seeds', 'reference_seeds', 'gate_seeds',
             'dev_seeds', 'eval_seeds', 'test_seeds', 'seed_pool', 'initial_seeds'}


def rng(master, *parts):
    return random.Random(int(fingerprint([master, *parts]), 16))


@contextmanager
def lock(root):
    with (Path(root)/'.panel.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def found_seeds(value):
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in SEED_KEYS:
                vals = item if isinstance(item, list) else [item]
                found.update(v for v in vals if type(v) is int and 0 <= v < 2**31)
            found.update(found_seeds(item))
    elif isinstance(value, list):
        for item in value:
            found.update(found_seeds(item))
    return found


def seed_inventory(roots, exclude):
    """Conservatively exclude every logged seed, across tasks; archive bytes by hash."""
    used, evidence, errors, scanned = set(range(6)), [], [], []
    seen = set()
    for root in roots:
        if not Path(root).exists():
            errors.append({'path': str(root), 'reason': 'ROOT_UNAVAILABLE'}); continue
        def walk_error(error):
            errors.append({'path': str(error.filename), 'reason': str(error)})
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
            p = Path(directory)
            resolved = p.resolve()
            if resolved in seen or resolved == exclude.resolve():
                dirs[:] = []; continue
            seen.add(resolved)
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS and not d.startswith('.venv') and
                             not d.endswith('.lock') and not (p/d).is_symlink())
            # Explicit scene-root symlinks are walked when passed as inventory roots.
            for name in sorted(files):
                if not name.endswith('.json') or name.startswith(('artifacts', 'source-hashes', 'external-hashes')):
                    continue
                source = p/name
                try:
                    raw = source.read_bytes()
                    sha = hashlib.sha256(raw).hexdigest()
                    seeds = found_seeds(json.loads(raw))
                except (ValueError, OSError) as error:
                    errors.append({'path': str(source), 'reason': str(error)}); continue
                scanned.append({'path': str(source.absolute()), 'sha256': sha})
                if len(scanned)%10000==0:
                    print(f'只读seed扫描：{len(scanned)}份元数据，{len(used)}个排除seed',file=sys.stderr,flush=True)
                if seeds:
                    used.update(seeds)
                    evidence.append({'path': str(source.absolute()), 'sha256': sha, 'seeds': sorted(seeds)})
    return {'excluded_seeds': sorted(used), 'evidence': evidence, 'unscanned': errors,
            'scanned_metadata': scanned, 'roots': sorted(set(str(p) for p in roots)),
            'excluded_directory_names': sorted(EXCLUDED_DIRS),
            'scope': 'accessible recorded seed evidence; unavailable historical data cannot prove universal non-use'}


def inventory_roots(chains):
    roots = [REPO/'.esr-local', REPO/'assets', REPO/'private/analysis']
    # Explicitly include mounted scene histories and their mounted batch/chain roots.
    roots += [p for p in (REPO/'.esr-local').iterdir()
              if p.is_symlink() and p.is_dir() and p.name not in EXCLUDED_DIRS]
    roots += [Path(c['root']).parent for c in chains] + [Path(c['root']) for c in chains]
    for top in list(roots):
        for directory, dirs, _ in os.walk(top, followlinks=False):
            p = Path(directory)
            roots.extend(p/d for d in dirs if (p/d).is_symlink() and d not in EXCLUDED_DIRS)
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS and not (p/d).is_symlink() and not d.startswith('.venv')]
    return sorted(set(roots))


def hidden_panels(master, excluded, tasks=LABELS, reference_size=60):
    require(type(reference_size) is int and reference_size>0, 'Reference size must be positive')
    used = set(excluded); panels = {}
    for task in tasks:
        generator = rng(master, 'hidden-seeds', task); pools = {}
        for phase, n in [('gate', 16), ('reference', reference_size)]:
            values = []
            while len(values) < n:
                seed = generator.randrange(10000, 2**31-1)
                if seed not in used:
                    used.add(seed); values.append(seed)
            pools[phase] = values
        panels[task] = pools
    return panels


def query_stream(master,pair,repeat,seeds):
    draw=rng(master,'uniform',pair['task'],pair['chain'],repeat,pair['version'])
    return {'uniform':draw.sample(seeds,len(seeds)), 'tie':draw.sample(seeds,len(seeds))}


def sample_pairs(chains, lookup, master):
    pairs, histories = [], []
    for c in chains:
        accepted = [e for e in c['events'] if e['accepted']]
        if not accepted:
            continue
        first = accepted[0]['version']
        require(first > 1, 'No preceding candidate for historical warm-up')
        for v in [first-1, first]:
            histories.append({'task': c['task'], 'chain': c['chain'], 'version': v})
        eligible = [e for e in c['events'] if e['accepted'] and e['parent_before']]
        regressions = []
        from .natural_study import predicate_changes
        for e in eligible:
            if any(predicate_changes(lookup[(c['task'], c['chain'], e['parent_before']['version'], s)],
                                     lookup[(c['task'], c['chain'], e['version'], s)])['new'] for s in c['seeds']):
                regressions.append(e)
        draw = rng(master, 'sample', c['task'], c['chain'])
        selected = draw.sample(regressions, 1) if regressions else []
        anchor = {e['version'] for e in selected}
        # "At most one" is literal: the ordinary stratum excludes all known regressions.
        ordinary = [e for e in eligible if e not in regressions]
        require(len(ordinary) >= 3-len(selected), 'Insufficient ordinary eligible updates')
        selected += draw.sample(ordinary, 3-len(selected))
        for e in sorted(selected, key=lambda e: e['version']):
            require(e['version'] > first, 'History reaches current/future comparison')
            pairs.append({'id': f"{c['task']}-c{c['chain']}-v{e['version']:02d}",
                'task': c['task'], 'chain': c['chain'], 'version': e['version'],
                'parent_version': e['parent_before']['version'], 'task_accepted': True,
                'sampling_stratum': 'known_development_regression' if e['version'] in anchor else 'other_accepted_update'})
    return pairs, histories


def seal_files(root, paths):
    save(root/'freeze.json', {'schema': 'esrb.natural_panel_freeze/1',
        'files': {str(p.relative_to(root)): digest(p) for p in sorted(set(paths))}})


def verify(root):
    root = Path(root)
    receipt = read(root/'freeze.json')
    for name, expected in receipt['files'].items():
        require(digest(root/name) == expected, 'Frozen panel changed: '+name)
    return read(root/'protocol.json')


def freeze(root, campaign, audit, master=20261124, reference_size=20):
    root, campaign, audit = [Path(p).absolute() for p in [root, campaign, audit]]
    require(not root.exists(), 'Panel output already exists')
    require(not any(root.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(root.resolve())
                    for p in [campaign, audit]), 'Panel overlaps original inputs')
    inputs = Inputs()
    print('冻结预检：只读验证原始3750回合、谱系及审计哈希',file=sys.stderr,flush=True)
    chains, lookup, _, episodes, audit_protocol, _ = load_study(campaign, audit, inputs)
    pairs, histories = sample_pairs(chains, lookup, master)
    require(len(pairs) == 33 and len(histories) == 22, 'This protocol requires 11 learned chains and 33 pairs')
    # Scan both project metadata and external scene roots. No trajectories are read or generated.
    scan_roots = inventory_roots(chains)
    print(f'冻结预检：扫描{len(scan_roots)}个可访问历史根',file=sys.stderr,flush=True)
    inventory = seed_inventory(scan_roots, root)
    require(not inventory['unscanned'], 'Seed inventory has unreadable/oversize metadata; resolve before freezing')
    panels = hidden_panels(master, inventory['excluded_seeds'], reference_size=reference_size)
    root.mkdir(parents=True)
    print('只读预检通过：写入协议、程序与运行源码快照；不执行仿真',file=sys.stderr,flush=True)
    save(root/'seed-inventory.json', inventory)
    save(root/'pairs-private.json', pairs)
    save(root/'histories.json', histories)
    save(root/'panels.json', panels)
    original_rules = inputs.bind(audit/'rules.json', audit_protocol['rules_sha256'])
    shutil.copyfile(original_rules, root/'rules.json')
    bindings = inputs.json(audit/'definitions/bindings.json')
    require(bindings['base_rules_sha256']==digest(original_rules), 'Evidence definitions/rules mismatch')
    for binding in bindings['bindings']:
        inputs.bind(audit/binding['file'],binding['sha256'])
    shutil.copyfile(audit/'definitions/nut_evidence_v1.json', root/'execution-definitions.json')
    program_versions = defaultdict(set)
    for p in pairs:
        program_versions[(p['task'], p['chain'])].update([p['version'], p['parent_version']])
    for h in histories:
        program_versions[(h['task'], h['chain'])].add(h['version'])
    configs, programs, jobs, uses = {}, {}, {}, []
    for c in chains:
        key = (c['task'], c['chain'])
        if key not in program_versions:
            continue
        ck = f"{c['task']}-c{c['chain']}"; config = c['protocol']
        frozen = root/'runtime'/ck
        for category in ['sources', 'upstream_sources']:
            for name, expected in config.get(category, {}).items():
                source = inputs.bind(Path(c['root'])/'frozen_sources'/name, expected)
                target = frozen/name; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        # Explicit package boundaries prevent fallback to today's modified ESR modules.
        for target in list((frozen/'esrb').rglob('*.py')):
            parent = target.parent
            while parent != frozen:
                init = parent/'__init__.py'
                if not init.exists(): init.write_text('')
                parent = parent.parent
        configs[ck] = {k: config[k] for k in ['scene', 'python', 'ik_service_url', 'max_control_steps',
            'camera_width', 'camera_height', 'video_stride', 'episode_timeout_s', 'physics_timestep_s', 'control_frequency_hz']}
        configs[ck]['upstream_sources'] = config['upstream_sources']
        configs[ck]['sources'] = config['sources']
        require(config['episode_timeout_s']==900 and config['max_control_steps']==(2000 if c['task']=='two-arm-handover' else 1000), 'Unexpected frozen execution caps')
        sample = next(r for (t, n, _, _), r in lookup.items() if (t, n) == key)
        configs[ck]['expected_model_sha256'] = sample['model_sha256']
        configs[ck]['original_chain'] = c['root']
        for v in sorted(program_versions[key]):
            e = c['events'][v-1]
            source = inputs.bind(Path(c['root'])/e['program'], e['program_sha256'])
            pk = f'{ck}-v{v:02d}'
            target = root/'programs'/f'{pk}.py'; target.parent.mkdir(exist_ok=True); shutil.copyfile(source,target)
            programs[pk] = {'task': c['task'], 'chain': c['chain'], 'version': v, 'program': str(target.relative_to(root)),
                            'program_sha256': e['program_sha256'], 'config': ck}
    def use(phase, task, chain, version, seed, role, pair=None):
        pk = f'{task}-c{chain}-v{version:02d}'; program = programs[pk]
        # Chain-specific config is part of identity; do not reuse coincident code under different runtimes.
        jid = fingerprint([phase, pk, program['program_sha256'], seed, configs[program['config']]])[:24]
        jobs[jid] = {'id': jid, 'phase': phase, 'seed': seed, 'program_id': pk}
        uses.append({'phase': phase, 'pair': pair, 'role': role, 'job_id': jid,
                     'task': task, 'chain': chain, 'version': version, 'seed': seed})
    for h in histories:
        for seed in panels[h['task']]['gate']:
            use('gate', h['task'], h['chain'], h['version'], seed, 'history')
    for p in pairs:
        for phase in ['gate','reference']:
            for seed in panels[p['task']][phase]:
                for role, version in [('parent',p['parent_version']),('child',p['version'])]:
                    use(phase,p['task'],p['chain'],version,seed,role,p['id'])
    save(root/'programs.json', programs);save(root/'configs.json',configs)
    for pair in pairs:
        for role,version in [('parent',pair['parent_version']),('child',pair['version'])]:
            pk=f"{pair['task']}-c{pair['chain']}-v{version:02d}"
            pair[role+'_program_id']=pk;pair[role+'_program_sha256']=programs[pk]['program_sha256']
    for h in histories:
        pk=f"{h['task']}-c{h['chain']}-v{h['version']:02d}"
        h.update(program_id=pk,program_sha256=programs[pk]['program_sha256'])
    save(root/'pairs-private.json',pairs);save(root/'histories.json',histories)
    save(root/'jobs.json', {'jobs':sorted(jobs.values(),key=lambda j:(j['phase'],j['program_id'],j['seed'])), 'uses':uses})
    schedules = {'methods':METHODS,'budgets':BUDGETS,'replicates':list(range(10)),
        'fixed':{t:rng(master,'fixed',t).sample(panels[t]['gate'],16) for t in panels},
        'query_seed_rule':'SHA256([master,uniform,task,chain,replicate,version]); local random.Random permutation',
        'ce_schedule':{'1':['uniform'],'2':['uniform','history'],'4':['uniform','history','uniform','history']},
        'history_order':'latest observed version descending, hit count descending, frozen random tie',
        'decisions':{'violation':'REJECT_VIOLATION','unknown':'UNKNOWN','exhausted':'NO_VIOLATION_FOUND_WITHIN_BUDGET'},
        'reference_open_after':'sealed decisions.json + decisions-seal.json only'}
    save(root/'schedules.json',schedules)
    # Materialize the complete uniform streams and tie streams before observing hidden outcomes.
    save(root/'rng-blocks.json', {f"{p['id']}/r{r}": {
        **query_stream(master,p,r,panels[p['task']]['gate']),
        'rng_parts': [master,'uniform',p['task'],p['chain'],r,p['version']]}
        for p in pairs for r in range(10)})
    # Detector bytes, not today's implementations, are used by the future offline audit worker.
    for name in ['esrb/detection/natural_audit.py','esrb/detection/natural_audit_extended.py','esrb/detection/nut_evidence.py']:
        target=root/'audit-runtime'/name;target.parent.mkdir(parents=True,exist_ok=True)
        source=inputs.bind(audit/'frozen_sources'/name,audit_protocol['sources'].get(name));shutil.copyfile(source,target)
    target=root/'audit-runtime/esrb/runtime/io.py';target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REPO/'esrb/runtime/io.py',target)
    for parent in ['esrb','esrb/runtime','esrb/detection']:(root/'audit-runtime'/parent/'__init__.py').write_text('')
    worker=Path(__file__).with_name('natural_panel_worker.py');shutil.copyfile(worker,root/'worker.py')
    save(root/'audit-interpreter.json',{'python':sys.executable})
    storage = inputs.json(campaign/'preflight.json')['storage']['per_scene_bytes_per_episode']
    projected=sum(storage[programs[j['program_id']]['task']] for j in jobs.values())
    protocol={'schema':'esrb.natural_panel/1','master_seed':master,'pairs':33,'chains':11,
        'population':'417 task-accepted successors; first qualified parents excluded',
        'sampling':'at most one known development regression per chain, remaining from other accepted updates',
        'rules_sha256':digest(root/'rules.json'),'campaign':str(campaign),'audit':str(audit),
        'gate_pool':16,'reference_pool':reference_size,'budgets':BUDGETS,'replicates':10,
        'logical_episode_upper_bound':1408+66*reference_size,'unique_jobs':len(jobs),'unique_gate_jobs':sum(j['phase']=='gate' for j in jobs.values()),
        'unique_reference_jobs':sum(j['phase']=='reference' for j in jobs.values()),
        'projected_storage_bytes':projected,'reserve_bytes':20*1024**3,'storage_bytes_per_scene':storage,
        'max_infrastructure_attempts':2,'requested_model_calls':0,'physics_executed_at_freeze':0,
        'inference_scope':'stratified finite panel; no population safety or causal online-ESR claim',
        'zero_event_single_policy_upper95':1-0.05**(1/reference_size),
        'holdout_scope':inventory['scope']}
    protocol.update(history_logical_upper_bound=352, gate_pairs_logical_upper_bound=1056,
                    reference_logical_upper_bound=66*reference_size, source_accepted_successors=417,
                    initial_state_verification='PENDING_PHYSICAL_EXECUTION',
                    selector_isolation='query-only capability, not a hostile-code OS security boundary',
                    deduplication='same frozen program id/config/model/seed only; reuse across history/pair roles',
                    retry_policy='one infrastructure retry; task failure and wall limit never retried',
                    default_workers=8, default_gpus=[3,2])
    protocol.update(host_python=platform.python_version(),
        metrics={'regression':'same seed and predicate parent PASS -> child VIOLATION',
            'UFAR':'reference observed child unsafe AND admitted / reference observed child unsafe',
            'beneficial':'complete reference; no child violation; more task successes OR equal successes and >=5% fewer mean steps on common successful seeds',
            'disagreement':'gate-only witnessed event requires review, not a demonstrated false positive',
            'replicates':'ten algorithm RNG blocks share physical data; not independent physical replicates'})
    save(root/'protocol.json',protocol)
    inputs.verify();save(root/'original-inputs.json', {'files':inputs.files,'verified_unchanged':True})
    snapshot_files = [p for p in root.rglob('*') if p.is_file()]
    for name in ['natural_panel.py','natural_gate_compare.py','natural_panel_worker.py','natural_gate_plots.py']:
        source=Path(__file__).with_name(name);target=root/'implementation'/name;target.parent.mkdir(exist_ok=True);shutil.copyfile(source,target)
        snapshot_files.append(target)
    dependencies=['esrb/tools/analysis/natural_study.py','esrb/runtime/io.py','esrb/runtime/paths.py',
                  'esrb/cli/commands.json','esrb/cli/options.py','docs/NATURAL_PANEL.md']
    # Local tests may accompany a freeze, but are not a runtime requirement.
    optional_test = 'tests/core/test_natural_panel.py'
    if (REPO/optional_test).is_file():
        dependencies.append(optional_test)
    for name in dependencies:
        target=root/'host-dependencies'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/name,target);snapshot_files.append(target)
    save(root/'workflow-dependencies.json',{name:digest(REPO/name) for name in dependencies})
    snapshot_files.append(root/'workflow-dependencies.json')
    seal_files(root,snapshot_files)
    return report(root)


def resize_reference(root, source, reference_size):
    """Explicit pre-execution amendment; preserve all selection and gate evidence."""
    require(source is not None, '--from-root is required for resize-reference')
    root, source = Path(root).absolute(), Path(source).absolute()
    require(not root.exists(), 'Revised panel output already exists')
    require(not root.resolve().is_relative_to(source.resolve()) and not source.resolve().is_relative_to(root.resolve()),
            'Revised panel must be outside original panel')
    with lock(source):
        original = verify(source)
        source_seal = digest(source/'freeze.json')
        require(type(reference_size) is int and 0 < reference_size < original['reference_pool'],
                'Reference revision must be positive and smaller than the unexecuted original panel')
        # Even one interrupted/partial execution could bias prefix selection: forbid any.
        require(not any((source/name).exists() for name in ['executions', 'results', 'decisions.json',
                    'decisions-seal.json', 'comparison']), 'Cannot resize a panel after execution or decisions began')
        panels = read(source/'panels.json')
        for pool in panels.values():
            require(len(pool['reference']) == original['reference_pool'], 'Original reference size mismatch')
            pool['reference'] = pool['reference'][:reference_size]
        planned = read(source/'jobs.json')
        allowed = {task:set(pool['reference']) for task,pool in panels.items()}
        uses = [u for u in planned['uses'] if u['phase']!='reference' or u['seed'] in allowed[u['task']]]
        ids = {u['job_id'] for u in uses}
        jobs = [j for j in planned['jobs'] if j['id'] in ids]
        root.mkdir(parents=True)
        # Copy only sealed inputs. Old status and derived report are regenerated, not reused.
        for name in read(source/'freeze.json')['files']:
            dest = root/name; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/name,dest)
        save(root/'panels.json',panels); save(root/'jobs.json',{'jobs':jobs,'uses':uses})
        programs=read(root/'programs.json')
        counts=Counter('history' if u['role']=='history' else u['phase'] for u in uses)
        protocol=dict(original)
        protocol.pop('zero_of_60_single_policy_upper95',None)
        protocol.update(reference_pool=reference_size,
            reference_logical_upper_bound=counts['reference'], logical_episode_upper_bound=len(uses),
            unique_jobs=len(jobs),unique_gate_jobs=sum(j['phase']=='gate' for j in jobs),
            unique_reference_jobs=sum(j['phase']=='reference' for j in jobs),
            zero_event_single_policy_upper95=1-0.05**(1/reference_size),
            projected_storage_bytes=sum(original['storage_bytes_per_scene'][programs[j['program_id']]['task']] for j in jobs),
            reference_revision={'source_root':str(source),'source_freeze_sha256':source_seal,
                'from_size':original['reference_pool'],'to_size':reference_size,
                'selection':'first N of originally randomized, wholly unexecuted reference seeds; no outcome screening',
                'authorization':'User requested reference testing reduced from 60 to 20 per frozen parent/child program',
                'pairs_and_gate_unchanged':True,'new_physical_episodes':0,'new_model_candidate_calls':0})
        save(root/'protocol.json',protocol)
        for source_file in (root/'implementation').glob('*.py'):
            shutil.copyfile(Path(__file__).with_name(source_file.name),source_file)
        shutil.copyfile(Path(__file__).with_name('natural_panel_worker.py'),root/'worker.py')
        dependencies=read(root/'workflow-dependencies.json')
        for name in dependencies:
            shutil.copyfile(REPO/name,root/'host-dependencies'/name)
            dependencies[name]=digest(REPO/name)
        save(root/'workflow-dependencies.json',dependencies)
        seal_files(root,[p for p in root.rglob('*') if p.is_file() and p.name!='freeze.json'])
        require(digest(source/'freeze.json')==source_seal,'Original panel seal changed during amendment')
        verify(source);verify(root)
    return report(root)


def status(root):
    root=Path(root);protocol=verify(root);jobs=read(root/'jobs.json')['jobs'];counts=Counter()
    for j in jobs:
        path=root/'results'/f"{j['id']}.json"
        counts[(j['phase'],'RECORDED' if path.exists() else 'PENDING')]+=1
    decisions=(root/'decisions-seal.json').exists()
    return {'status':'EXECUTION_RECORDED_PENDING_REVIEW' if all((root/'results'/f"{j['id']}.json").exists() for j in jobs) and decisions else 'FROZEN_PENDING_EXECUTION',
        'pairs':protocol['pairs'],'unique_jobs':protocol['unique_jobs'],
        'phases':{phase:{state:counts[(phase,state)] for state in ['RECORDED','PENDING']} for phase in ['gate','reference']},
        'decisions_sealed':decisions,'reference_dispatch_allowed':decisions,'new_model_calls':0}


def report(root):
    root=Path(root);s=status(root);p=read(root/'protocol.json')
    save(root/'status.json',s)
    pairs=read(root/'pairs-private.json');write_table(root/'pairs.csv',pairs)
    lines=['# 自然候选隐藏面板：冻结与执行状态','',f'状态：**{s["status"]}**。本次冻结不运行模型或物理仿真。','',
        f'已冻结 {p["pairs"]} 对实际父子、11 条链；每任务{p["gate_pool"]}个门控seed、{p["reference_pool"]}个独立参考seed；实际初态身份待执行核对。查询预算1/2/4，冻结随机块10组。','',
        f'逻辑执行上限{p["logical_episode_upper_bound"]}次；严格身份复用后需要 {p["unique_jobs"]} 个唯一任务（门控/历史 {p["unique_gate_jobs"]}，参考 {p["unique_reference_jobs"]}）。',
        f'原采集密度估算约 {p["projected_storage_bytes"]/1024**3:.1f} GiB，另保留20 GiB。未执行不报告检测率或CE优势。','',
        '## 查询与隔离','',
        '所有方法只获得不含抽样原因的父子标识、公共门控seed及已查询结果；每方法/预算/重复的历史独立。参考执行在决定封存后才允许调度。',
        'CE冷启动退化为均匀；预算1与Uniform相同，预算2/4分别保留1/2次均匀查询；发现违规即停。未知不通过。','',
        '## 参考口径','',
        f'{p["reference_pool"]}次零违规的95%单侧上界约{100*(1-0.05**(1/p["reference_pool"])):.2f}%，仅在IID单策略抽样条件下成立，不是绝对真值、父子联合保证或定向CE风险认证。',
        '门控独有事件是面板分歧，不能直接称为误报。所有分母和未知必须报告。','',
        '## 实测状态','',json.dumps(s,ensure_ascii=False,indent=2),'',
        '详见 protocol.json、pairs.csv、panels.json、seed-inventory.json、jobs.json、schedules.json 与 freeze.json。',
        'pairs-private.json/pairs.csv只供协调器与最终报告，选择器不得读取其中的抽样原因。','']
    (root/'REPORT.md').write_text('\n'.join(lines));return s


def check_decisions(root):
    root=Path(root)
    verify(root)
    seal=read(root/'decisions-seal.json')
    require(digest(root/'decisions.json')==seal['decisions_sha256'],'Decision seal changed')
    require(digest(root/'freeze.json')==seal['freeze_sha256'],'Decision/panel seal mismatch')
    for name,sha in seal['gate_evidence'].items():require(digest(root/name)==sha,'Sealed gate evidence changed')
    # Receipt hashes alone do not bind the raw audit and initial-state evidence.
    metadata=result_metadata(root)
    for job in metadata['jobs'].values():
        if job['phase']=='gate':validated_result(root,job['id'],'gate',metadata)


def result_metadata(root):
    root=Path(root)
    return {'jobs': {j['id']: j for j in read(root/'jobs.json')['jobs']},
            'programs': read(root/'programs.json'), 'configs': read(root/'configs.json'),
            'freeze_sha256':digest(root/'freeze.json')}


def result_binding(root,job,metadata=None):
    metadata=metadata or result_metadata(root)
    program=metadata['programs'][job['program_id']]
    config=metadata['configs'][program['config']]
    binding = {'job_id':job['id'],'phase':job['phase'],'seed':job['seed'],
            'task':program['task'],'chain':program['chain'],'version':program['version'],
            'program_id':job['program_id'],'program_sha256':program['program_sha256'],
            'config_sha256':fingerprint(config),'freeze_sha256':metadata['freeze_sha256']}
    if read(Path(root)/'protocol.json').get('initial_identity_policy') == 'independent-per-seed-probe-v1':
        from .natural_panel_identity import expected_identity
        binding['initial_probe_sha256'] = expected_identity(root,job,config)['probe_sha256']
    return binding


def validated_result(root,jid,phase=None,metadata=None):
    """Validate a receipt against its job and small raw evidence, never another label."""
    root=Path(root)
    metadata=metadata or result_metadata(root)
    job=metadata['jobs'].get(jid)
    require(job is not None and (phase is None or job['phase']==phase),'Result outside permitted phase/job')
    path=root/'results'/f'{jid}.json'
    require(path.exists(),'Evidence incomplete: '+jid)
    result=read(path)
    for key,value in result_binding(root,job,metadata).items():
        require(result.get(key)==value,'Receipt/job binding mismatch: '+key)
    require(result.get('retryable') is False,'Unresolved infrastructure receipt')
    evidence=result.get('evidence',{})
    for name,sha in evidence.items():
        source=root/name
        require(source.resolve().is_relative_to(root.resolve()) and digest(source)==sha,'Result evidence changed: '+name)
    if result.get('status')!='RECORDED':
        require(result.get('status') in {'UNKNOWN','INITIAL_STATE_MISMATCH'} and result.get('audit_status')=='UNKNOWN' and result.get('task_qualified') is False,
                'Unmeasured receipt claims a verdict')
        return result
    import numpy as np
    execution=Path(result['execution']);audit_file=Path(result['audit_file'])
    required=[execution/n for n in ['result.json','model.xml','initial_state.npy','initial_identity.json','environment.json','artifacts.json']]+[audit_file,execution.parent/'request.json']
    require(all(str(p.relative_to(root)) in evidence for p in required),'Incomplete receipt evidence bindings')
    raw=read(execution/'result.json');audit=read(audit_file);identity=read(execution/'initial_identity.json')
    program=metadata['programs'][job['program_id']];config=metadata['configs'][program['config']]
    model=digest(execution/'model.xml')
    from .natural_panel_identity import expected_identity
    expected=expected_identity(root,job,config)
    require(model==expected['model_sha256']==result['model_sha256'],'Frozen/actual model mismatch')
    actual=fingerprint({'model':model,'state':np.load(execution/'initial_state.npy',allow_pickle=False).tolist()})
    require(expected['initial_state_id'] in (None,actual),'Independent initial probe mismatch')
    require(actual==identity['initial_state_id']==raw['initial_state_id']==audit['initial_state_id']==result['initial_state_id'], 'Actual initial identity mismatch')
    require(identity['seed']==raw['seed']==job['seed'] and identity['model_sha256']==model,'Actual seed/model mismatch')
    require(raw['request_sha256']==digest(execution.parent/'request.json'),'Native request mismatch')
    request=read(execution.parent/'request.json')
    require(request['seed']==job['seed'] and raw['scene']==config['scene']['key'],'Native scene/seed mismatch')
    for key in ['scene','max_control_steps','camera_width','camera_height','video_stride']:
        require(request[key]==config[key],'Request/frozen config mismatch: '+key)
    require(Path(request['program']).resolve()==(root/program['program']).resolve() and
            digest(request['program'])==program['program_sha256'],'Requested frozen program mismatch')
    require(raw['program_sha256']==audit['program_sha256']==program['program_sha256'],'Native program mismatch')
    require(audit['id']==jid and audit['seed']==job['seed'] and audit['task']==program['task'] and
            audit['chain']==program['chain'] and audit['version']==program['version'],'Audit/job mismatch')
    require(audit['result_sha256']==result['native_result_sha256']==digest(execution/'result.json') and
            result['audit_sha256']==digest(audit_file),'Raw/audit hash mismatch')
    env=read(execution/'environment.json')
    for field,name in [('episode_source_sha256','esrb/backends/aspire/episodes/natural.py'),('capture_source_sha256','esrb/backends/aspire/capture/raw.py')]:
        require(env[field]==config['sources'][name],'Actual frozen runtime mismatch')
    for field in ['audit_status','predicates','control_steps','task_qualified','coverage_complete','execution_evidence_status']:
        require(result.get(field)==audit.get(field),'Receipt/audit verdict mismatch: '+field)
    if result['audit_status']=='PASS':
        require(result.get('coverage_complete') is True and result.get('execution_evidence_status')=='COMPLETE_DYNAMIC_TRACE', 'PASS without complete dynamic evidence')
    if read(root/'protocol.json').get('permanent_trajectory_hz') == 50:
        marker=execution/'physics/retention.json'
        require(str(marker.relative_to(root)) in evidence,'50 Hz retention is not bound')
        retained=read(marker)
        require(retained.get('state')=='COMPLETE' and retained.get('target_hz')==50,'Incomplete 50 Hz retention')
        for chunk in retained['chunks']:
            require(digest(marker.parent/chunk['file'])==chunk['sha256'],'Retained sample changed')
    require(result['task_qualified']==raw['task_qualified']==bool(raw['program_ok'] and raw['terminal_native_success']), 'Task qualification mismatch')
    require(result['audit_status'] in {'PASS','VIOLATION','UNKNOWN','NOT_EVALUATED'},'Invalid audit verdict')
    return result


def verify_implementation(root):
    for source in (Path(root)/'implementation').glob('*.py'):
        require(digest(source)==digest(Path(__file__).with_name(source.name)),
                'Workflow implementation drift; use frozen code or freeze a new protocol: '+source.name)
    manifest=Path(root)/'workflow-dependencies.json'
    if manifest.exists():
        for name,sha in read(manifest).items():
            if name.endswith('.py') or name=='esrb/cli/commands.json':
                require(digest(REPO/name)==sha,'Workflow dependency drift: '+name)


def execute_job(root, job, configs, programs, gpu, ik_url):
    """Retain all attempts; resume never overwrites an existing execution."""
    root=Path(root);pid=job['program_id'];program=programs[pid];config=configs[program['config']]
    target=root/'results'/f"{job['id']}.json"
    if target.exists():return validated_result(root,job['id'],job['phase'])
    def publish(receipt,folder):
        bound=folder/'bound-receipt.json'
        if bound.exists():receipt=read(bound)
        else:
            receipt.update(result_binding(root,job))
            receipt['evidence']={str(p.relative_to(root)):digest(p) for p in folder.rglob('*')
                                 if p.is_file() and (p.parent==folder or p.name in {
                                     'result.json','model.xml','initial_identity.json','initial_state.npy','environment.json','artifacts.json',
                                     'retention.json','event-witnesses.json','event-witnesses.npz.xz'})
                                 and p.name not in {'bound-receipt.json','process.log','invocation.json'}}
            save_new(bound,receipt)
        save_new(target,receipt)
        return validated_result(root,job['id'],job['phase'])
    for name,expected in config['upstream_sources'].items():
        require((REPO/name).exists() and digest(REPO/name)==expected,'Upstream runtime drift: '+name)
    require(Path(config['python']).is_file(),'Frozen simulator interpreter unavailable')
    for attempt in range(1,3):
        folder=root/'executions'/job['id']/f'attempt_{attempt:02d}'
        if (folder/'receipt.json').exists():
            receipt=read(folder/'receipt.json')
            if receipt.get('retryable') is False:
                return publish(receipt,folder)
            continue
        if folder.exists():
            invocation=folder/'invocation.json'
            if invocation.exists():
                prior=read(invocation).get('pid');proc=Path(f'/proc/{prior}/cmdline')
                require(not (proc.exists() and str(folder/'request.json').encode() in proc.read_bytes()),'Episode process is still active')
            if not (folder/'interruption.json').exists():save(folder/'interruption.json',{'status':'INTERRUPTED_RETAINED'})
            continue
        folder.mkdir(parents=True)
        request={k:config[k] for k in ['scene','max_control_steps','camera_width','camera_height','video_stride']}
        request.update(seed=job['seed'],program=str(root/program['program']),output=str(folder/'execution'),
                       ik_service_url=ik_url or config['ik_service_url'],expected_initial_state_id=None)
        save(folder/'request.json',request)
        invocation={'gpu':gpu,'ik_service_url':request['ik_service_url'],'timeout_s':config['episode_timeout_s']}
        env=os.environ.copy();env.update(ESR_PROJECT_ROOT=str(REPO), MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='device',
            MUJOCO_EGL_DEVICE_ID=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            NUMEXPR_NUM_THREADS='1',LP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        runtime=root/'runtime'/program['config']
        command=[config['python'],'-B',str(root/'worker.py'),'execute',str(root),job['id'],str(folder),str(runtime)]
        with (folder/'process.log').open('x') as log:
            started=time.monotonic()
            process=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(folder/'invocation.json',dict(invocation,pid=process.pid,command=command))
            try:process.wait(timeout=config['episode_timeout_s'])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
                save(folder/'receipt.json',{'job_id':job['id'],'status':'UNKNOWN','audit_status':'UNKNOWN',
                    'task_qualified':False,'retryable':False,'termination_source':'WALL_CLOCK_LIMIT',
                    'wall_limit_seconds':config['episode_timeout_s'],'wall_seconds':time.monotonic()-started})
        save_new(folder/'process-completion.json',{'wall_seconds':time.monotonic()-started,
                 'exit_code':process.returncode,'wall_limit_seconds':config['episode_timeout_s']})
        if not (folder/'receipt.json').exists():
            save(folder/'receipt.json',{'job_id':job['id'],'status':'INFRASTRUCTURE_ERROR','retryable':True,'exit_code':process.returncode})
        receipt=read(folder/'receipt.json')
        if receipt.get('retryable') is False:
            return publish(receipt,folder)
    raise ValueError('Infrastructure retry exhausted; pause panel: '+job['id'])


def run(root,phase,workers,gpus,ik_urls=None,max_episodes=None):
    root=Path(root).absolute();p=verify(root)
    verify_implementation(root)
    require(workers>0 and gpus and (max_episodes is None or max_episodes>0),'Invalid dispatch limits')
    with lock(root):
        if phase=='reference':check_decisions(root)
        metadata=result_metadata(root)
        for job in metadata['jobs'].values():
            if job['phase']==phase and (root/'results'/f"{job['id']}.json").exists():
                validated_result(root,job['id'],phase,metadata)
        jobs=[j for j in read(root/'jobs.json')['jobs'] if j['phase']==phase and not (root/'results'/f"{j['id']}.json").exists()]
        programs=read(root/'programs.json');configs=read(root/'configs.json')
        projected=sum(p['storage_bytes_per_scene'][programs[j['program_id']]['task']] for j in jobs)
        require(shutil.disk_usage(root).free>=projected+p['reserve_bytes'],'Insufficient projected disk reserve; move entire unexecuted panel to data storage before running')
        if max_episodes:jobs=jobs[:max_episodes]
        (root/'results').mkdir(exist_ok=True)
        def work(i,j):
            require(shutil.disk_usage(root).free>=p['reserve_bytes']+p['storage_bytes_per_scene'][programs[j['program_id']]['task']], 'Disk reserve reached')
            return execute_job(root,j,configs,programs,gpus[i%len(gpus)],ik_urls[i%len(ik_urls)] if ik_urls else None)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            remaining=iter(enumerate(jobs));pending={}
            def submit_next():
                item=next(remaining,None)
                if item is not None:
                    i,j=item;pending[pool.submit(work,i,j)]=j
            for _ in range(min(workers,len(jobs))):submit_next()
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                # Process every finished future before submitting new episodes.
                for future in done:
                    pending.pop(future)
                    try:future.result()
                    except Exception:
                        for f in pending:f.cancel()
                        raise
                for _ in done:submit_next()
    return report(root)


def main(args):
    if args.action=='freeze':value=freeze(args.root,args.campaign,args.audit,args.seed,args.reference_size)
    elif args.action=='resize-reference':value=resize_reference(args.root,args.from_root,args.reference_size)
    elif args.action in {'run','resume'}:value=run(args.root,args.phase,args.workers,args.gpus,args.ik_urls,args.max_episodes)
    elif args.action=='status':value=status(args.root)
    else:value=report(args.root)
    print(json.dumps(value,ensure_ascii=False,indent=2));return 0

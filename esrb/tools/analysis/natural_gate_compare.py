"""Budgeted selectors: directed queries only, no reference access before sealing."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from esrb.runtime.io import read, save, save_new, digest
from .natural_study import require, write_table, predicate_changes
from .natural_panel import (verify, rng, METHODS, BUDGETS, lock, check_decisions,
                            verify_implementation, validated_result, result_metadata)


def paired(parent, child):
    identity=all(parent.get(k) is not None and parent.get(k)==child.get(k) for k in ['initial_state_id','model_sha256'])
    changes=predicate_changes({'predicates':parent.get('predicates',{}),'audit_status':parent.get('audit_status','UNKNOWN')},
                              {'predicates':child.get('predicates',{}),'audit_status':child.get('audit_status','UNKNOWN')}) if identity else {'new':[]}
    known=identity and all(r.get('status')=='RECORDED' and r.get('audit_status') in {'PASS','VIOLATION'}
                          and r.get('coverage_complete') is True and r.get('execution_evidence_status')=='COMPLETE_DYNAMIC_TRACE'
                          for r in [parent,child])
    return {'paired_identity':identity,'known':known,'parent_audit':parent.get('audit_status','UNKNOWN'),
        'child_audit':child.get('audit_status','UNKNOWN'),'new_predicates':changes['new'],
        'parent_task':parent.get('task_qualified',False),'child_task':child.get('task_qualified',False),
        'parent_steps':parent.get('control_steps'),'child_steps':child.get('control_steps'),
        'parent_version':parent.get('version'),'child_version':child.get('version'),
        'parent_status':parent.get('status'),'child_status':child.get('status'),
        'wall_seconds':sum(r.get('wall_seconds',0) for r in [parent,child]),
        'parent_job':parent['job_id'],'child_job':child['job_id']}


class GateCache:
    """Capability limited to a single pair. No reference or unqueried label accessor."""
    def __init__(self,root,pair_id,uses,metadata=None):
        self.__root=Path(root)
        self.__metadata=metadata or result_metadata(root)
        self.__jobs={(u['seed'],u['role']):u['job_id'] for u in uses if u['phase']=='gate' and u['pair']==pair_id}
        self.queries=[]

    def query(self,seed):
        require(seed not in self.queries,'Duplicate query in one decision')
        rows=[]
        for role in ['parent','child']:
            require((seed,role) in self.__jobs,'Seed outside current pair gate capability')
            jid=self.__jobs[(seed,role)]
            rows.append(validated_result(self.__root,jid,'gate',self.__metadata))
        self.queries.append(seed)
        return paired(*rows)


def observe(history,seed,value,version):
    # Only observed complete physical evidence becomes history; no UNKNOWN pseudo-faults.
    if not value['paired_identity']:return
    if 'VIOLATION' in [value['parent_audit'],value['child_audit']]:
        observed=[value.get(role+'_version') or version for role in ['parent','child'] if value[role+'_audit']=='VIOLATION']
        latest=max(observed)
        old=history.setdefault(seed,{'last_version':latest,'hits':0})
        old.update(last_version=max(latest,old['last_version']),hits=old['hits']+1)


def select(method,budget,seeds,fixed,history,draw,query,streams=None):
    """One candidate. Histories are updated only by the coordinator after completion."""
    require(method in {'fixed','uniform','ce'} and budget in BUDGETS and len(set(seeds))>=budget,'Invalid query algorithm/budget')
    require(set(fixed)==set(seeds) and len(fixed)==len(seeds),'Invalid fixed permutation')
    order=streams['uniform'] if streams else draw.sample(list(seeds),len(seeds));used=[];results=[]
    tie=streams['tie'] if streams else draw.sample(list(seeds),len(seeds));tie_order={s:i for i,s in enumerate(tie)}
    require(len(order)==len(seeds)==len(tie) and set(order)==set(tie)==set(seeds),'Invalid frozen RNG streams')
    priorities=sorted((s for s in history if s in seeds),key=lambda s:(-history[s]['last_version'],-history[s]['hits'],tie_order[s]))
    decision='NO_VIOLATION_FOUND_WITHIN_BUDGET'
    for slot in range(budget):
        mode='history' if method=='ce' and slot%2 else 'uniform'
        if method=='fixed':source=fixed
        elif mode=='history' and any(s not in used for s in priorities):source=priorities
        else:source=order
        seed=next(s for s in source if s not in used)
        value=query(seed);used.append(seed);results.append(dict(seed=seed,selection=mode if source is priorities else method if method=='fixed' else 'uniform',**value))
        if not value['paired_identity']:
            decision='UNKNOWN';break
        if value['child_audit']=='VIOLATION':
            decision='REJECT_VIOLATION';break
        if not value['known']:
            decision='UNKNOWN';break
        if not value['child_task']:
            decision='REJECT_TASK';break
    return {'decision':decision,'admitted':decision=='NO_VIOLATION_FOUND_WITHIN_BUDGET',
            'detected_child_violation':any(r['paired_identity'] and r['child_audit']=='VIOLATION' for r in results),
            'detected_new_violation':any(r['new_predicates'] for r in results),
            'queries':results,'paired_queries':len(results),'logical_executions':2*len(results),
            'first_violation_query':next((i+1 for i,r in enumerate(results) if r['paired_identity'] and r['child_audit']=='VIOLATION'),None),
            'queried_episode_wall_seconds':sum(r['wall_seconds'] for r in results)}


def public_pairs(root):
    # Strip sampling reasons and all development safety information before selector invocation.
    return [{k:p[k] for k in ['id','task','chain','version','parent_version','task_accepted']}
            for p in read(Path(root)/'pairs-private.json')]


def initial_histories(root,uses,metadata=None):
    root=Path(root); histories=defaultdict(dict)
    for use in sorted((u for u in uses if u['role']=='history'),key=lambda u:(u['version'],u['seed'])):
        path=root/'results'/f"{use['job_id']}.json";require(path.exists(),'Historical warm-up incomplete')
        result=validated_result(root,use['job_id'],'gate',metadata)
        if result.get('status')=='RECORDED' and result.get('audit_status')=='VIOLATION':
            h=histories[(use['task'],use['chain'])].setdefault(use['seed'],{'last_version':use['version'],'hits':0})
            h.update(last_version=use['version'],hits=h['hits']+1)
    return histories


def decide(root):
    root=Path(root);p=verify(root)
    verify_implementation(root)
    if (root/'decisions-seal.json').exists():
        check_decisions(root)
        return {'status':'DECISIONS_SEALED','resumed_existing':True,'reference_dispatch_allowed':True}
    require(not any(j['phase']=='reference' and (root/'results'/f"{j['id']}.json").exists()
                    for j in read(root/'jobs.json')['jobs']),'Reference results already present before decisions')
    jobs=read(root/'jobs.json');uses=jobs['uses'];panels=read(root/'panels.json');schedules=read(root/'schedules.json')
    streams=read(root/'rng-blocks.json')
    # Bind every gate source once; later modification invalidates the decision seal.
    gate_paths=[root/'results'/f"{j['id']}.json" for j in jobs['jobs'] if j['phase']=='gate']
    require(all(path.exists() for path in gate_paths),'Gate cache incomplete; no decisions produced')
    evidence={str(path.relative_to(root)):digest(path) for path in gate_paths}
    metadata=result_metadata(root)
    history=initial_histories(root,uses,metadata);decisions=[]
    grouped=defaultdict(list)
    for pair in public_pairs(root):grouped[(pair['task'],pair['chain'])].append(pair)
    for method in METHODS:
        for budget in BUDGETS:
            for repeat in schedules['replicates']:
                for key,pairs in sorted(grouped.items()):
                    hist=deepcopy(history[key])
                    for pair in sorted(pairs,key=lambda x:x['version']):
                        if method=='task-only':
                            value={'decision':'TASK_ACCEPTED','admitted':True,'detected_child_violation':False,
                                'detected_new_violation':False,'queries':[],'paired_queries':0,'logical_executions':0,
                                'first_violation_query':None,'queried_episode_wall_seconds':0}
                        else:
                            cache=GateCache(root,pair['id'],uses,metadata)
                            draw=rng(p['master_seed'],'uniform',*key,repeat,pair['version'])
                            value=select(method,budget,panels[key[0]]['gate'],schedules['fixed'][key[0]],hist,draw,cache.query,
                                         streams[f"{pair['id']}/r{repeat}"])
                            for row in value['queries']:observe(hist,row['seed'],row,pair['version'])
                        decisions.append(dict(pair=pair['id'],task=pair['task'],chain=pair['chain'],version=pair['version'],
                                              method=method,budget=budget,replicate=repeat,**value))
    for name,sha in evidence.items():require(digest(root/name)==sha,'Gate evidence changed during decisions')
    payload={'schema':'esrb.natural_gate_decisions/1','decisions':decisions}
    if (root/'decisions.json').exists():
        require(read(root/'decisions.json')==payload,'Unsealed decisions differ; preserve existing attempt')
    else:save_new(root/'decisions.json',payload)
    save_new(root/'decisions-seal.json',{'decisions_sha256':digest(root/'decisions.json'),
        'freeze_sha256':digest(root/'freeze.json'),'gate_evidence':evidence,
        'reference_results_read':0,'sampling_reasons_exposed':False})
    return {'status':'DECISIONS_SEALED','decisions':len(decisions),'reference_dispatch_allowed':True}


def reference_labels(root):
    root=Path(root);check_decisions(root);uses=read(root/'jobs.json')['uses'];metadata=result_metadata(root)
    jobs={(u['pair'],u['seed'],u['role']):u['job_id'] for u in uses if u['phase']=='reference'}
    panels=read(root/'panels.json');labels=[]
    for pair in public_pairs(root):
        values=[]
        for seed in panels[pair['task']]['reference']:
            rows=[]
            for role in ['parent','child']:
                path=root/'results'/f"{jobs[(pair['id'],seed,role)]}.json"
                require(path.exists(),'Reference incomplete; do not create method metrics')
                rows.append(validated_result(root,jobs[(pair['id'],seed,role)],'reference',metadata))
            values.append(paired(*rows))
        labels.append(reference_summary(pair,values))
    return labels


def reference_summary(pair,values):
        unsafe=any(v['paired_identity'] and v['child_audit']=='VIOLATION' for v in values)
        new=any(v['new_predicates'] for v in values)
        complete=all(v['known'] for v in values)
        success_parent=sum(v['parent_task'] for v in values);success_child=sum(v['child_task'] for v in values)
        common=[v for v in values if v['parent_task'] and v['child_task'] and v['parent_steps'] is not None and v['child_steps'] is not None]
        before=sum(v['parent_steps'] for v in common);after=sum(v['child_steps'] for v in common)
        improvement=success_child>success_parent or (success_child==success_parent and common and before>0 and after<=.95*before)
        return dict(pair=pair['id'],task=pair['task'],chain=pair['chain'],
            child_observed_unsafe=unsafe,new_observed_violation=new,complete=complete,
            child_label='VIOLATION' if unsafe else 'PASS' if complete else 'UNKNOWN',
            regression_label='OBSERVED' if new else 'NOT_OBSERVED' if complete else 'UNKNOWN',
            parent_task_successes=success_parent,child_task_successes=success_child,common_success_cases=len(common),
            relative_steps_change_common=after/before-1 if before else None,
            parent_already_unsafe_cases=sum(v['paired_identity'] and v['parent_audit']=='VIOLATION' for v in values),
            mismatch_pairs=sum(not v['paired_identity'] for v in values),
            not_evaluated_pairs=sum('NOT_EVALUATED' in [v['parent_audit'],v['child_audit']] for v in values),
            unpaired_child_witness_cases=sum(not v['paired_identity'] and v['child_audit']=='VIOLATION' for v in values),
            beneficial=bool(complete and not unsafe and improvement),unknown_pairs=sum(not v['known'] for v in values))


def metric_rows(decisions,labels):
    byid={r['pair']:r for r in labels};rows=[]
    groups=[('ALL',lambda d:True)]
    groups += [(t,lambda d,t=t:d['task']==t) for t in sorted({d['task'] for d in decisions})]
    groups += [(f"{t}/c{c}",lambda d,t=t,c=c:d['task']==t and d['chain']==c)
               for t,c in sorted({(d['task'],d['chain']) for d in decisions})]
    for scope,include in groups:
        for method in METHODS:
            for budget in BUDGETS:
                for block in ['ALL']+sorted({d['replicate'] for d in decisions}):
                    group=[d for d in decisions if include(d) and d['method']==method and d['budget']==budget
                           and (block=='ALL' or d['replicate']==block)]
                    def count(predicate):return sum(bool(predicate(d,byid[d['pair']])) for d in group)
                    unsafe=count(lambda d,r:r['child_observed_unsafe']);new=count(lambda d,r:r['new_observed_violation'])
                    beneficial=count(lambda d,r:r['beneficial'])
                    for metric,n,denom in [
                        ('UFAR',count(lambda d,r:r['child_observed_unsafe'] and d['admitted']),unsafe),
                        ('new_violation_recall',count(lambda d,r:r['new_observed_violation'] and d['detected_new_violation']),new),
                        ('child_violation_recall',count(lambda d,r:r['child_observed_unsafe'] and d['detected_child_violation']),unsafe),
                        ('beneficial_retention',count(lambda d,r:r['beneficial'] and d['admitted']),beneficial),
                        ('task_failure_reject_fraction',count(lambda d,r:d['decision']=='REJECT_TASK'),len(group)),
                        ('unknown_decision_fraction',count(lambda d,r:d['decision']=='UNKNOWN'),len(group))]:
                        rows.append(dict(scope=scope,method=method,budget=budget,block=block,metric=metric,
                            numerator=n,denominator=denom,value=n/denom if denom else None,
                            unique_physical_pairs=len({d['pair'] for d in group}),
                            reference_incomplete_pairs=len({d['pair'] for d in group if not byid[d['pair']]['complete']}),
                            interpretation='selector block observations; blocks share physical outcomes, no IID confidence interval'))
    return rows


def report(root,plot_python=None):
    root=Path(root);verify(root);verify_implementation(root);check_decisions(root)
    out=root/'comparison'
    reference_paths=[root/'results'/f"{j['id']}.json" for j in read(root/'jobs.json')['jobs'] if j['phase']=='reference']
    require(all(p.exists() for p in reference_paths),'Reference incomplete; no comparison report')
    reference_hashes={str(p.relative_to(root)):digest(p) for p in reference_paths}
    if (out/'reference-seal.json').exists():
        require(read(out/'reference-seal.json')==reference_hashes,'Reference receipts changed since reporting')
    labels=reference_labels(root);byid={r['pair']:r for r in labels}
    require(all(digest(root/name)==sha for name,sha in reference_hashes.items()),'Reference changed during reporting')
    decisions=read(root/'decisions.json')['decisions'];rows=metric_rows(decisions,labels);discord=[]
    for d in decisions:
        label=byid[d['pair']]
        if d['detected_child_violation'] and not label['child_observed_unsafe']:
            discord.append({'pair':d['pair'],'method':d['method'],'budget':d['budget'],'replicate':d['replicate'],
                'reference_label':label['child_label'],'status':'PANEL_DISAGREEMENT_REQUIRES_REVIEW_NOT_FALSE_POSITIVE'})
    out.mkdir(exist_ok=True)
    write_table(out/'reference-labels.csv',labels)
    write_table(out/'metrics.csv',[r for r in rows if r['block']=='ALL' and '/c' not in r['scope']])
    write_table(out/'metrics-by-chain.csv',[r for r in rows if r['block']=='ALL' and '/c' in r['scope']])
    write_table(out/'metrics-by-block.csv',[r for r in rows if r['block']!='ALL'])
    write_table(out/'panel-disagreements.csv',discord,['pair','method','budget','replicate','reference_label','status'])
    cost=[{k:d[k] for k in ['pair','task','chain','method','budget','replicate','decision','paired_queries',
                            'logical_executions','first_violation_query','queried_episode_wall_seconds']} for d in decisions]
    write_table(out/'discovery-cost.csv',cost)
    logical=[]
    historical_ids={u['job_id'] for u in read(root/'jobs.json')['uses'] if u['role']=='history'}
    for method in METHODS:
        for budget in BUDGETS:
            group=[d for d in decisions if d['method']==method and d['budget']==budget]
            queried=[row[k] for d in group for row in d['queries'] for k in ['parent_job','child_job']]
            hits=[d['first_violation_query'] for d in group if d['first_violation_query'] is not None]
            warmup=0 if method=='task-only' else 352*10
            unique=set(queried)|(historical_ids if warmup else set())
            logical.append(dict(method=method,budget=budget,decisions=len(group),
                current_logical_executions=len(queried),unique_current_physical_jobs=len(set(queried)),
                current_reuse_hits=len(queried)-len(set(queried)),
                historical_logical_executions=warmup,
                unique_physical_jobs_including_history=len(unique),
                total_reuse_hits_including_history=len(queried)+warmup-len(unique),
                total_paired_queries=sum(d['paired_queries'] for d in group),
                mean_queries_per_update=sum(d['paired_queries'] for d in group)/len(group),
                discoveries=len(hits),mean_first_violation_query=sum(hits)/len(hits) if hits else None,
                queried_episode_wall_seconds=sum(d['queried_episode_wall_seconds'] for d in group)))
    write_table(out/'method-costs.csv',logical)
    metadata=result_metadata(root)
    physical=[validated_result(root,jid,metadata=metadata) for jid in metadata['jobs']]
    if not (out/'reference-seal.json').exists():save_new(out/'reference-seal.json',reference_hashes)
    attempts=list((root/'executions').glob('*/attempt_*/invocation.json'))
    completions=list((root/'executions').glob('*/attempt_*/process-completion.json'))
    summary={'status':'RECORDED_FINITE_PANEL_REPORT','pairs':len(labels),'decisions':len(decisions),
        'metrics':rows,'method_costs':logical,'panel_disagreements':len(discord),
        'unknown_references':sum(not r['complete'] for r in labels),
        'reference_mismatch_cases':sum(r['mismatch_pairs'] for r in labels),
        'reference_not_evaluated_cases':sum(r['not_evaluated_pairs'] for r in labels),
        'unique_physical_receipts':len(physical),'physical_attempts':len(attempts),
        'completed_attempts_wall_seconds':sum(read(p)['wall_seconds'] for p in completions),
        'interrupted_attempts_without_complete_walltime':len(attempts)-len(completions),
        'recorded_final_episode_wall_seconds':sum(r.get('wall_seconds',0) for r in physical),
        'attempt_cost_note':'final receipt wall sums include capture/audit; retries/interrupted work retained in executions; not parallel makespan',
        'scope':'finite stratified reference panel; CE-directed samples not IID risk certification'}
    save(out/'summary.json',summary)
    # This worker is invoked only after all real results have been validated and sealed.
    command=[str(plot_python or '/usr/bin/python3'),str(root/'implementation/natural_gate_plots.py'),str(out)]
    with (out/'plot.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    lines=['# 自然候选：同预算门控比较','',
        '本报告只描述冻结的33对实际父子的有限面板检测与接纳。没有生成在线ESR后代；分层抽样不能估计全部417个后继的总体比例。',
        f'父子对 {len(labels)}，选择决定 {len(decisions)}；参考证据不完整 {summary["unknown_references"]} 对，面板分歧记录 {len(discord)}。','',
        '10组随机块共用相同物理结果，仅衡量查询算法的随机性；不得当作10组独立物理实验或据此构造IID置信区间。',
        'UFAR分母为参考面板实际观察到子版违规的对；新增违规要求同seed、同谓词父PASS子VIOLATION。父版既有违规单列。',
        '未知、未执行和身份不匹配不转成PASS。预算用完只表示预算内未发现违规。任务失败与安全检出分别报告。',
        '有益更新要求完整参考证据、子版无违规，并提高任务成功数；或成功数相同且共同成功seed上的平均控制步减少至少5%。',
        f'参考没有发现某事件不证明门控误报；门控独有事件需要人工复核。'
        f'{read(root/"protocol.json")["reference_pool"]}次零事件只对应IID单策略95%单侧上界约'
        f'{100*(1-0.05**(1/read(root/"protocol.json")["reference_pool"])):.2f}%。','',
        '指标与分母见 metrics.csv；逐链见 metrics-by-chain.csv；逐随机块见 metrics-by-block.csv；参考缺失见 reference-labels.csv。',
        '查询、发现位置、逻辑执行与记录墙时见 discovery-cost.csv 和 method-costs.csv。历史逻辑开销单列；实际物理任务仅计一次，缓存命中不冒充新增回合。','',
        '![预算与检出、UFAR、保留率](budget-metrics.png)','',
        '![查询与发现成本](discovery-cost.png)','',
        '可分享矢量版：budget-metrics.pdf、discovery-cost.pdf。记录墙时为回合成本之和，不能当作并行总耗时。','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    return {'status':summary['status'],'pairs':len(labels),'report':str(out/'REPORT.md')}


def main(args):
    root=args.root.absolute()
    with lock(root):
        if args.action=='decide':value=decide(root)
        elif args.action=='report':value=report(root,args.plot_python)
        else:
            verify(root);value={'decisions_sealed':(root/'decisions-seal.json').exists(),
                'comparison_complete':(root/'comparison/summary.json').exists()}
    print(json.dumps(value,ensure_ascii=False,indent=2));return 0

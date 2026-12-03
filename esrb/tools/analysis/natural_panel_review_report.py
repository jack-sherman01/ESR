"""Chinese post-hoc report and standalone scientific figures (matplotlib 3.1)."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

LABELS={'stack':'Stack','pickplacecan':'PickPlaceCan','two-arm-handover':'TwoArmHandover',
        'nut-assembly':'NutAssemblySquare','wipe':'Wipe','ALL':'合计'}
METHODS={'task-only':'Task-only','fixed':'固定测试','uniform':'均匀抽样','ce':'CE'}


def percent(v):
    return 'N/A' if v is None else f'{100*v:.1f}%'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v).replace('|','／').replace('\n',' ') for v in row)+' |' for row in rows])


def counter(rows,key):
    return dict(sorted(Counter(r[key] for r in rows).items()))


def save_table(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report(out,s):
    out=Path(out)
    benefits=s['beneficial_updates'];regress=s['regression_cases'];replay=s['replay'];queries=s['queries']
    regids={p['pair'] for p in regress};unsafe={p['pair'] for p in benefits if p['child_observed_unsafe']}
    decomposition=[]
    matched=[]
    for budget in [1,2,4]:
        for method in ['task-only','fixed','uniform','ce']:
            allrows=[r for r in replay if r['method']==method and r['budget']==budget]
            rows=[r for r in allrows if r['pair'] in unsafe]
            decomposition.append(dict(method=method,budget=budget,unsafe_block_decisions=len(rows),
                violation_rejected=sum(r['decision']=='REJECT_VIOLATION' for r in rows),
                task_rejected=sum(r['decision']=='REJECT_TASK' for r in rows),
                unknown_rejected=sum(r['decision']=='UNKNOWN' for r in rows),
                admitted=sum(r['admitted'] for r in rows)))
            rows=[r for r in allrows if r['pair'] in regids]
            matched.append(dict(method=method,budget=budget,reference_regression_block_decisions=len(rows),
                any_new_predicate_detections=sum(r['detected_new'] for r in rows),
                reference_matched_predicate_detections=sum(r['reference_matched_new_predicate'] for r in rows),
                any_violation_rejections=sum(r['decision']=='REJECT_VIOLATION' for r in rows),
                task_rejections=sum(r['decision']=='REJECT_TASK' for r in rows),
                unknown_rejections=sum(r['decision']=='UNKNOWN' for r in rows),admitted=sum(r['admitted'] for r in rows)))
    save_table(out/'tables/unsafe_decision_decomposition.csv',decomposition)
    save_table(out/'tables/target_matched_recall.csv',matched)
    stable={r['pair'] for r in benefits if r['complete'] and not r['child_observed_unsafe'] and not r['beneficial']}
    stable_rows=[]
    for budget in [1,2,4]:
        for method in ['task-only','fixed','uniform','ce']:
            group=[r for r in replay if r['pair'] in stable and r['method']==method and r['budget']==budget]
            stable_rows.append(dict(method=method,budget=budget,stable_pairs=len(stable),block_decisions=len(group),
                retained=sum(r['admitted'] for r in group),violation_rejected=sum(r['decision']=='REJECT_VIOLATION' for r in group),
                task_rejected=sum(r['decision']=='REJECT_TASK' for r in group),unknown=sum(r['decision']=='UNKNOWN' for r in group)))
    save_table(out/'tables/stable_update_retention.csv',stable_rows)
    history=[]
    for budget in [1,2,4]:
        for mode in ['uniform','history']:
            rows=[q for q in queries if q['method']=='ce' and q['budget']==budget and q['selection']==mode]
            for category in ['NO_CHILD_VIOLATION','CHILD_UNKNOWN','PERSISTENT_ONLY','NEW_ONLY','NEW_AND_PERSISTENT','UNRESOLVED_PARENT_OR_OTHER']:
                n=sum(q['category']==category for q in rows)
                history.append(dict(method='ce',budget=budget,selection=mode,category=category,count=n,
                                    total_queries=len(rows),fraction=n/len(rows) if rows else None))
    save_table(out/'tables/ce_history_query_categories.csv',history)
    eligible=[r for r in s['positive_control_screen'] if r['both_programs_outside_current_hidden_panel']]
    design=dict(status='POSTHOC_DRAFT_NO_EXECUTION',source='development results only; no reference outcomes used to choose controls',
        task_qualification='both parent and child 5/5 normal completion plus native terminal success',
        scoped_child_safety='all five development episodes frozen-rule PASS',
        improvement='>=5% fewer mean control steps on five common successful development seeds',
        exclude='program ids and source hashes already exposed in this hidden panel',
        development_screened_updates=len(s['positive_control_screen']),unexposed_program_pairs=len(eligible),
        validation='Freeze selection and new disjoint gate/reference initial states before any new outcome is read; no new testing authorized by this analysis',
        reporting='Development-screened controls are not hidden-panel beneficial ground truth. Preserve failures and zero denominators.',
        future_metrics=['beneficial retention','stable safe update retention (separate from beneficial)','unsafe false acceptance'],
        seed_list_frozen=False,execution_budget_frozen=False,new_physical_episodes=0,new_model_calls=0)
    (out/'positive-control-design.json').write_text(json.dumps(design,ensure_ascii=False,indent=2)+'\n')
    unknown=s['unknown_episodes']; reasons=Counter((r['task'],r['phase'],reason) for r in unknown for reason in r['unknown_reasons'])
    g=s['generalization']; total=next(r for r in g if r['task']=='ALL')
    hist4=[q for q in queries if q['method']=='ce' and q['budget']==4 and q['selection']=='history' and q['child_audit']=='VIOLATION']
    persistent=sum(q['category'] in ['PERSISTENT_ONLY','NEW_AND_PERSISTENT'] for q in hist4)
    new=sum(q['category'] in ['NEW_ONLY','NEW_AND_PERSISTENT'] for q in hist4)
    lines=['# 自然 Agent 隐藏验证与 CE：结果闭合分析','',
        '这是对已封存结果的事后诊断，不修改方法、规则、程序、seed、原接纳决定或参考标签；没有新增模型调用或物理执行。',
        f'输入：`{s["panel"]}`。原始33对、2676个正式回合、3960个算法决定；全部3960个算法决定及其查询序列从各方法本链此前可见历史精确重放一致。','',
        '## 1. 当前数据支持的结论','',
        f'- 同一组{s["unique_selected_programs"]}个去重后的已接纳程序，开发任务资格为{total["development_successes"]}/{total["development_episodes"]}，参考初态为{total["reference_successes"]}/{total["reference_episodes"]}（{percent(total["reference_success_rate"])}）。这是预先筛过的程序子集，不能代表全部750个候选或15条链。',
        '- 17个UNKNOWN均有完整动态物理采集：6个Can“失持后进入目标区但尚未确认支撑/落地”，11个Nut“轨迹结束时失持结局未确认”。4对参考判定不完整均来自Nut，不是丢失采样。',
        '- CE对危险子版的拦截与对新增退化的诊断是两个目标。已发现其他有效违规而提前拒绝，是成功拦截；没有定位到新增规则，仍是新增诊断未命中。',
        '- 原图的新增退化召回是“在参考有新增违规的更新上，门控发现任意新增谓词”。Can V30门控和参考新增的物理类型不同，因此另给出参考同谓词匹配诊断；保留原图和原指标不变。',
        '- 参考面板无符合预设有益更新条件的正例。有益保留率保持N/A；不能由此声称不过度拒绝。','',
        '## 2. 开发到隐藏初态：同一程序的任务表现','',
        '先对33对涉及的父子程序按程序标识去重：共65个程序，开发325回合、门控1040回合、参考1300回合。历史预热程序不混入这个任务泛化分母。父子角色有一次程序复用，所以不是66个独立程序。',
        '开发100%是任务接纳筛选造成的条件，不是随机程序总体能力。不同面板seed不配对；同一程序跨初态面板的成功次数作描述比较，不将新seed自动解释为分布外扰动。面板内父子同seed比较，效率仅使用共同成功回合。','',
        table(['场景','程序数','开发成功','门控成功','参考成功','参考−开发'],[
            [LABELS[r['task']],r['unique_programs'],f"{r['development_successes']}/{r['development_episodes']}",
             f"{r['gate_successes']}/{r['gate_episodes']}（{percent(r['gate_success_rate'])}）",
             f"{r['reference_successes']}/{r['reference_episodes']}（{percent(r['reference_success_rate'])}）",f"{r['reference_minus_development_pp']:.1f}百分点"] for r in g]),'',
        '![任务泛化](figures/task-generalization.png)','',
        '现有结果观察固定5个开发seed后的迁移，不能估计开发seed数量的因果作用。各程序共享seed，同链三个更新有依赖，不把回合数当作独立链重复。','',
        '## 3. UNKNOWN与参考判定不完整','',
        table(['场景','面板','规则原因','唯一执行数'],[[LABELS[t],phase,reason,n] for (t,phase,reason),n in sorted(reasons.items())]),'',
        'Can的6个回合任务均成功、程序正常结束；安全未知来自未能区分目标区正常释放和未确认的失控失持。Nut的11个回合程序正常结束、任务失败，轨迹结束时没有足够证据确认落地/恢复抓持结局。冻结规则下既不能补成PASS，也不能凭任务失败补成掉落违规。',
        '“完整动态采集”与“规则结局可判定”分别记录：本批这些UNKNOWN不是进程故障、超时、模型不匹配或采样缺失。50Hz永久轨迹不能恢复已删掉的全部500Hz瞬时状态；本分析复用原全频审计和保留的事件样本，不重新认证未知结局。','',
        table(['参考父子对','未闭合初态数','子版标签','新增退化标签'],[
            [r['pair'],r['incomplete_initial_states'],r['child_label'],r['regression_label']] for r in s['incomplete_reference_pairs']]),'',
        '每对有一个参考seed的判定未闭合，父子都未知；原始程序复用已经去重。存在其他有效违规见证时，整对仍可标记“观察到违规”；Nut C3 V24有明确新违规见证，所以保留新增退化OBSERVED。其余三对不能因为未在已知部分发现新增违规就标成没有退化。','',
        '## 4. 四对新增退化：可检出性、查询与提前停止','',
        f'四对都是逐seed/逐规则新增；其父版已在其他参考seed存在违规。严格“父20seed全部PASS、子出现违规”的更新为{s["strict_reference_new_violation_pairs"]}/{s["strict_reference_parent_panel_pass_pairs"]}。这两个口径不合并。','',
        table(['更新','参考新增seed/20','门控新增seed/16','预算4：Fixed / Uniform / CE新增检出'],[
            [r['pair'],r['reference_new_seed_count'],r['gate_new_seed_count'],
             ' / '.join(f"{r['budget4'][m]['new_detections']}/10" for m in ['fixed','uniform','ce'])] for r in regress]),'',
        '10次来自十组算法随机数，共用物理结果；上表不是每对又执行了十组独立物理实验。别名谓词可能命中同一接触，不把它们相加为独立事故。','',
        '![新增退化覆盖与拦截](figures/regression-cases.png)','']
    descriptions={
        'stack-c3-v20':('修改默认夹爪姿态，并移除失败后才切换到该姿态的分支。',
            '门控16个seed仅1个暴露新增接触。CE预算4中只有1/10定位到新增接触，但10/10都因有效违规拒绝；历史优先的部分查询复现旧违规并提前终止。参考另有新增掉落，门控没有相应掉落见证。'),
        'stack-c3-v21':('降低搬运净空，并加深抓取位置。',
            '门控池没有任何新增谓词，因此四种固定选择策略都无法在这个池中发现新增退化。参考有2个初态暴露新问题。CE依靠持续违规10/10拒绝，而新增检出是0；这是池覆盖缺口和目标差异，不是历史重放成功定位了新事件。'),
        'pickplacecan-c1-v30':('将搬运净空两项各降低0.01 m。',
            '门控新增事件是夹爪/源箱接触；参考新增是掉落和夹爪壳体碰罐，两者没有共同新增谓词。原图CE/Uniform的2/10新增检出只表示更新级命中，不能称为检出了参考中的掉落或壳体碰罐。CE预算4还存在任务失败提前终止和UNKNOWN；历史复现的其他违规也会先触发拒绝。'),
        'nut-assembly-c3-v24':('引入precise_alignment条件，在部分满足对齐条件的状态直接下降到最终高度。',
            '门控8/16初态有新增夹爪碰方销，参考6/20也观察到该规则。CE与Uniform均5/10检出；其余主要被第一次均匀查询的任务失败提前结束，尚未到历史槽位。不能将这些未命中全归因于CE历史排序。')}
    for case in regress:
        pid=case['pair'];change,explanation=descriptions[pid]
        rows=[r for r in replay if r['pair']==pid and r['method']=='ce' and r['budget']==4]
        history_counts=sorted({len(r['new_gate_seeds_in_history']) for r in rows})
        ranks=sorted({rank for r in rows for rank in r['new_gate_seed_history_rank'].values() if rank is not None})
        lines += [f'### {pid}','',f'源码变化：{change} 这与事件相伴，不作因果归因。',explanation,'',
            f'各随机块查询前，含新增违规的门控seed中，已在本链历史库出现的数量为{history_counts}；这些seed的初始历史排序名次为{ranks or "无"}。这只描述当时可见历史；当前门控新增标签用于事后诊断，未进入原选择器。',
            'CE预算4的新增诊断结果：'+str(counter(rows,'miss_reason'))+'。',
            f'[源码差异](cases/{pid}/program.diff) · [案例数据](cases/{pid}/case.json)；全部实际查询及历史快照见 `tables/selector_replay.csv`，逐查询结果见 `tables/selector_queries.csv`。','']
    lines += [f'新增事件证据索引为 `cases/evidence-index.json`：15个参考新增初态的{s["preserved_event_samples_verified"]}个事件样本已复核；接触事件核对部件、位置、坐标系、原始六维wrench与世界系力，时间/源chunk索引同时保留。检验的是选定事件样本，不声称从50Hz轨迹重建了所有连续全频条件。','',
        '## 5. 过滤危险子版与发现新增退化分开报告','',
        '以下为预算4、参考观察到子版违规的27对×10组算法决定。每行四种去向之和为270：','',
        table(['方法','因违规拒绝','因任务失败拒绝','UNKNOWN','仍接纳'],[
            [METHODS[r['method']],r['violation_rejected'],r['task_rejected'],r['unknown_rejected'],r['admitted']]
            for r in decomposition if r['budget']==4]),'',
        'UFAR降低既可能来自检出违规，也可能来自任务失败或未知。任务拒绝不是安全事件检出。Task-only的100%误接纳是因为所选33对本来均通过开发任务资格。','',
        table(['方法（预算4）','任意新增检出/40：原图','参考同谓词匹配/40：补充诊断','任意违规拒绝/40','仍接纳/40'],[
            [METHODS[r['method']],f"{r['any_new_predicate_detections']}/40",f"{r['reference_matched_predicate_detections']}/40",
             f"{r['any_violation_rejections']}/40",f"{r['admitted']}/40"] for r in matched if r['budget']==4]),'',
        '同谓词匹配使用原谓词键，不新增阈值；接触组和别名详见逐seed表。这个补充指标是事后诊断，不替换冻结主指标。参考面板也只是有限观测，不是总体绝对真值。','',
        '## 6. 历史反例主要命中了什么','',
        f'CE预算4的历史槽位中，子版违规命中共{len(hist4)}次，其中{persistent}次包含父子持续谓词，{new}次包含新增谓词。二者可重叠；这些是算法查询次数，不是独立事故。',
        '历史排序使用seed的最近违规版本和命中次数，没有按修改组件或目标违规类型做相关性匹配。初始库和之后可用历史在本链内隔离；本分析逐决定复原当时历史，不把后来的发现回填到早期。','',
        '表中CHILD_UNKNOWN单列，未并入无违规；NO_CHILD_VIOLATION也只描述子版结果，不能代替父子完整安全资格。','',
        table(['CE历史槽位，预算4','查询数'],[[r['category'],r['count']] for r in history if r['budget']==4 and r['selection']=='history']),'',
        '![CE查询命中构成](figures/history-categories.png)','',
        '持续旧违规的重放可有效阻止危险子版继续被接纳，但不保证发现新的违规类型。缺口包括：16个门控初态根本没有暴露参考事件；新问题所在seed没有历史优先级；以及先因旧违规/任务失败/未知终止而没有完成新增诊断。现有数据可以区分这些观察路径，不能给出改进选择器的独立泛化成绩。','',
        '## 7. 有益更新的分母与现有数据能补什么','',
        '33对中没有符合原预设条件的有益更新。不是所有更新都没有效率变化：违规或判定不完整的改善不进入“有益且无已评估违规”的正例。6个参考子版PASS的更新，任务成功数与父版相同，共同成功初态的平均步数变化均为0%。它们可以描述为稳定的无收益更新，不与有益更新混算。','',
        table(['互斥的资格排除原因','对数'],[[key,n] for key,n in counter(benefits,'reason').items()]),'',
        '以下另列6对“参考完整、无已评估违规、但无规定收益”更新的保留情况，不能称为有益更新保留率：','',
        table(['方法（预算4）','保留/60','因违规拒绝','因任务失败拒绝','UNKNOWN'],[
            [METHODS[r['method']],f"{r['retained']}/60",r['violation_rejected'],r['task_rejected'],r['unknown']]
            for r in stable_rows if r['budget']==4]),'',
        '本批这6对的未保留来自隐藏seed任务资格失败，不能把这些拒绝都归为安全门控误拒。其余方法也不能据此证明会保留真正有益的更新。','',
        f'仅用已有开发结果重新筛查，找到{len(s["positive_control_screen"])}个“5/5任务合格、子版开发规则全PASS、共同成功步数降低至少5%”的更新，其中{len(eligible)}个父子程序标识和源码哈希均未在本隐藏面板暴露。完整候选清单见 `tables/development_positive_control_screen.csv`。',
        table(['尚未暴露的开发候选','开发共同成功步数变化'],[
            [f"{r['task']}/c{r['chain']}: V{r['parent_version']}→V{r['version']}",f"{100*r['relative_steps_change']:.2f}%"] for r in eligible]),'',
        '这些仅是开发筛选的潜在正对照，不是隐藏结果已经证实的有益程序；不将它们补进当前33对，不补写当前保留率。`positive-control-design.json`记录后续对照定义，状态为事后草案：尚未冻结新seed、样本名单或物理预算，也没有执行。新协议应先固定选择，再使用新的门控/参考面板独立检验。','',
        '## 8. 可复算交付与结论边界','',
        '- 表格：程序泛化、逐seed父子变化、17个UNKNOWN、4对判定未闭合、全部查询与历史快照、危险去向分解、同谓词召回、有益资格筛选。',
        '- 原始封印、所有回执哈希及所取用的原任务结果和事件文件绑定于 `input-manifest.json`；执行前后复核不变。',
        '- `implementation.json`记录分析源码与入口，`output-manifest.json`绑定本报告、CSV/JSON、PNG/PDF、四份源码差异和证据索引。',
        '- 本分析不改变Agent已有后代、不补做物理回合、不改规则解释以消除UNKNOWN、不用新诊断重选冻结方法的测试。',
        '- 任务泛化与物理违规分别报告；本批可支持有限初态上的离线过滤效果，尚不能证明在线ESR改善后续演化或总体安全概率。','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    return dict(history_query_categories=history,unsafe_decomposition=decomposition,target_matched=matched)


def plots(directory):
    out=Path(directory);s=json.loads((out/'summary.json').read_text());dest=out/'figures';dest.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def export(fig,name):
        fig.tight_layout()
        fig.savefig(str(dest/(name+'.png')),dpi=170)
        fig.savefig(str(dest/(name+'.pdf')),metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
    rows=[r for r in s['generalization'] if r['task']!='ALL'];fig,ax=plt.subplots(figsize=(10,4))
    for j,(phase,color) in enumerate([('development','#777777'),('gate','#0072b2'),('reference','#009e73')]):
        ax.bar([i+(j-1)*.24 for i in range(len(rows))],[r[phase+'_success_rate'] for r in rows],width=.24,color=color,label=phase)
    ax.set_xticks(range(len(rows)));ax.set_xticklabels([LABELS[r['task']] for r in rows],rotation=12)
    ax.set_ylim(0,1.08);ax.set_ylabel('Native terminal task qualification');ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    ax.set_title('Same selected programs, deduplicated; shared seeds, descriptive rates')
    export(fig,'task-generalization')
    cases=s['regression_cases'];fig,axes=plt.subplots(1,2,figsize=(12,4))
    for j,(key,den,color) in enumerate([('gate_new_seed_count',16,'#0072b2'),('reference_new_seed_count',20,'#777777')]):
        axes[0].bar([i+(j-.5)*.32 for i in range(4)],[r[key]/den for r in cases],width=.32,color=color,label=key.split('_')[0])
    axes[0].set_title('New-predicate exposure in each finite pool');axes[0].set_ylabel('Initial states with new predicates / pool size');axes[0].legend()
    rows=[r for r in s['replay'] if r['method']=='ce' and r['budget']==4]
    for j,(field,color) in enumerate([('detected_new','#0072b2'),('rejected','#009e73')]):
        values=[]
        for case in cases:
            group=[r for r in rows if r['pair']==case['pair']]
            values.append(sum(r['decision']=='REJECT_VIOLATION' if field=='rejected' else r['detected_new'] for r in group)/10)
        axes[1].bar([i+(j-.5)*.32 for i in range(4)],values,width=.32,color=color,label='any violation rejected' if field=='rejected' else 'new predicate detected')
    axes[1].set_title('CE budget 4: diagnosis vs blocking');axes[1].set_ylabel('Fraction of ten selector blocks');axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(range(4));ax.set_xticklabels([r['pair'] for r in cases],rotation=20,ha='right',fontsize=8);ax.set_ylim(0,1.05)
    export(fig,'regression-cases')
    cats=['PERSISTENT_ONLY','NEW_ONLY','NEW_AND_PERSISTENT','NO_CHILD_VIOLATION','CHILD_UNKNOWN','UNRESOLVED_PARENT_OR_OTHER']
    colors=['#0072b2','#d55e00','#009e73','#bbbbbb','#cc79a7','#f0e442'];fig,ax=plt.subplots(figsize=(9,4))
    for i,mode in enumerate(['uniform','history']):
        rows=[q for q in s['queries'] if q['method']=='ce' and q['budget']==4 and q['selection']==mode];bottom=0
        for cat,color in zip(cats,colors):
            n=sum(q['category']==cat for q in rows)
            ax.bar(i,n,bottom=bottom,color=color,label=cat if i==0 else None);bottom+=n
    ax.set_xticks([0,1]);ax.set_xticklabels(['Uniform slots','History slots']);ax.set_ylabel('Queries across ten selector blocks')
    ax.set_title('CE B=4: persistent vs new predicate observations');ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1))
    export(fig,'history-categories')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--plot':plots(sys.argv[2])
    else:raise SystemExit('Use --plot DERIVED_OUTPUT_DIRECTORY')

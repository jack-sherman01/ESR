"""Standalone publication plots for online_review (no simulation imports)."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(out):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    data=json.loads((out/'summary.json').read_text())
    rows=list(csv.DictReader((out/'tables/candidates.csv').open()))
    queries=list(csv.DictReader((out/'tables/gate_queries.csv').open()))
    colors={'task-only':'#2171a5','esr':'#df8f2d'}
    titles={'stack':'Stack','pickplacecan':'PickPlaceCan'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    def finish(fig,name):
        fig.tight_layout(rect=(0,0,1,.91))
        fig.savefig(figdir/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True,sharey=True)
    for col,task in enumerate(titles):
        for pair in range(1,4):
            ax=axes[pair-1,col]
            for arm in colors:
                rs=[r for r in rows if r['task']==task and int(r['pair'])==pair and r['arm']==arm]
                xs=[0]+[int(r['version']) for r in rs];ys=[0]+[int(r['parent_after']) for r in rs]
                ax.step(xs,ys,where='post',color=colors[arm],label=arm,lw=1.8)
                bad=[r for r in rs if int(r['active_violation_seeds'])>0]
                if bad:ax.scatter([int(r['version']) for r in bad],[int(r['parent_after']) for r in bad],
                                  color='#be3030',s=17,zorder=3,label='Deployed parent: violation observed')
            ax.set_title('{} / paired run {}'.format(titles[task],pair));ax.set_ylim(-2,53)
            ax.grid(alpha=.2)
            if col==0:ax.set_ylabel('Actual parent version')
            if pair==3:ax.set_xlabel('Candidate slot')
    handles,labels=axes[2,1].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.965))
    fig.suptitle('Online admission changes the real generation lineage',y=.995)
    finish(fig,'online-lineages')

    fig,axes=plt.subplots(2,3,figsize=(15,7.5))
    for row,task in enumerate(titles):
        gs=[g for g in data['groups'] if g['task']==task]
        ax=axes[row,0]
        for i,g in enumerate(gs):
            unsafe=g['unsafe_accepted'];other=g['accepted']-unsafe
            ax.bar(i,other,color=colors[g['arm']],alpha=.8)
            ax.bar(i,unsafe,bottom=other,color='#be3030')
            ax.text(i,g['accepted']+3,str(g['accepted']),ha='center')
        ax.set_xticks([0,1]);ax.set_xticklabels(['Task-only','ESR']);ax.set_ylim(0,165)
        ax.set_ylabel('Accepted updates / 150 slots');ax.set_title(titles[task]+' / admission')
        ax=axes[row,1]
        for i,arm in enumerate(colors):
            cs=[c for c in data['chains'] if c['task']==task and c['arm']==arm]
            values=[-100*c['relative_steps_change'] for c in cs]
            ax.scatter([i-.12,i,i+.12],values,color=colors[arm],s=50)
            for x,y,c in zip([i-.12,i,i+.12],values,cs):ax.annotate('P{}'.format(c['pair']),(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set_xticks([0,1]);ax.set_xticklabels(['Task-only','ESR']);ax.set_xlim(-.5,1.5)
        ax.set_ylim(-2,43);ax.set_ylabel('Control-step reduction from V0 (%)');ax.set_title('Final deployed parent / five development seeds')
        ax=axes[row,2]
        x=np.arange(2)
        ax.bar(x,[g['dev_episodes'] for g in gs],color=[colors[g['arm']] for g in gs],label='Development')
        ax.bar(x,[g['extra_gate_physical_episodes'] for g in gs],bottom=[g['dev_episodes'] for g in gs],
               color='#8d75af',label='Extra gate executions')
        ax.set_xticks(x);ax.set_xticklabels(['Task-only','ESR']);ax.set_ylabel('Actual physical executions');ax.set_title('Engineering 44 executions excluded')
        if row==0:ax.legend(fontsize=8)
    fig.suptitle('Zero ESR admissions must be interpreted together with lost task gains',y=.995)
    finish(fig,'online-outcomes-costs')

    fig,axes=plt.subplots(1,3,figsize=(15,4.4))
    reasons=data['esr_rejection_counts'];labels=['Development task','Gate violation','Gate task']
    vals=[reasons.get(k,0) for k in ['REJECT_DEVELOPMENT_TASK','REJECT_VIOLATION','REJECT_TASK']]
    axes[0].barh(labels,vals,color=['#9a9a9a','#be3030','#df8f2d'])
    for i,v in enumerate(vals):axes[0].text(v+2,i,str(v),va='center')
    axes[0].set_xlim(0,260);axes[0].set_xlabel('Candidates / 300 ESR slots');axes[0].set_title('Mutually exclusive final rejection reasons')
    modes=['uniform','history'];categories=[('PERSISTENT_PREDICATE','Persistent violation','#be3030'),
        ('NEW_PREDICATE','New predicate','#882255'),('TASK_FAILURE_WITHOUT_OBSERVED_VIOLATION','Task failure, no observed violation','#df8f2d'),
        ('TASK_SUCCESS_WITHOUT_OBSERVED_VIOLATION','Task success, no observed violation','#438c73')]
    left=np.zeros(2)
    for key,label,color in categories:
        values=np.array([data['gate_selection_categories'][m].get(key,0) for m in modes])
        axes[1].barh(modes,values,left=left,label=label,color=color);left+=values
    axes[1].set_xlabel('Paired initial-state queries');axes[1].set_title('History prioritizes already known violations')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),fontsize=8)
    hist={}
    for q in queries:
        if q['child_audit']=='VIOLATION':
            key=(q['task'],q['seed']);hist[key]=hist.get(key,0)+1
    hs=sorted(hist.items(),key=lambda x:-x[1]);labels=[titles[k[0]]+'\n'+k[1] for k,v in hs]
    axes[2].bar(range(len(hs)),[v for k,v in hs],color='#be3030')
    axes[2].set_xticks(range(len(hs)));axes[2].set_xticklabels(labels,rotation=60,ha='right',fontsize=7)
    axes[2].set_ylabel('Child-violation query hits');axes[2].set_title('Repeated initial states are not independent trials')
    finish(fig,'gate-decomposition')

    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True)
    for col,pair in enumerate(range(1,4)):
        for arm in colors:
            rs=[r for r in rows if r['task']=='pickplacecan' and int(r['pair'])==pair and r['arm']==arm]
            xs=[0]+[int(r['version']) for r in rs]
            axes[0,col].step(xs,[795.8]+[float(r['active_mean_steps']) for r in rs],where='post',color=colors[arm],label=arm)
            axes[1,col].step(xs,[0]+[int(r['active_violation_seeds']) for r in rs],where='post',color=colors[arm],label=arm)
        axes[0,col].set_title('PickPlaceCan / paired run {}'.format(pair));axes[1,col].set_ylim(-.2,5.3)
        axes[1,col].set_xlabel('Candidate slot');axes[0,col].grid(alpha=.2);axes[1,col].grid(alpha=.2)
    axes[0,0].set_ylabel('Deployed mean control steps');axes[1,0].set_ylabel('Deployed violation seeds / 5')
    axes[0,2].legend();fig.suptitle('Task-only lineages: gains, transient violations, and persistent violations',y=.995)
    finish(fig,'pickplacecan-evolution')


if __name__=='__main__':
    plot(sys.argv[1])

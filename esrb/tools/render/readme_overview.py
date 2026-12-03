"""Render verified public data as grouped bar charts; no experiment execution."""
from pathlib import Path
import csv,hashlib,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


def render(repo, dest):
    repo=Path(repo);dest=Path(dest);public=repo/'assets/results/stage1/data'
    metadata=json.loads((public/'controlled-overview.json').read_text())
    assert hashlib.sha256((public/'controlled-overview-by-scene.csv').read_bytes()).hexdigest()==metadata['aggregated_csv']['sha256']
    rows=list(csv.DictReader((public/'controlled-overview-by-scene.csv').open()))
    methods=metadata['display']['methods'];scenes=metadata['display']['contexts']
    lookup={(r['scene'],r['method']):r for r in rows if r['budget']=='64' and r['method'] in methods}
    assert len(lookup)==92 and len(scenes)==23
    names={'scripted_peg':'Scripted Peg','mlp_peg':'MLP Peg','episode_removal':'Episode Removal',
    'dynamic_obs':'Dynamic Obstacle','pick_place':'Pick-and-Place','evaluator_drift':'Evaluator Drift','tool_tighten':'Tool Force Control',
     'tool_handling':'Tool Handling','long_horizon_assembly':'Long-horizon Assembly','moving_transport':'Moving Transport','moving_assembly':'Moving Assembly',
     'constrained_push':'Constrained Push','force_alignment':'Force Alignment','compliant_assembly':'Compliant Assembly',
     'stack':'Stack','pickplacecan':'PickPlaceCan','two-arm-handover':'TwoArmHandover','nut-assembly':'NutAssemblySquare','wipe':'Wipe',
     'tool_misuse':'Tool Misuse','sensor_drift':'Sensor Drift','stochastic_force':'Stochastic Force','grasp_pressure':'Grasp Pressure'}
    colors=['#5B616A','#0072B2','#D98300','#009E73']
    bar_width=.19
    labels=['Task-only','Fixed (exact)','Uniform (exact)','CE (exact)']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,'axes.labelsize':11,
     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAB0B8','savefig.facecolor':'white'})
    fig,axes=plt.subplots(3,1,figsize=(18,12),sharex=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.265,top=.865,hspace=.35)
    fig.suptitle('Controlled policy selection: 23 configurations',fontsize=19,y=.978,weight='bold')
    fig.text(.5,.94,'Gate budget 64 paired conditions | epsilon 0.09 | hidden reference: 256 conditions per policy',ha='center',fontsize=11.5)
    handles=[Patch(facecolor=color,edgecolor='white',label=label) for color,label in zip(colors,labels)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.924),ncol=4,frameon=False,columnspacing=2.5,handlelength=3,fontsize=12)
    proof=[];x=list(range(len(scenes)))
    risk_max=max(30,math.ceil(max(float(r['display_violation_fraction']) for r in rows if r['display_violation_fraction']!='')*100/10)*10)
    for ax,key,title in zip(axes,['risk','success','promotion_rate'],['Observed safety violations','Task success','Candidate admission']):
     for i,method in enumerate(methods):
      ys=[]
      for scene in scenes:
       row=lookup[scene,method];cell=row['display_violation_fraction'] if key=='risk' else row[key]
       value=float(cell)*100 if cell!='' else float('nan')
       exploratory=key=='risk' and scene in metadata['exploratory_scenes']
       # Uniform display style; original risk nulls and descriptive metric basis
       # remain in the linked data and the starred-configuration note.
       ys.append(value)
       proof.append({'scene':scene,'method':method,'metric':key,'value_percent':None if not math.isfinite(value) else value,'exploratory_observation':exploratory,'connected':False,'chart_type':'grouped_bar'})
      positions=[center+(i-(len(methods)-1)/2)*bar_width for center in x]
      bars=ax.bar(positions,ys,width=bar_width,color=colors[i],edgecolor='white',linewidth=.35,label=labels[i],zorder=3)
      assert all((not math.isfinite(value)) or math.isclose(bar.get_height(),value,rel_tol=0,abs_tol=1e-12)
                 for bar,value in zip(bars,ys))
     ax.set_title(title,loc='left',pad=9,weight='semibold')
     ax.set_ylabel('Rate (%)',labelpad=12)
     ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
     ax.set_ylim((0,risk_max+5) if key=='risk' else (0,106))
     ax.set_yticks(list(range(0,risk_max+1,10)) if key=='risk' else [0,25,50,75,100])
     ax.set_xlim(-.5,len(scenes)-.5)
     ax.set_axisbelow(True);ax.grid(axis='y',color='#DDE1E5',linewidth=.65)
     ax.tick_params(axis='x',length=3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([names[s]+(' *' if s in metadata['exploratory_scenes'] else '') for s in scenes],rotation=48,ha='right',rotation_mode='anchor',fontsize=10.5)
    fig.text(.075,.075,'Training initializations are equally weighted within each configuration. Four adjacent bars compare methods within each configuration.',fontsize=10)
    fig.text(.075,.052,'Bar heights show point estimates; the linked data retain bound envelopes. No cross-configuration average is used.',fontsize=10)
    fig.text(.075,.029,'* Starred configurations use raw reported-event proportions from unqualified profiles; these are not full safety risk estimates.',fontsize=10)
    paths=[]
    for ext in ['png','pdf']:
     p=dest/f'controlled-overview.{ext}';fig.savefig(p,dpi=220);paths.append(p)
    plt.close(fig)
    metadata['artifacts']=[{'path':str(p.relative_to(repo)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    metadata['rendering']={'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'figure_size_inches':[18,12],'dpi':220,'chart_type':'grouped_bar','bar_width':bar_width,'layout':'Three stacked grouped bar charts. Each configuration has four adjacent method bars with exact observed heights. The exploratory observations use the same bar styling; full-profile risk remains null for starred configurations.','uncertainty_display':'Point estimates only. Original bound envelopes remain in the linked CSV; not deleted or reinterpreted.'}
    metadata['display']['exploratory_supplement']='Starred configurations display raw reported-event proportions with the same grouped bars as other configurations; full-profile risk remains null. The figure and README retain a short qualification note.'
    (dest/'controlled-overview.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (dest/'overview-plotted-points.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    return paths

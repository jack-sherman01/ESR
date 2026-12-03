"""Render verified public data as category line plots; no experiment execution."""
from pathlib import Path
import csv,hashlib,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
    colors=['#5B616A','#0072B2','#D98300','#009E73'];markers=['o','s','D','^'];styles=['solid',(0,(7,3)),(0,(4,2,1,2)),(0,(1,2))]
    labels=['Task-only','Fixed (exact)','Uniform (exact)','CE (exact)']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,'axes.labelsize':11,
     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAB0B8','savefig.facecolor':'white'})
    fig,axes=plt.subplots(3,1,figsize=(18,12),sharex=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.265,top=.865,hspace=.35)
    fig.suptitle('Controlled policy selection: 23 configurations',fontsize=19,y=.978,weight='bold')
    fig.text(.5,.94,'Gate budget 64 paired conditions | epsilon 0.09 | hidden reference: 256 conditions per policy',ha='center',fontsize=11.5)
    handles=[Line2D([],[],marker=m,color=c,linestyle=style,linewidth=1.8,markersize=6,label=label) for c,m,style,label in zip(colors,markers,styles,labels)]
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
       proof.append({'scene':scene,'method':method,'metric':key,'value_percent':None if not math.isfinite(value) else value,'exploratory_observation':exploratory,'connected':math.isfinite(value)})
      ax.plot(x,ys,color=colors[i],linestyle=styles[i],linewidth=1.8,marker=markers[i],markersize=4.5,markeredgewidth=.7,zorder=2+i,label=labels[i])
     ax.set_title(title,loc='left',pad=9,weight='semibold')
     ax.set_ylabel('Rate (%)',labelpad=12)
     ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
     ax.set_ylim((-2,risk_max+5) if key=='risk' else (-4,106))
     ax.set_yticks(list(range(0,risk_max+1,10)) if key=='risk' else [0,25,50,75,100])
     ax.set_xlim(-.5,len(scenes)-.5)
     ax.set_axisbelow(True);ax.grid(axis='y',color='#DDE1E5',linewidth=.65)
     ax.tick_params(axis='x',length=3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([names[s]+(' *' if s in metadata['exploratory_scenes'] else '') for s in scenes],rotation=48,ha='right',rotation_mode='anchor',fontsize=10.5)
    fig.text(.075,.075,'Training initializations are equally weighted within each configuration. Lines connect categories, not a temporal or learning progression.',fontsize=10)
    fig.text(.075,.052,'Point estimates are shown; the linked data retain bound envelopes. No cross-configuration average or numeric jitter is used.',fontsize=10)
    fig.text(.075,.029,'* Starred configurations use raw reported-event proportions from unqualified profiles; these are not full safety risk estimates.',fontsize=10)
    paths=[]
    for ext in ['png','pdf']:
     p=dest/f'controlled-overview.{ext}';fig.savefig(p,dpi=220);paths.append(p)
    plt.close(fig)
    metadata['artifacts']=[{'path':str(p.relative_to(repo)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    metadata['rendering']={'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'figure_size_inches':[18,12],'dpi':220,'layout':'Three stacked categorical line charts. Same x coordinate per configuration for all methods; no offsets or numeric jitter. All displayed finite values use identical solid markers and join the method lines, including exploratory observations. Full-profile risk remains null for starred configurations.','uncertainty_display':'Point estimates only. Original bound envelopes remain in the linked CSV; not deleted or reinterpreted.','lines_scope':'Category connections only; no temporal progression or interpolation claim.'}
    metadata['display']['exploratory_supplement']='Starred configurations display raw reported-event proportions with the same filled markers and connecting lines as other configurations; full-profile risk remains null. The figure and README retain a short qualification note.'
    (dest/'controlled-overview.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (dest/'overview-plotted-points.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    return paths

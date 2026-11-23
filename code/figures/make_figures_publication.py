"""Regenerate vector figures from archived aggregates in plot_data.json."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
REPO_ROOT=Path(__file__).resolve().parents[2]
OUT=REPO_ROOT/'figures'
OUT.mkdir(parents=True,exist_ok=True)
DATA_PATH=REPO_ROOT/'data'/'plot_data.json'
D=json.loads(DATA_PATH.read_text(encoding='utf-8'))
TEAL='#187F72'; LIGHT='#87AEA3'; DARK='#233B36'; GRAY='#606B67'; GRID='#E1E7E4'; RED='#B35D57'
BLUE='#557A9C'; GOLD='#C99A42'; PURPLE='#81749B'; PALE='#F5F7F6'
NEUTRAL='#666666'  # Achromatic marks for effect intervals that include zero.
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
 'font.size':11,'axes.labelsize':11,'axes.titlesize':11,'axes.titleweight':'normal',
 'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.edgecolor':'#68716D',
 'axes.linewidth':.7,'grid.color':GRID,'grid.linewidth':.6,'text.color':'#202622',
 'axes.labelcolor':'#202622','xtick.color':'#3C4741','ytick.color':'#3C4741',
 'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.06)
 fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.06)
 plt.close(fig)
def clean(ax,axis='y'):
 ax.spines[['top','right']].set_visible(False);ax.grid(axis=axis,zorder=0);ax.set_axisbelow(True)
def five_seed():
 f,axs=plt.subplots(1,2,figsize=(6.8,2.8),sharey=True,layout='constrained');d=D['five_seed'];y=np.arange(3)
 for ax,metric,title in zip(axs,['exact','pair'],['(a) Exact-match','(b) Pair accuracy']):
  ax.errorbar(d[metric]['mean'],y,xerr=d[metric]['sd'],fmt='o',color=TEAL,ecolor=LIGHT,elinewidth=2,capsize=4,ms=6,zorder=3)
  ax.set(xlim=(0,105),xticks=[0,20,40,60,80,100],xlabel='Accuracy (%)',title=title,yticks=y);clean(ax,'x')
 axs[0].set_yticklabels(d['splits']);axs[0].invert_yaxis();save(f,'fig2_qwen_five_seed')
def matched():
 f,axs=plt.subplots(1,2,figsize=(6.9,3.15),sharey=True,layout='constrained');x=np.arange(4)
 for ax,metric,title in zip(axs,['exact','pair'],['(a) Exact-match','(b) Pair accuracy']):
  for name,color,marker,ls in [('Qwen',TEAL,'o','-'),('Llama',LIGHT,'s','--')]:
   vals=D['matched'][name]['baseline'][metric];ax.plot(x,vals,color=color,marker=marker,ls=ls,lw=1.6,ms=5,label=name,zorder=3)
   for j,v in enumerate(vals):
    if j<2 and name=='Llama':continue
    ax.annotate(f'{v:.1f}',(j,v),xytext=(0,6 if name=='Qwen' else -12),textcoords='offset points',ha='center',fontsize=9,color=DARK)
  ax.set(ylim=(0,111),yticks=[0,20,40,60,80,100],xticks=x,xticklabels=['Dev','Test-ID','Family','Length'],title=title)
  clean(ax);ax.legend(loc='lower left',frameon=False)
 axs[0].set_ylabel('Accuracy (%)');save(f,'fig3_matched_four_split')
def errors():
 f,a=plt.subplots(figsize=(6.8,2.9),layout='constrained');x=np.arange(2);w=.28
 for offset,key,color,label in [(-w/2,'fr',TEAL,'False rejection'),(w/2,'fa',LIGHT,'False acceptance')]:
  nums=np.array(D['errors'][key]['counts']);den=np.array(D['errors'][key]['denominators']);v=100*nums/den
  a.bar(x+offset,v,w,color=color,edgecolor=GRAY,lw=.45,label=label,zorder=3)
  for xx,yy,n,d in zip(x+offset,v,nums,den):a.text(xx,yy+.45,f'{yy:.2f}%'+chr(10)+f'{n}/{d}',ha='center',va='bottom',fontsize=9.5)
 a.set(xticks=x,xticklabels=['Family OOD','Length subset'],ylim=(0,20),yticks=[0,5,10,15,20],ylabel='Class-specific error rate (%)')
 a.legend(loc='upper right',frameon=False);clean(a);save(f,'fig4_error_profile')
def heatmap():
 f,axs=plt.subplots(1,2,figsize=(7.25,3.55),sharey=True,layout='constrained')
 cmap=LinearSegmentedColormap.from_list('protocol_diverging',[RED,'#FAFBFA',TEAL]);norm=TwoSlopeNorm(vmin=-25,vcenter=0,vmax=25)
 splits=['Dev','Test-ID','Family','Length'];cols=['Guarded\nExact','Schema\nExact','Guarded\nPair','Schema\nPair'];ims=[]
 for ax,model in zip(axs,['Qwen','Llama']):
  d=D['matched'][model];rows=[]
  for i in range(4):rows.append([d[c][m][i]-d['baseline'][m][i] for m in ['exact','pair'] for c in ['guarded','schema']])
  v=np.round(rows,2);im=ax.imshow(v,cmap=cmap,norm=norm,aspect='auto');ims.append(im)
  ax.set(xticks=np.arange(4),xticklabels=cols,yticks=np.arange(4),yticklabels=splits,title=model)
  ax.tick_params(length=0,pad=5);ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
  ax.grid(which='minor',color='white',lw=2);ax.tick_params(which='minor',bottom=False,left=False)
  for i in range(4):
   for j in range(4):
    val=v[i,j];ax.text(j,i,'0.00' if val==0 else f'{val:+.2f}',ha='center',va='center',fontsize=8.6,color='white' if abs(val)>17 else DARK)
  for j in range(4):
   positive=v[:,j][v[:,j]>0]
   if positive.size:
    vmax=positive.max()
    for i in np.flatnonzero(v[:,j]==vmax):ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,fill=False,ec=DARK,lw=1))
 axs[0].set_ylabel('Evaluation split')
 c=f.colorbar(ims[0],ax=axs,pad=.025,fraction=.035,shrink=.9);c.set_label('Change from baseline (pp)');c.set_ticks([-25,-12.5,0,12.5,25]);c.outline.set_linewidth(.5)
 save(f,'fig6_prompt_delta_heatmap')
def distribution():
 f,a=plt.subplots(figsize=(7.3,3.15),layout='constrained');cats=D['locations']['categories']
 colors=[TEAL,LIGHT,GOLD,BLUE,PURPLE];ys=[1,0];keys=['family','length'];labels=['Family OOD','Length subset']
 for y,key,label in zip(ys,keys,labels):
  n=np.array(D['locations'][key]);total=int(n.sum());left=0
  for i,(count,color) in enumerate(zip(n,colors)):
   share=100*count/total
   a.barh(y,share,left=left,height=.48,color=color,edgecolor='white',lw=.9,zorder=3)
   if share>=8:a.text(left+share/2,y,f'{count}\n{share:.0f}%',ha='center',va='center',fontsize=8.3,color='white' if color in [TEAL,BLUE,PURPLE] else DARK,fontweight='bold')
   left+=share
  a.text(-1.5,y,f'{label}\n(n={total})',ha='right',va='center',fontsize=9.5,color=DARK,fontweight='bold')
 a.set(xlim=(0,100),ylim=(-.58,1.58),xticks=[0,20,40,60,80,100],xlabel='Share of audited false rejections (%)',yticks=[])
 a.spines[['top','right','left']].set_visible(False);a.grid(axis='x',zorder=0);a.set_axisbelow(True)
 handles=[Rectangle((0,0),1,1,fc=c,ec='none') for c in colors]
 labs=[f'{c}  (Family {D["locations"]["family"][i]}; Length {D["locations"]["length"][i]})' for i,c in enumerate(cats)]
 a.legend(handles,labs,loc='lower center',bbox_to_anchor=(.5,-.46),ncol=2,frameon=False,fontsize=8.2,columnspacing=1.6,handlelength=1.0)
 save(f,'fig7_error_location_distribution')
def confirmation_effects():
 d=D['confirm_effects']; y=np.arange(len(d['metric']))
 est=np.array(d['delta_pp']); lo=np.array(d['ci_low']); hi=np.array(d['ci_high'])
 dirs=d['beneficial_direction']; colors=[]
 for low,high,direction in zip(lo,hi,dirs):
  if direction=='higher':
   colors.append(TEAL if low>0 else (RED if high<0 else NEUTRAL))
  else:
   colors.append(TEAL if high<0 else (RED if low>0 else NEUTRAL))
 f,a=plt.subplots(figsize=(6.8,3.55),layout='constrained')
 for i,(v,low,high,color) in enumerate(zip(est,lo,hi,colors)):
  a.errorbar(v,i,xerr=[[v-low],[high-v]],fmt='o',color=color,ecolor=color,
             elinewidth=1.7,capsize=3.3,ms=5.5,zorder=3)
  a.annotate(f'{v:+.2f}',(v,i),xytext=(0,8),textcoords='offset points',
             ha='center',va='bottom',fontsize=8.8,color=DARK)
 a.axvline(0,color=NEUTRAL,lw=.9,ls=(0,(3,2)),zorder=1)
 a.set(yticks=y,yticklabels=d['metric'],ylim=(len(y)-.45,-.65),
       xlim=(-5.1,3.0),xticks=[-4,-2,0,2],
       xlabel='Guarded minus baseline (percentage points)',
       title='Paired prompt effects on the confirmation set')
 clean(a,'x')
 save(f,'fig8_confirmation_effects')
def attention_head_audit():
 f,a=plt.subplots(figsize=(7.0,3.75));a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
 a.text(.02,.96,'CURRENT STUDY  |  behavioral evidence',ha='left',va='center',fontsize=10.3,fontweight='bold',color=BLUE)
 a.add_patch(FancyBboxPatch((.012,.55),.976,.34,boxstyle='round,pad=0.009,rounding_size=.014',lw=.8,ec='#B6C8D3',fc='#F4F7F9'))
 def card(x,y,w,h,title,detail,fill,edge,title_size=9.3,detail_size=8.5):
  a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=.012',lw=.85,ec=edge,fc=fill))
  a.text(x+w/2,y+h*.64,title,ha='center',va='center',fontsize=title_size,fontweight='bold',color=DARK,linespacing=1.14)
  a.text(x+w/2,y+h*.27,detail,ha='center',va='center',fontsize=detail_size,color=GRAY,linespacing=1.12)
 xs=[.034,.278,.522,.766];w=.20;y=.625;h=.19
 card(xs[0],y,w,h,'Protocol traces','rules + events','#FFFFFF',BLUE)
 card(xs[1],y,w,h,'Fine-tuned LM','Qwen / Llama','#FFFFFF',TEAL)
 card(xs[2],y,w,h,'Structured output','states + validity','#FFFFFF',GOLD)
 card(xs[3],y,w,h,'Replay scoring','behavioral metrics','#FFFFFF',PURPLE)
 for i in range(3):
  a.add_patch(FancyArrowPatch((xs[i]+w+.006,y+h/2),(xs[i+1]-.006,y+h/2),arrowstyle='-|>',mutation_scale=10,lw=.85,color=GRAY))
 a.text(.5,.575,'Observed outputs only; no head activations or head interventions were collected.',ha='center',va='center',fontsize=8.8,color=GRAY,style='italic')
 a.text(.02,.475,'PROPOSED FOLLOW-UP  |  head-level causal test  (not run in this study)',ha='left',va='center',fontsize=10.1,fontweight='bold',color=PURPLE)
 a.add_patch(FancyBboxPatch((.012,.08),.976,.34,boxstyle='round,pad=0.009,rounding_size=.014',lw=.9,ec=PURPLE,fc='#F6F3F8',linestyle=(0,(3,2))))
 y=.16;h=.19
 for i,(title,detail,fill,edge) in enumerate([
  ('Record head\nsignals','held-out\nlayer × head','#EAF1F5',BLUE),
  ('Intervene on\nselected heads','targeted vs.\nmatched random','#EAF3F0',TEAL),
  ('Replay the\nsame pairs','same rules +\npaired inputs','#F8F1E2',GOLD),
  ('Compare paired\neffects','validity · trajectory\n· pair accuracy','#F0EDF4',PURPLE)]):
  card(xs[i],y,w,h,title,detail,fill,edge,title_size=8.3,detail_size=7.5)
  if i<3:
   a.add_patch(FancyArrowPatch((xs[i]+w+.006,y+h/2),(xs[i+1]-.006,y+h/2),arrowstyle='-|>',mutation_scale=10,lw=.9,color=PURPLE))
 a.text(.5,.035,'Conceptual design only — no attention-head scores or causal head attribution are reported.',ha='center',va='center',fontsize=8.5,color=GRAY,style='italic')
 save(f,'fig10_attention_head_audit')
from make_audit_diagrams import workflow, snapshots_rich, cases

if __name__=='__main__':
 for fn in [workflow,snapshots_rich,five_seed,matched,errors,cases,heatmap,distribution,confirmation_effects]:fn()
 print('Regenerated nine archived-data figure variants and their PNG previews.')

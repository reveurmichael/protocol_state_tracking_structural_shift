"""Manuscript diagrams: recorded cases and experimental design, no invented scores.

Evidence: manuscript Tables seed44-slices / llama-diagnostic, representative
case descriptions, and Sections 3--4. Symbols e_i and Delta_i are schematic
event/record identifiers; their names and state contents are not reconstructed.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle, Ellipse
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
TEAL, BLUE, GOLD, PURPLE = '#187F72', '#557A9C', '#B88730', '#81749B'
RED, INK, GRAY, LINE = '#B35D57', '#233B36', '#606B67', '#DCE4E0'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42})

def canvas(height):
    f = plt.figure(figsize=(6.7, height))
    a = f.add_axes([.015, .015, .97, .97])
    a.set(xlim=(0, 100), ylim=(0, 100)); a.axis('off')
    return f, a

def txt(a, x, y, s, size=12, color=INK, weight='normal', ha='left', va='center', **kw):
    return a.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, **kw)

def arrow(a, p, q, color=GRAY, **kw):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11,
                              linewidth=1.15, color=color, **kw))

def band(a, x, y, w, title, color, fill):
    a.add_patch(Rectangle((x, y-3.5), w, 7, fc=fill, ec='none', zorder=0))
    a.plot([x,x],[y-3.5,y+3.5], color=color, lw=2.3)
    txt(a, x+2, y, title, 13, weight='bold', color=color)

def doc(a, x, y, color, w=8, h=11):
    # A ruled document represents the explicit transition specification.
    a.add_patch(Rectangle((x-1,y+1),w,h,fc='white',ec=color,lw=.8))
    a.add_patch(Rectangle((x,y),w,h,fc='white',ec=color,lw=1.1))
    for dy in [3,5.4,7.8]:
        a.plot([x+1.5,x+w-1.3],[y+dy,y+dy],color=color,lw=1)

def model_icon(a,x,y):
    # An abstract network denotes the model, not measured neurons or heads.
    for x1,x2,n1,n2 in [(x,x+5,2,3),(x+5,x+10,3,2)]:
        ys1=np.linspace(y-3,y+3,n1); ys2=np.linspace(y-3,y+3,n2)
        for yy1 in ys1:
            for yy2 in ys2:a.plot([x1,x2],[yy1,yy2],color=BLUE,alpha=.48,lw=.7)
    for dx,n in [(0,2),(5,3),(10,2)]:
        for yy in np.linspace(y-3,y+3,n):a.plot(x+dx,yy,'o',ms=5.2,mfc='white',mec=BLUE,mew=1.1)

def check(a,x,y,ok,color=None):
    c=color or (TEAL if ok else RED)
    if ok:a.plot([x-1,x-.15,x+1.6],[y,y-1.1,y+1.3],color=c,lw=1.7,solid_capstyle='round')
    else:
        a.plot([x-1,x+1],[y-1,y+1],color=c,lw=1.5)
        a.plot([x-1,x+1],[y+1,y-1],color=c,lw=1.5)

def save(f,name):
    # Fixed canvas preserves type size and prevents silent bbox-driven shrinkage.
    f.savefig(OUT/(name+'.pdf'),facecolor='white')
    f.savefig(OUT/(name+'.png'),dpi=210,facecolor='white')
    plt.close(f)

def workflow():
    f,a=canvas(6.0)
    band(a,1,95,98,'01  One protocol, one four-event input',BLUE,'#EBF1F6')
    doc(a,5,76,BLUE)
    txt(a,17,84,'Transition rules',12.2,weight='bold')
    txt(a,17,78,r'Initial state $c_0$',12)
    arrow(a,(40,81),(48,81),BLUE)
    for i,x in enumerate([53,65,77,89],1):
        if i<4:arrow(a,(x+2.3,81),(x+9.7,81),TEAL)
        a.plot(x,81,'o',ms=15,mfc='#EAF3F0',mec=TEAL,mew=1)
        txt(a,x,81,rf'$e_{i}$',12.5,ha='center')
    txt(a,70,74,'All four events are legal',11.8,ha='center',color=TEAL)
    # Recorded example: seed44, v2_p_0003 / pair_001_valid (Appendix S2).
    txt(a,50,69,'Same input, two execution paths',10.7,ha='center',color=GRAY)
    # The same input branches to independently produced model/reference outputs.
    a.plot([50,50],[66,64],color=GRAY,lw=1.1)
    a.plot([25,75],[64,64],color=GRAY,lw=1.1)
    arrow(a,(25,64),(25,61));arrow(a,(75,64),(75,61))
    band(a,1,57.5,46,'02a  Model generation',BLUE,'#EBF1F6')
    band(a,53,57.5,46,'02b  Deterministic replay',TEAL,'#EAF3F0')
    model_icon(a,5,48)
    txt(a,19,49.5,'Qwen3-8B',12.2,weight='bold')
    txt(a,19,44.8,'Qwen run 3 checkpoint',11.3)
    # Terminal icon denotes the deterministic replay program.
    a.add_patch(Rectangle((57,43.5),10,10,fc='white',ec=TEAL,lw=1))
    a.plot([57,67],[51.3,51.3],color=TEAL,lw=.7)
    a.plot([59,61,59],[49.2,47.5,45.8],color=TEAL,lw=1.2)
    a.plot([62.5,65],[45.8,45.8],color=TEAL,lw=1.2)
    txt(a,71,49.5,'Execute the rules',12.1,weight='bold')
    txt(a,71,44.8,'Reference output',11.3)
    arrow(a,(25,42),(25,38),BLUE);arrow(a,(75,42),(75,38),TEAL)
    band(a,1,34,98,'03  Compare each output field',GOLD,'#F8F1E2')
    # Values below are recorded in the input-end false-rejection case.
    txt(a,3,27,'Field',11.5,weight='bold')
    txt(a,48,27,'Model',11.5,ha='center',weight='bold',color=BLUE)
    txt(a,72,27,'Replay',11.5,ha='center',weight='bold',color=TEAL)
    txt(a,93,27,'Match',11.5,ha='center',weight='bold')
    a.plot([1,99],[23.8,23.8],color=LINE,lw=.9)
    for y,label,left,right,ok in [
        (20,'Validity','Invalid','Valid',False),
        (14,'State-change records',r'$\Delta_{1:4}$',r'$\Delta_{1:4}$',True),
        (8,'First invalid step','5','None',False)]:
        a.add_patch(Rectangle((1,y-2.5),98,5,fc='#EAF3F0' if ok else '#FAF0EE',ec='none'))
        txt(a,3,y,label,11.7)
        txt(a,48,y,left,12,ha='center',color=TEAL if ok else RED)
        txt(a,72,y,right,12,ha='center',color=TEAL)
        check(a,93,y,ok)
    txt(a,50,1.5,'Correct trajectory  +  incorrect validity  =  failed complete prediction',11.0,
        ha='center',weight='bold')
    save(f,'fig1_evaluation_workflow')

def snapshots_rich():
    f,a=canvas(8.0)
    def section(x,y,w,title,color,fill):
        a.add_patch(Rectangle((x,y-2.5),w,5,fc=fill,ec='none',zorder=0))
        a.plot([x,x],[y-2.5,y+2.5],color=color,lw=2.3)
        txt(a,x+2,y,title,12.4,weight='bold',color=color)
    section(1,96,98,'Split membership: Length is contained in Family OOD',BLUE,'#EBF1F6')
    # Set enclosure communicates containment, not performance or proportional area.
    a.add_patch(Ellipse((15,85),25,13,fc='#EBF1F6',ec=BLUE,lw=1))
    txt(a,15,87,'Test-ID',12.2,ha='center',weight='bold')
    txt(a,15,82.6,'360 traces',11.8,ha='center')
    a.add_patch(Ellipse((66,85),65,15,fc='#F5F8F6',ec=TEAL,lw=1.15))
    txt(a,53,88.7,'Family OOD: 1,200',12.1,ha='center',weight='bold',color=TEAL)
    txt(a,52,82.9,'Shorter group: 980',11.4,ha='center')
    a.add_patch(Ellipse((81,84),23.5,8,fc='#F8F1E2',ec=GOLD,lw=1))
    txt(a,81,85.7,'Length',11.7,ha='center',weight='bold',color=GOLD)
    txt(a,81,82.3,'220 traces',11.2,ha='center')
    # A: actual seed coverage; a dash means this experiment was unavailable.
    section(1,73.5,47,'A  Qwen run coverage',BLUE,'#EBF1F6')
    section(52,73.5,47,'B  Matched prompt comparison',TEAL,'#EAF3F0')
    txt(a,3,66.5,'Split / run',11.0,weight='bold')
    xs=[24,29,34,39,44]
    for x,run in zip(xs,range(1,6)):txt(a,x,66.5,f'Run\n{run}',11,ha='center',color=BLUE,linespacing=1.05)
    for yy,label in [(61.5,'Test-ID'),(57.2,'Family'),(52.9,'Length'),(48.6,'Nested (400)')]:
        txt(a,3,yy,label,11.1)
        for i,x in enumerate(xs):
            if label.startswith('Nested') and i>2:txt(a,x,yy,'-',12,ha='center',color=GRAY)
            else:a.plot(x,yy,'o',ms=4.5,mec=BLUE,mfc=BLUE)
    txt(a,24,44.3,'Mean and sample SD across runs',10.8,ha='center',color=BLUE)
    # B: each dot is a model-prompt condition evaluated on all four shared splits.
    for x,s in [(74,'Baseline'),(84,'Guarded'),(94,'Schema')]:txt(a,x,66.5,s,10.3,ha='center',color=TEAL)
    for yy,s in [(60.5,'Qwen'),(54.3,'Llama')]:
        txt(a,54,yy,s,11.2)
        for x in [74,84,94]:a.plot(x,yy,'o',ms=6.0,mfc=TEAL,mec=TEAL)
    txt(a,75.5,48.3,'Each condition: Dev / ID / Family / Length',10.4,ha='center')
    txt(a,75.5,44.3,'Dev contains 360 traces',10.8,ha='center',color=TEAL)
    # C: the earlier prompt confirmation is separate from projection confirmation.
    section(1,39.5,98,'C  Prompt confirmation: paired changes',GOLD,'#F8F1E2')
    txt(a,50,34.1,'512 traces  ×  3 adapters  ×  2 prompts  =  3,072 predictions',11.8,
        ha='center',weight='bold')
    # Pair edges mean a valid and an invalid trace share the protocol/context.
    a.plot([7,19],[29.6,29.6],color=GOLD,lw=1)
    a.plot(7,29.6,'o',ms=6,mfc=TEAL,mec=TEAL)
    a.plot(19,29.6,'o',ms=6,mfc='white',mec=RED,mew=1.3)
    txt(a,13,25.8,'256 valid-invalid pairs',10.3,ha='center')
    arrow(a,(25,29.6),(33,29.6),GOLD)
    txt(a,47,29.6,'Baseline vs. guarded',11.4,ha='center')
    txt(a,47,25.8,'Paired metric changes (pp)',10.4,ha='center')
    arrow(a,(64,29.6),(72,29.6),GOLD)
    a.plot([78,94],[29.6,29.6],color=GOLD,lw=1.4)
    for x in [78,94]:a.plot([x,x],[28.5,30.7],color=GOLD,lw=1.4)
    txt(a,86,25.8,'95% interval',11.3,ha='center',color=GOLD)
    txt(a,50,22.3,'10,000 protocol-cluster resamples',10.8,ha='center',color=GRAY)
    # D: E2 and E3 use the same two checkpoints and frozen target, not new runs.
    section(1,17.5,98,'D  Projection studies: fixed Qwen run 3 and Qwen run 5',PURPLE,'#F0EDF4')
    txt(a,24.5,11.4,'E2  New-protocol confirmation',11.3,ha='center',weight='bold',color=GOLD)
    txt(a,75.5,11.4,'E3  Original-task backtest',11.3,ha='center',weight='bold',color=BLUE)
    for yy,left,right in [
        (8.0,'192 new groups; 768 inputs per task','Reused Test-ID / Family inputs'),
        (5.0,'Lookup + history; three fixed controls','Length derived from Family outputs'),
        (2.0,'Adjusted primary lookup intervals','Same target; exploratory paired effects')]:
        txt(a,24.5,yy,left,10.3,ha='center')
        txt(a,75.5,yy,right,10.3,ha='center')
    arrow(a,(48,7),(52,7),PURPLE)
    # Check all visible labels against the fixed canvas before export.
    f.canvas.draw(); renderer=f.canvas.get_renderer(); fw,fh=f.canvas.get_width_height()
    for label in f.findobj(matplotlib.text.Text):
        if not label.get_visible() or not label.get_text():continue
        box=label.get_window_extent(renderer)
        if box.x0<-.5 or box.x1>fw+.5 or box.y0<-.5 or box.y1>fh+.5:
            raise RuntimeError('Snapshot label outside canvas: '+label.get_text())
    save(f,'fig9_evaluation_snapshots')

def cases():
    f,axs=plt.subplots(3,1,figsize=(6.7,5.8))
    f.subplots_adjust(left=.015,right=.985,bottom=.025,top=.985,hspace=.18)
    desc=[('Input-end boundary',4,5,'v2_p_0003 / pair_001_valid'),
          ('Terminal boundary',8,8,'v2_p_0006 / pair_004_valid'),
          ('Legal self-loop',4,2,'v2_p_0018 / pair_001_valid')]
    for idx,(a,(title,n,k,ident)) in enumerate(zip(axs,desc)):
        a.set(xlim=(0,100),ylim=(0,100));a.axis('off')
        txt(a,1,94,f'({chr(97+idx)}) {title}',13.5,weight='bold')
        # Keep the recorded case ID in the generator and Appendix S2,
        # rather than interrupting the reader's comparison of the timelines.
        a.plot([1,99],[84,84],color=LINE,lw=.8)
        for yy,lab in [(62,'Replay'),(25,'Model')]:txt(a,1,yy,lab,12.3)
        xs=16+np.arange(n)*9.5
        a.plot(xs,[62]*n,color=TEAL,lw=1.35)
        for j,x in enumerate(xs,1):
            a.plot(x,62,'o',mfc='white' if idx==2 and j>1 else TEAL,mec=TEAL,ms=6.4,mew=1.2)
            txt(a,x,48,str(j),11.5,ha='center')
        retained=n if idx==0 else k-1
        a.plot(xs[:retained],[25]*retained,'o-',color=TEAL,lw=1.35,ms=5.8)
        if retained<n:a.plot([xs[retained-1],xs[-1]],[25,25],ls=':',color=GRAY,lw=1.2)
        badx=16+(k-1)*9.5
        a.plot(badx,25,'x',color=RED,ms=9,mew=1.65)
        txt(a,badx,9,f'k = {k}',11.5,ha='center',color=RED)
        end=xs[-1]+4.3
        a.plot([end,end],[18,69],color=GRAY,lw=.85,ls='--')
        if idx==0:
            a.plot([xs[-1],badx],[25,25],ls=':',color=RED,lw=1.15)
            txt(a,badx+2,65,'no event',11.5,ha='center',color=GRAY)
            txt(a,68,48,'All four records correct;\nvalid trace rejected.',12.1,linespacing=1.2)
        elif idx==1:
            a.plot(xs[-1],62,'o',mfc='none',mec=TEAL,ms=10,mew=.85)
            txt(a,end+2.3,65,'end',11.8,color=GRAY)
        else:
            for j,x in enumerate(xs):txt(a,x,74,'OPEN' if j==0 else 'RETRY',10.5,ha='center')
            txt(a,62,48,'Each RETRY is legal;\nthe state is unchanged.',12.1,linespacing=1.2)
    save(f,'fig5_representative_cases')

if __name__ == '__main__':
    workflow(); snapshots_rich(); cases()
    print('Rebuilt three diagrams from recorded cases and experiment design.')

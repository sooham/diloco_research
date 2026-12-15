"""Numerical figures for the B–E evidence review. Run compare.py first."""
from compare import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

ink='#152E44'; soft='#485F70'; light='#DCE5E9'; blue='#195CAA'; teal='#00796C'; orange='#BC4A19'; plum='#7C458D'
colors={1:blue,.75:teal,.5:orange}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'text.color':ink,'axes.labelcolor':ink,
'axes.edgecolor':light,'xtick.color':soft,'ytick.color':soft,'axes.titleweight':'bold','axes.titlelocation':'left',
'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0,
'axes.axisbelow':True, 'axes.labelpad':9,'axes.titlepad':12,'lines.solid_capstyle':'round',
'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white'})
(root/'figures').mkdir(exist_ok=True)
def header(fig,label,title,subtitle):
    fig.text(.045,.95,label,fontsize=10,color=teal,weight='bold',va='top')
    fig.text(.045,.896,title,fontsize=19.8,weight='bold',va='top')
    fig.text(.045,.824,subtitle,fontsize=11.5,color=soft,va='top')
def finish(fig,name,foot):
    fig.text(.045,.037,foot,fontsize=10,color=soft,va='bottom')
    fig.savefig(root/'figures'/f'{name}.png',dpi=172)
    plt.close(fig)
def simple(ax):
    ax.grid(axis='y',color=light,lw=.8)
    ax.tick_params(pad=6,labelsize=10.5)
def label(ax,s):ax.set_title(s,fontsize=13,color=ink,loc='left')
def legend(fig,items,x=.06,y=.731,ncol=4):
    handles=[Line2D([],[],marker='o',color=c,markeredgecolor='white',lw=2.3,label=txt,markersize=8) for c,txt in items]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(x,y),ncol=ncol,fontsize=10.6,handlelength=2.1,columnspacing=1.8,borderaxespad=0)
def masks():
    fig=plt.figure(figsize=(12.6,7.6))
    header(fig,'01    /    MODEL DESIGN','How four workers cover one 12-block Transformer',
           'A colored square means the worker trains that block. Blank positions pass the hidden state through unchanged.')
    for j,(k,name,c) in enumerate([('B3','Full DiLoCo',blue),('B6','75% coverage',teal),('B9','50% coverage',orange)]):
        mask=profiles[k]['masks']; assert mask==profiles['C'+k[1]]['masks']
        y=.555-j*.212
        ax=fig.add_axes([.236,y,.54,.16]);ax.set(xlim=(0,12),ylim=(4,0))
        for rid,row in enumerate(mask):
            for idx,entry in enumerate(row):
                ax.add_patch(FancyBboxPatch((idx+.04,rid+.055),.91,.88,boxstyle='round,pad=0,rounding_size=.085',
                                         ec='none',fc=c if entry else '#EBF0F3'))
        ax.set_yticks(np.arange(4)+.5,[f'GPU {i}' for i in range(4)],fontsize=10)
        ax.set_xticks(np.arange(12)+.5,[str(i) for i in range(1,13)] if not j else ['']*12,fontsize=10)
        ax.xaxis.tick_top()
        for sp in ax.spines.values():sp.set_visible(False)
        fig.text(.045,y+.092,name,fontsize=13.3,color=c,weight='bold')
        fig.text(.045,y+.047,f'{sum(mask[0])} blocks / GPU',fontsize=11,color=soft)
        n=sum(v[0] for v in mask)
        fig.text(.798,y+.092,f'{n} holders / block',color=c,fontsize=12.7,weight='bold')
        fig.text(.798,y+.047,f"{profiles[k]['overlap'][0][1]} shared / GPU pair",fontsize=10.8,color=soft)
    finish(fig,'01-masks','Block numbers start at 1. Every worker also trains the shared token embedding, tied output weights and final normalization.')
def family():
    t=table('BC-family')
    fig,axs=plt.subplots(2,2,figsize=(12.8,8.65));fig.subplots_adjust(left=.099,right=.96,bottom=.152,top=.64,wspace=.20,hspace=.60)
    header(fig,'02    /    B AND C     •     SEED 101','The preferred coverage depends on what is held fixed',
       'Best combined loss minus best DiLoCo loss, minimizing over H within each family. Below zero favors combined training.')
    legend(fig,[(teal,'75% coverage'),(orange,'50% coverage')],.086,.735)
    for j,(s,scale) in enumerate(stages.items()):
        for row,(metric,title) in enumerate([('flops','Training compute'),('training','Modeled training transfer')]):
            ax=axs[row,j];simple(ax)
            label(ax,f'{scale}   /   {title}')
            for cov,col in [(.75,teal),(.5,orange)]:
                rows=[r for r in t if r['phase']==s and r['metric']==metric and float(r['coverage'])==cov]
                x=np.arange(len(rows))
                vals=np.array([float(r['gap']) for r in rows])
                ax.plot(x,vals,'-o',c=col,markeredgecolor='white',ms=9,lw=2.4)
                for xx,v in zip(x,vals):
                    offset=10 if cov==.5 else -16
                    if s=='B' and not row and not xx:offset=-15 if cov==.5 else 16
                    ax.annotate(f'{v:+.3f}',(xx,v),xytext=(0,offset),textcoords='offset points',ha='center',color=col,fontsize=10,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.6))
            ax.axhline(0,color=ink,lw=1)
            if not row:
                ax.set_xticks(x,[f"{float(r['budget'])/1e15:.2f} PF" for r in rows]);ax.set_ylim(-.116,.206)
                ax.set_yticks([-.1,0,.1,.2])
            else:
                ax.set_xticks(x,[f"{float(r['budget'])/1e9:.2f} GB" for r in rows]);ax.set_ylim(-.10,.175)
                ax.set_yticks([-.1,0,.1])
            ax.set_xlim(-.24,x[-1]+.24)
            if j==0:ax.set_ylabel('Loss gap (nats/token)',fontsize=10)
    finish(fig,'02-budgets','PF = 10¹⁵ training operations. Each point uses the latest recorded loss inside its budget. The 400M low-GB result includes C6.')
def accounting():
    t=table('BC-accounting')
    fig,axs=plt.subplots(1,2,figsize=(13,7.05));fig.subplots_adjust(left=.222,right=.957,bottom=.144,top=.611,wspace=.2)
    header(fig,'03    /    ACCOUNTING SENSITIVITY     •     SEED 101','How much of the apparent saving survives?',
        'H200 masks versus full DiLoCo H200. Positive values mean fewer bytes. The dashed line marks the 20% goal.')
    legend(fig,[(teal,'75% coverage'),(orange,'50% coverage')],.21,.727)
    for j,(s,scale) in enumerate(stages.items()):
        ax=axs[j];label(ax,scale)
        yvals=np.arange(5)[::-1]
        ax.set_yticks(yvals,['Training to Q','Operands to Q','Training + rebuild to Q','Matched loss¹','Matched + rebuild¹'] if j==0 else ['']*5)
        ax.tick_params(axis='y',pad=12,labelsize=10.9)
        ax.set_xlim(-14,44);ax.set_xticks([-10,0,10,20,30,40],['−10%','0%','10%','20%','30%','40%'],fontsize=10)
        ax.set_ylim(-.6,4.6);ax.grid(axis='x',color=light)
        ax.axvline(0,c=soft,lw=1.1);ax.axvline(20,c=plum,ls='--',lw=1.5)
        for i,c in [(6,teal),(9,orange)]:
            a,b=[r for r in t if r['slot']==s+str(i)]
            values=[float(a[f]) for f in ['transfer_saving_pct','operand_saving_pct','with_reconstruction_saving_pct']]+[float(b[f]) for f in ['transfer_saving_pct','with_reconstruction_saving_pct']]
            for y,v in zip(yvals,values):
                row=y+(.166 if i==6 else -.166)
                ax.hlines(row,0,v,color=c,lw=3.1);ax.scatter(v,row,s=59,color=c,ec='white',zorder=3)
                ax.text(v+(1.55 if v>=0 else -1.55),row,f'{v:.1f}',ha='left' if v>=0 else 'right',va='center',color=c,weight='bold',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    finish(fig,'03-accounting','¹ First single observation matching DiLoCo’s qualifying loss. Rebuild adds actual missing-tensor payloads. Operands use a separate denominator.')
def joint():
    t=table('BC-joint')
    fig,axs=plt.subplots(1,2,figsize=(12.8,6.85));fig.subplots_adjust(left=.097,right=.953,top=.645,wspace=.21,bottom=.205)
    header(fig,'04    /    EXPLORATORY CHECK     •     B AND C','Early gains fade when all three cost limits apply',
       'For each DiLoCo H200 checkpoint, find the lowest observed combined loss within the transfer, compute and data limits.')
    for j,(s,scale) in enumerate(stages.items()):
        ax=axs[j];simple(ax);label(ax,scale)
        rows=[r for r in t if r['phase']==s and r['view']=='all']
        xx=[int(r['ref_step']) for r in rows];yy=[float(r['gap']) for r in rows]
        ax.axhline(0,lw=1.2,c=ink)
        ax.axhspan(-.35,0,color='#EDF6F4',alpha=.75,zorder=-3)
        if j:
            ax.plot(xx,[float(r['gap']) for r in t if r['view']=='without_C6'],'--',lw=1.8,color=plum)
            ax.text(2240,.089,'Excluding C6',ha='center',color=plum,fontsize=10.1)
        ax.plot(xx,yy,lw=1.7,color=soft,alpha=.75)
        for x,y,r in zip(xx,yy,rows):
            col=orange if r['slot'][-1]=='9' else teal
            ax.scatter(x,y,s=83,color=col,zorder=4,edgecolors='white')
            ax.annotate(r['slot'],(x,y),textcoords='offset points',xytext=(0,-18 if y>-.245 else 12),ha='center',color=col,weight='bold',fontsize=9.8,bbox=dict(facecolor='white',edgecolor='none',pad=.45))
        ax.set(xlim=(1110,2490),ylim=(-.33,.12),xticks=xx,yticks=[-.3,-.2,-.1,0,.1],xlabel='DiLoCo H200 update')
        if j==0:ax.set_ylabel('Combined − DiLoCo (nats/token)')
    finish(fig,'04-joint','Limits relative to the full-model point are 80% of modeled training bytes, 110% of FLOPs and 180% of tokens. Negative gaps favor combined.')
def holdout():
    t=table('D-paired')
    fig,axs=plt.subplots(1,2,figsize=(12.8,6.9));fig.subplots_adjust(left=.093,right=.953,top=.62,wspace=.23,bottom=.203)
    header(fig,'05    /    D     •     CONFIRMATION','The holdout safeguard fails against every interval',
       'Each row compares the selected 50% H200 arm with one full-model reference. Positive gaps favor DiLoCo.')
    handles=[Line2D([],[],marker='o',color=soft,lw=0,ms=6.5,label='Seed difference'),
             Line2D([],[],marker='D',color=blue,lw=0,ms=7,label='Paired mean'),
             Line2D([],[],marker='|',color=plum,lw=1.8,ms=11,label='One-sided 90% upper bound')]
    fig.legend(handles=handles,ncol=3,bbox_to_anchor=(.07,.748),loc='center left',fontsize=10.2)
    for j,size in enumerate(stages.values()):
        ax=axs[j];label(ax,size)
        ax.set(xlim=(0,.179),ylim=(-.55,2.61),yticks=[2,1,0],yticklabels=['H50','H100','H200'],xlabel='Held-out loss difference (nats/token)')
        ax.set_xticks(np.arange(0,.17,.02));ax.tick_params(axis='both',pad=7,labelsize=10)
        ax.grid(axis='x',color=light,lw=.7);ax.axvspan(0,.02,color='#E6F5F1')
        for x,col in [(.02,teal),(.04,orange)]:ax.axvline(x,color=col,ls='--',lw=1.3)
        for i,v in enumerate(a for a in t if a['scale']==size):
            y=2-i; avg=float(v['mean']);u=float(v['upper'])
            for n,sd in enumerate((202,303,404)):
                ax.scatter(float(v['seed_'+str(sd)]),y+.24-.075*n,s=34,color=soft,zorder=5,edgecolors='white',lw=.65)
            ax.plot([avg,u],[y-.135]*2,c=plum,lw=2)
            ax.scatter(avg,y-.135,c=blue,marker='D',s=52,zorder=4);ax.scatter(u,y-.135,c=plum,marker='|',s=140,lw=2.3,zorder=4)
            ax.text(u+.003,y-.135,f'{u:.3f}',va='center',color=plum,fontsize=9.8,weight='bold')
    finish(fig,'05-holdout','The upper bound must be at most +0.02 (green line) and every seed difference at most +0.04 (orange line). Three paired seeds per row.')
def late():
    t=table('E-observed-budgets')
    fig,axs=plt.subplots(1,2,figsize=(13,7.05));fig.subplots_adjust(left=.087,right=.957,top=.612,wspace=.235,bottom=.21)
    header(fig,'06    /    E     •     INTERIM 150M     •     SEED 101','The 75% masks miss the late quality target',
       'All four DiLoCo intervals reached Q4. The advantage at a small transfer budget reversed at larger budgets.')
    legend(fig,[(blue,'Full DiLoCo'),(teal,'75% coverage')],.08,.734)
    ax=axs[0];simple(ax);label(ax,'Late monitor losses by interval')
    ax.axhline(targets['E']['targets']['Q4'],color=plum,ls='--',lw=1.6)
    ax.text(10170,3.61249,'Q4',color=plum,va='center',weight='bold',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=1))
    for i in range(1,9):
        seq=curves[f'E-150M-{i:02d}'];col=blue if i<=4 else teal
        pts=seq[15:]
        ax.plot([p['step'] for p in pts],[p['loss'] for p in pts],c=col,lw=2.3 if i in (4,7) else 1.4,
               alpha=1 if i in (4,7) else .56,marker='o',ms=3.8 if i in (4,7) else 2.6)
    ax.set(xlim=(5800,10600),ylim=(3.535,3.78),xticks=[6000,7000,8000,9000,10000],xlabel='Local update',ylabel='Full-model loss (nats/token)')
    ax=axs[1];simple(ax);label(ax,'Best loss under each transfer limit')
    for c,col in [(1,blue),(.75,teal)]:
        groups=[[p for p in t if p['metric']=='training' and float(p['coverage'])==c and int(p['factor'])==factor] for factor in [8,16,24,48,72,96]]
        win=[min(rows,key=lambda r:float(r['loss'])) for rows in groups]
        v=[float(p['loss']) for p in win]
        ax.plot(range(6),v,'-o',color=col,lw=2.3,ms=7.5,mec='white')
        for i,p in enumerate(win):
            if p['at_cap']=='True':ax.scatter(i,v[i],s=46,marker='s',facecolor='white',edgecolor=col,zorder=3,lw=2)
    ax.set(xticks=range(6),xticklabels=[f"{float(v['budget'])/1e9:.1f}" for v in win],xlabel='Modeled training budget (GB)',ylim=(3.525,3.984))
    ax.set_ylabel('Full-model loss (nats/token)')
    finish(fig,'06-extension','Left shows updates 6,000–10,000. Right uses equally spaced budget categories. Open squares denote runs at their 10,000-update cap.')
if __name__=='__main__':
    for function in (masks,family,accounting,joint,holdout,late):function()

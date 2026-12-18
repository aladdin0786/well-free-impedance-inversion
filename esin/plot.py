"""Replot Figures 2–4 from their synthetic summaries and example curves."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import csv
from pathlib import Path
import numpy as np
data=Path(__file__).resolve().parent/'results'
dest=data.parent/'build'
dest.mkdir(exist_ok=True)
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#182b3b','axes.edgecolor':'#677687','legend.frameon':False,'legend.fontsize':8,'pdf.fonttype':42,'axes.axisbelow':True,'lines.linewidth':1.55,'lines.markersize':4.4})
blue,ochre,green,grey='#154d80','#bd5522','#008170','#616775'
def save(f,i):
    f.savefig(dest/f'Fig{i}.png',dpi=360,facecolor='white')
    f.savefig(dest/f'Fig{i}.pdf',dpi=600,facecolor='white')
    plt.close(f)
def axis(a):
    a.grid(axis='y',color='#d9dee5',lw=.55);a.tick_params(length=3)
def load(n):return list(csv.reader(open(data/(n+'.csv'))))[1:]
f,ax=plt.subplots(figsize=(6.45,2.9),layout='constrained')
x=np.array([0,30,45,60,75,90]);D=np.array([r[2:]for r in load('comparison')[2:]],float).T
ax.axvspan(45,90,color='#edf1f4')
for k,clr,mark,lab in [(0,ochre,'s--','Restricted'),(1,blue,'o-','Randomised'),(2,grey,'x:','Integration'),(3,green,'^-.','Wiener')]:
    ax.plot(x,D[k],mark,color=clr,label=lab)
ax.set(xlim=(-2,92),ylim=(-.15,1.05),xticks=x,xlabel='Imposed wavelet rotation (degrees)',ylabel='Mean trace correlation')
axis(ax);ax.legend(ncols=4,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0)
save(f,2)
f,axs=plt.subplots(2,1,figsize=(6.45,2.9),layout='constrained',sharex=True)
D=np.genfromtxt(data/'example.csv',delimiter=',',names=True);t=np.arange(1024)*.003
for ax,keys in zip(axs,[('truth','pred','wiener'),('full','pred')]):
    for k in keys:
        col,ls,lab={'full':(grey,'-','Full log impedance'),'truth':('#191919','-','Band-pass target'),'pred':(blue,'--','Joint network'),'wiener':(ochre,':','Wiener')}[k]
        ax.plot(t,D[k],ls,color=col,lw=1.05 if k!='truth' else 1.8,label=lab)
    ax.legend(ncols=3,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0);ax.set(xlim=(0,3.07),ylabel='Standard units');axis(ax)
axs[1].set_xlabel('Two-way time (s)');save(f,3)
f,ax=plt.subplots(figsize=(6.45,2.8),layout='constrained')
R=load('factorial')
for i in range(8):
    b,p,n,_,_,_,v,l,u=R[i];v,l,u=map(float,(v,l,u));clr=blue if v>0 else ochre
    ax.errorbar(v,7-i,xerr=[[v-l],[u-v]],color=clr,fmt='o',capsize=3,lw=1.5)
ax.axvline(0,c='#454e58',lw=1)
ax.set(yticks=np.arange(8),yticklabels=[f'{r[0]} samples, {r[1]}°, {r[2]}' for r in R[::-1]],xlabel='Mean correlation difference (joint network minus Wiener)',xlim=(-.205,.17),ylim=(-.6,7.6));axis(ax);save(f,4)

"""Make the article figures from outputs with the original directory available."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from audit import *
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#182b3b','axes.edgecolor':'#677687','legend.frameon':False,'legend.fontsize':8,'pdf.fonttype':42,'axes.axisbelow':True,'lines.linewidth':1.55,'lines.markersize':4.4})
blue,ochre,green,grey='#154d80','#bd5522','#008170','#616775'
def save(f,i):
    f.savefig(dest/f'Fig{i}.png',dpi=360,facecolor='white')
    f.savefig(dest/f'Fig{i}.pdf',dpi=600,facecolor='white')
    plt.close(f)
def axis(a):
    a.grid(axis='y',color='#d9dee5',lw=.55);a.tick_params(length=3)
def load(n):return list(csv.reader(open(dest/(n+'.csv'))))[1:]
if (dest/'spectrum.csv').exists():
    f,ax=plt.subplots(1,2,figsize=(6.45,2.18),layout='constrained')
    x,y=np.array(load('spectrum'),float).T
    ax[0].axvspan(*band,color='#deedea'); ax[0].plot(x,y,color=blue,lw=.95);ax[0].set(xlim=(0,40),ylim=(0,1.05),xlabel='Frequency (Hz)',ylabel='Relative amplitude')
    ax[1].plot(np.arange(-100,101)*3,wav,color=blue);ax[1].set(xlim=(-300,300),xlabel='Lag (ms)',ylabel='Normalised amplitude')
    for k,t in enumerate(ax):axis(t);t.text(.92,.86,'ab'[k],transform=t.transAxes,fontweight='bold')
    save(f,1)
f,ax=plt.subplots(figsize=(6.45,2.9),layout='constrained')
x=np.array([0,30,45,60,75,90]);D=np.array([r[2:]for r in load('comparison')[2:]],float).T
ax.axvspan(45,90,color='#edf1f4')
for k,clr,mark,lab in [(0,ochre,'s--','Restricted'),(1,blue,'o-','Randomised'),(2,grey,'x:','Integration'),(3,green,'^-.','Wiener')]:
    ax.plot(x,D[k],mark,color=clr,label=lab)
ax.set(xlim=(-2,92),ylim=(-.15,1.05),xticks=x,xlabel='Imposed wavelet rotation (degrees)',ylabel='Mean trace correlation')
axis(ax);ax.legend(ncols=4,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0)
save(f,2)
f,axs=plt.subplots(2,1,figsize=(6.45,2.9),layout='constrained',sharex=True)
D=np.load(dest/'example.npz');t=np.arange(1024)*.003
for ax,keys in zip(axs,[('truth','pred','wiener'),('full','pred')]):
    for k in keys:
        col,ls,lab={'full':(grey,'-','Full log impedance'),'truth':('#191919','-','Band-pass target'),'pred':(blue,'--','Joint network'),'wiener':(ochre,':','Wiener')}[k]
        ax.plot(t,std(D[k])[0],ls,color=col,lw=1.05 if k!='truth' else 1.8,label=lab)
    ax.legend(ncols=3,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0);ax.set(xlim=(0,3.07),ylabel='Standard units');axis(ax)
axs[1].set_xlabel('Two-way time (s)');save(f,3)
f,ax=plt.subplots(figsize=(6.45,2.8),layout='constrained')
R=load('factorial')
for i in range(8):
    b,p,n,_,_,_,v,l,u=R[i];v,l,u=map(float,(v,l,u));clr=blue if v>0 else ochre
    ax.errorbar(v,7-i,xerr=[[v-l],[u-v]],color=clr,fmt='o',capsize=3,lw=1.5)
ax.axvline(0,c='#454e58',lw=1)
ax.set(yticks=np.arange(8),yticklabels=[f'{r[0]} samples, {r[1]}°, {r[2]}' for r in R[::-1]],xlabel='Mean correlation difference (joint network minus Wiener)',xlim=(-.205,.17),ylim=(-.6,7.6));axis(ax);save(f,4)
if (root/'my_data_1.sgy').exists():
    x=read(1);q=np.load(out/'my_data_1_inverted_impedance.npy').T.astype(float)
    f,axs=plt.subplots(1,3,figsize=(6.45,3.05),sharey=True,layout='constrained')
    for ax,z,lab in zip(axs,[x,q,bp(q)],['a   Seismic input','b   Network output','c   Filtered output']):
        z=z-z.mean(1,keepdims=True);limit=np.percentile(abs(z),98)
        im=ax.imshow((z/limit).T,extent=[.5,496.5,13.1805,-.0015],aspect='auto',interpolation='antialiased',cmap='RdBu_r',vmin=-1,vmax=1)
        ax.set_xlabel('Trace');ax.set_xticks([1,150,300,450]);ax.text(.0,1.045,lab,transform=ax.transAxes,fontsize=8.4)
    axs[0].set_ylabel('Two-way time (s)');f.colorbar(im,ax=axs,shrink=.72,ticks=[-1,0,1],pad=.01);save(f,5)

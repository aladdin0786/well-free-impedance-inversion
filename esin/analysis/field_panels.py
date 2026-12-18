"""Same-window field comparison for the manuscript. Private author figures."""
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from audit import *
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
x=read(1).astype(float)
z=np.load(out/'my_data_1_inverted_impedance.npy').T.astype(float)
q=bp(z)
r,w=classical(std(x))
fig,axs=plt.subplots(2,2,figsize=(6.40,4.35),sharex=True,sharey=True,layout='constrained')
for ax,v,label in zip(axs.flat,[x,q,r,w],['a   Seismic input','b   Filtered joint network','c   Direct integration','d   Wiener deconvolution']):
    arr=std(v)[:,1000:2000]
    im=ax.imshow(arr.T,aspect='auto',extent=[.5,496.5,5.9985,2.9985],cmap='RdBu_r',vmin=-2.5,vmax=2.5,interpolation='antialiased')
    ax.set_yticks([3,4,5,6]);ax.set_xticks([1,100,200,300,400,496])
    ax.set_title(label,loc='left',fontsize=9)
for ax in axs[:,0]:ax.set_ylabel('Two-way time (s)')
for ax in axs[1,:]:ax.set_xlabel('Trace')
fig.colorbar(im,ax=axs,shrink=.77,ticks=[-2,0,2],pad=.025,label='Trace standard deviations')
for ext in ['pdf','png']:fig.savefig(dest/('Fig6.'+ext),dpi=450)

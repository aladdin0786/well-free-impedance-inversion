"""Check whether the one-sample interface convention changes the conclusions."""
from audit import *
X,z=fresh(81261,300);x=std(X.astype(float));truth=bp(z)
def align(q):
    return np.pad(q.cumsum(1)[:,:-1],((0,0),(1,0)))
def corrected(x):
    h=np.fft.rfft(np.roll(np.pad(wav.astype(float),(0,x.shape[1]-len(wav))),-100))
    p=abs(h)**2;r=np.fft.irfft(np.fft.rfft(x)*h.conj()/(p+.01*p.max()))
    return bp(align(x)),bp(align(r))
rows=[['thickness','phase_deg','noise','integration','Wiener']]
rows.append(['mixed','mixed','white',*[corr(v,truth).mean()for v in corrected(x)]])
for layer in [(8,110),(5,30)]:
    rng=np.random.default_rng(81264);z=np.array([block(rng,layer) for _ in range(200)])
    truth=bp(z);white=np.random.default_rng(81265).normal(size=z.shape)
    pink=np.fft.irfft(np.fft.rfft(white)/np.sqrt(np.maximum(np.arange(513),1)))
    for phase in (0,40):
        w=rotate(wav,np.deg2rad(phase));s=np.array([signal(v,w) for v in z])
        for label,noise in [('white',white),('pink',pink)]:
            X=s+std(noise)*np.sqrt(np.mean(s*s,axis=1,keepdims=True)/10**.3)
            rows.append([f'{layer[0]}-{layer[1]-1}',phase,label,*[corr(v,truth).mean()for v in corrected(X)]])
write('alignment',rows)

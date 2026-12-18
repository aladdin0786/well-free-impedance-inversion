"""Independent evaluation of the supplied joint TCN. No pickle loading or training."""
from pathlib import Path
import zipfile, csv, hashlib, sys
import numpy as np
from scipy.special import ndtr
from scipy.signal import hilbert, butter, sosfiltfilt, fftconvolve
from scipy.ndimage import uniform_filter1d
root=Path(sys.argv[1] if len(sys.argv)>1 else 'researchpaper')
dest=Path(sys.argv[2] if len(sys.argv)>2 else 'results')
dest.mkdir(exist_ok=True,parents=True)
out=root/'outputs_inv'
a=np.load(out/'synthetic_train.npz',allow_pickle=False)
dt=float(a['dt']); band=a['band'].astype(float); wav=a['wavelet']
sos=butter(3,band*(2*dt),btype='bandpass',output='sos')
def bp(x):return sosfiltfilt(sos,x,axis=-1)
def std(x):return (x-x.mean(-1,keepdims=True))/(x.std(-1,keepdims=True)+1e-12)
def corr(x,y):return (std(x)*std(y)).mean(-1)
def write(n,rows):
    with open(dest/(n+'.csv'),'w',newline='') as f:csv.writer(f).writerows(rows)
with zipfile.ZipFile(out/'inversion_model.pt') as z:
    # This exact archive stores contiguous Float32 tensors in network order.
    W=[np.frombuffer(z.read('inversion_model/data/'+str(i)),'<f4') for i in range(65)]
assert len(W[58])==48 and np.allclose(W[61],wav)
phi=W[60].item(); fw=wav*np.cos(phi)+W[62]*np.sin(phi)
def cnn(x):
    x=x.astype('f'); x=(x-x.mean(1,keepdims=True))/(x.std(1,ddof=1,keepdims=True)+1e-6)
    b,l=x.shape
    h=x[:,None,:]*W[0][None,:,None]+W[1][None,:,None]
    for i in range(7):
        y=h; d=2**i
        for j in range(2):
            k=2+i*8+j*2; w=W[k].reshape(48,48,3).transpose(2,0,1).copy()
            q=w[1]@y+W[k+1][:,None]
            q[:,:,d:]+=w[0]@y[:,:,:-d]; q[:,:,:-d]+=w[2]@y[:,:,d:]
            g=q.reshape(b,8,-1); g=(g-g.mean(-1,keepdims=True))/np.sqrt(g.var(-1,keepdims=True)+1e-5)
            g=g.reshape(b,48,l)*W[k+4][:,None]+W[k+5][:,None];y=g*ndtr(g)
        h=h+y
    return W[58]@h+W[59]
def predict(x):return np.concatenate([cnn(x[i:i+16]) for i in range(0,len(x),16)])
def classical(x,w=wav,nsr=.01):
    n=x.shape[1]; H=np.fft.rfft(np.roll(np.pad(w,(0,n-len(w))),-(len(w)//2)))
    P=abs(H)**2; S=np.fft.rfft(x)
    r=np.fft.irfft(S*H.conj()/(P+nsr*P.max()),n)
    return bp(x.cumsum(1)),bp(r.cumsum(1))
def perm(seed):return np.random.default_rng(seed).permutation(2000)
va=perm(7)[:300];train=perm(7)[300:]
def check():
    X=a['X'][va];Z=a['Z_bandlimited'][va];pred=predict(X)
    print('checkpoint phase',phi,'validation pooled',np.corrcoef(pred.ravel(),Z.ravel())[0,1])
    print('standardized validation', [corr(y,Z).mean() for y in (pred,*classical(std(X),nsr=.02))])
    print('train overlaps',[(s,*[len(set(perm(s)[:300])&set(perm(7)[n:])) for n in [200,300]])for s in [7,31,101]])
def block(rng,layer=(8,110),rc=(.03,.12),n=1024):
    base=2500*(1+rng.uniform(.4,1.8)*np.linspace(0,1,n))*rng.uniform(.9,1.4)
    z=np.empty(n);i=0
    while i<n:
        j=min(n,i+rng.integers(*layer));z[i:j]=base[i:j]+rng.normal(0,rng.uniform(*rc))*base[i];i=j
    for _ in range(rng.integers(0,4)):
        k=rng.integers(n//10,n-1);z[k:]+=rng.normal(0,.08)*base[k]
    return np.log(np.clip(z,1500,15600))
def rotate(w,p):return (w*np.cos(p)+hilbert(w).imag*np.sin(p)).astype('f')
def signal(z,w):return np.convolve((.5*np.diff(z,append=z[-1])).astype('f'),w,'same').astype('f')
def oldcheck():
    rng=np.random.default_rng(23);X=[];Z=[]
    for _ in range(200):
        z=block(rng);sn=rng.uniform(6,30);y=signal(z,wav);noise=rng.normal(size=len(y))
        X.append(y+(noise/noise.std()*np.sqrt((np.mean(y*y)+1e-12)/10**(sn/10))).astype('f'));Z.append(bp(z))
    X=np.array(X);print('script 11 nominal joint', [corr(y,np.array(Z)).mean() for y in (predict(X),*classical(X))])
if __name__=='__main__':check();oldcheck()
def fresh(seed,n):
    rng=np.random.default_rng(seed); X=[];Z=[]
    for _ in range(n):
        z=block(rng)
        if rng.random()<.5:w=rotate(wav,rng.uniform(-np.pi/4,np.pi/4))
        else:
            fc=band.mean()*rng.uniform(.7,1.3)
            v=(np.pi*fc*np.arange(-.3,.3,.003))**2
            w=rotate((1-2*v)*np.exp(-v),rng.uniform(-np.pi/6,np.pi/6))
        y=signal(z,w);sn=rng.uniform(6,30)
        X.append(y+rng.normal(0,np.sqrt((np.mean(y*y)+1e-12)/10**(sn/10)),size=y.shape).astype('f'))
        Z.append(z)
    return np.array(X),np.array(Z)
def sparse(x,lam):
    n=x.shape[1];H=np.fft.rfft(np.roll(np.pad(wav.astype(float),(0,n-len(wav))),-100))
    L=max(abs(H)**2)+1e-9;S=np.fft.rfft(x);u=v=np.zeros_like(x);t=1
    for _ in range(150):
        g=v-np.fft.irfft((np.fft.rfft(v)*H-S)*H.conj())/L
        b=np.sign(g)*np.maximum(abs(g)-lam*abs(x).std()/L,0)
        tn=(1+np.sqrt(1+4*t*t))/2;v=b+(t-1)/tn*(b-u);u=b;t=tn
    return bp(u.cumsum(1))
def ci(v):
    pick=np.random.default_rng(81263).integers(len(v),size=(2000,len(v)))
    return [v.mean(),*np.quantile(v[pick].mean(1),[.025,.975])]
def bench():
    X,z=fresh(81262,100);X=std(X.astype(float))
    losses=[(corr(sparse(X,v),bp(z)).mean(),v)for v in (.003,.01,.03,.1)]
    print('tune',losses);write('tune',[['r','lambda']]+losses)
    X,z=fresh(81261,300); truth=bp(z)
    hashes=lambda x:{hashlib.sha256(row.tobytes()).hexdigest() for row in np.round(std(x.astype(float)),3)}
    assert not hashes(X)&hashes(a['X'])
    x=std(X.astype(float));pred=predict(x);rec,wie=classical(x)
    ref=a['Z_full'][train[:600]].astype(float)
    def spec(v):return abs(np.fft.rfft(v-v.mean(1,keepdims=True))).mean(0)
    A=spec(x);co=bp(np.fft.irfft(-1j*np.fft.rfft(x)*spec(ref)/(A+1e-9*A.max())))
    sp=sparse(x,max(losses)[1])
    scores={k:corr(y,truth) for k,y in zip(['Joint TCN','Integration','Wiener','Coloured','Sparse spike'],[pred,rec,wie,co,sp])}
    rows=[['method','r','lo','hi','gap','gap_lo','gap_hi']]
    for k,v in scores.items():rows.append([k,*ci(v),*ci(scores['Joint TCN']-v)])
    print('fresh',rows);write('benchmark',rows)
    write('profiles',[list(scores)]+list(zip(*scores.values())))
    print('full log',ci(corr(pred,z)));write('full_log',[['r','lo','hi'],ci(corr(pred,z))])
    np.savez(dest/'example.npz',x=x[:4],truth=truth[:4],pred=pred[:4],wiener=wie[:4],full=z[:4])
def read(i):
    raw=(root/f'my_data_{i}.sgy').read_bytes()
    assert len(raw)==8840337 and raw[3216:3218]==(3000).to_bytes(2,'big') and raw[3224:3226]==b'\x00\x01'
    w=np.frombuffer(raw,offset=3600,count=496*4454,dtype='>u4').reshape(496,-1)[:,60:].astype('uint32')
    return (((w&0xffffff)/2**24)*16.**(((w>>24)&127).astype(float)-64)*np.where(w>>31,-1,1)).astype('f')
def field():
    rows=[['line','method','reconstruction','adjacent','zero_phase_reconstruction']];hist=[];spec=[];sub=[]
    for i in range(1,5):
        x=read(i);sub.extend([v for v in x[np.linspace(0,495,151).astype(int)] if np.abs(v).sum()>0])
        y=predict(x);stored=np.load(out/f'my_data_{i}_inverted_impedance.npy').T
        print('line',i,'archived vs recomputed',corr(y,stored).mean(), 'max normalized error',abs(y-(stored-W[63])/W[64]).max())
        def rec(z,w):return fftconvolve(.5*np.diff(z,axis=1,append=z[:,-1:]),w[None,:],axes=1,mode='same')
        for name,q in zip(['Joint TCN','Integration','Wiener'],[y,*classical(std(x.astype(float)))]):
            rows.append([i,name,corr(rec(q,fw),x).mean(),corr(q[:-1],q[1:]).mean(),corr(rec(q,wav),x).mean()])
        hist.append(np.histogram((y-y.mean())/y.std(),128,(-4,4),density=True)[0])
        spec.append(abs(np.fft.rfft((y-y.mean(1,keepdims=True))*np.hanning(4394))).mean(0))
    print('field',rows);write('field',rows)
    pairs=[[i+1,j+1,corr(hist[i],hist[j]),corr(spec[i],spec[j])] for i in range(4)for j in range(i+1,4)]
    write('pairs',[['i','j','histogram','spectrum']]+pairs);print('pairs',np.mean(pairs,axis=0))
    v=np.array(sub,float);amp=abs(np.fft.rfft((v-v.mean(1,keepdims=True))*np.hanning(4394))).mean(0)
    f=np.fft.rfftfreq(4394,.003);A=uniform_filter1d(amp,21);w=np.fft.fftshift(np.fft.irfft(A))[2097:2298]*np.hanning(201);w/=abs(w).max()
    print('sampled',len(v),'wavelet error',abs(w-wav).max())
    write('spectrum',[['freq','amplitude']]+list(zip(f,amp/amp.max())))
def stress():
    rows=[['thickness','phase_deg','noise','TCN','integration','Wiener','TCN_minus_Wiener','lo','hi']]
    for layer in [(8,110),(5,30)]:
        rng=np.random.default_rng(81264);z=np.array([block(rng,layer) for _ in range(200)])
        truth=bp(z);white=np.random.default_rng(81265).normal(size=z.shape)
        pink=np.fft.irfft(np.fft.rfft(white)/np.sqrt(np.maximum(np.arange(513),1)))
        for phase in (0,40):
            w=rotate(wav,np.deg2rad(phase)); s=np.array([signal(v,w) for v in z])
            for label,noise in [('white',white),('pink',pink)]:
                X=s+std(noise)*np.sqrt(np.mean(s*s,axis=1,keepdims=True)/10**.3)
                p,r,m=[corr(v,truth)for v in (predict(X),*classical(X))]
                rows.append([f'{layer[0]}-{layer[1]-1}',phase,label,p.mean(),r.mean(),m.mean(),*ci(p-m)])
    print('stress',rows);write('factorial',rows)
if __name__=='__main__':
    bench();stress()
    if (root/'my_data_1.sgy').exists():field()

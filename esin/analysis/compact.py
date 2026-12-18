"""Independent three-layer convolutional control. Run from the same folder as audit.py.
 
The first convolution is evaluated as a matrix product over centred local windows.
"""
from audit import *
TRAIN_LAYER = (8, 110)
TRAIN_RC    = (0.03, 0.12)
TRAIN_SNR   = (6.0, 30.0)
TRAIN_TREND = (0.4, 1.8)
TRAIN_FREQ  = (0.7, 1.3)
TRAIN_PHASE = 45.0
IMP_RANGE   = (2500.0, 13000.0)
CONV_LAYER  = (25, 45)       # one narrow thickness band
CONV_RC     = 0.07           # one contrast
CONV_SNR    = 20.0           # one noise level
CONV_TREND  = 1.0            # one compaction gradient
from numpy.lib.stride_tricks import sliding_window_view
def bandpass(x, dt, flo, fhi, axis=-1):
    nyq = 0.5 / dt
    sos = butter(3, [max(flo / nyq, 1e-3), min(fhi / nyq, 0.99)], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=axis).astype(np.float32)


def phase_rotate(w, phi):
    return (w * np.cos(phi) + np.imag(hilbert(w)) * np.sin(phi)).astype(np.float32)


def freq_scale(w, s):
    n = len(w); x = np.arange(n) - n // 2
    return np.interp(x, x * s, w, left=0.0, right=0.0).astype(np.float32)


def ricker(fc, dt, length_s=0.6):
    n = int(length_s / dt) | 1
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * fc * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def blocky(n, rng, layer, rc, trend):
    zlo, zhi = IMP_RANGE
    t = np.linspace(0, 1, n)
    g = rng.uniform(*TRAIN_TREND) if trend is None else trend
    base = zlo * (1.0 + g * t) * rng.uniform(0.9, 1.4)
    z = np.empty(n, float); i = 0
    while i < n:
        th = int(rng.integers(layer[0], layer[1])); j = min(i + th, n)
        c = rng.uniform(*rc) if isinstance(rc, tuple) else rc
        z[i:j] = base[i:j] + rng.normal(0.0, c) * base[i]
        i = j
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(n // 10, n - 1)); z[k:] += rng.normal(0, 0.08) * base[k]
    return np.log(np.clip(z, zlo * 0.6, zhi * 1.2))


def band_limit(li, dt, band):
    return bandpass(li[None, :], dt, band[0], band[1], axis=1)[0]


def fwd_np(li, wav, snr, rng):
    r = 0.5 * np.diff(li); r = np.concatenate([r, [0.0]]).astype(np.float32)
    s = np.convolve(r, wav, mode="same").astype(np.float32)
    p = np.mean(s ** 2) + 1e-12
    return (s + rng.normal(0, np.sqrt(p / 10 ** (snr / 10.0)), s.shape)).astype(np.float32)


def make_population(n, L, wav_stat, dt, band, rng, randomized=True, fc_center=None):
    """randomized=True -> the paper's generator. False -> conventional fixed setup.

    IMPORTANT: labels are returned normalized to zero mean / unit standard deviation
    over the population, exactly as 01_make_synthetic_training_data.py stored them
    (zb_std ~ 0.0276 in the released synthetic_train.npz). Training on the raw
    band-limited log-impedance instead makes the MSE target ~36x too small, the
    gradients vanish, and the network never learns. Each population is normalized
    by its OWN statistics so that the conventional and randomized arms of E1 see an
    identical effective gradient scale and differ only in their structure."""
    X, Z = [], []
    for _ in range(n):
        if randomized:
            li = blocky(L, rng, TRAIN_LAYER, TRAIN_RC, None)
            if rng.random() < 0.5:
                w = ricker(fc_center * rng.uniform(*TRAIN_FREQ), dt)
            else:
                w = wav_stat
            w = phase_rotate(w, np.deg2rad(rng.uniform(-TRAIN_PHASE, TRAIN_PHASE)))
            snr = rng.uniform(*TRAIN_SNR)
        else:
            li = blocky(L, rng, CONV_LAYER, CONV_RC, CONV_TREND)
            w = wav_stat                      # one fixed zero-phase wavelet
            snr = CONV_SNR                    # one fixed noise level
        X.append(fwd_np(li, w, snr, rng))
        Z.append(band_limit(li, dt, band))
    X = np.array(X, np.float32); Z = np.array(Z, np.float32)
    Z = ((Z - Z.mean()) / (Z.std() + 1e-12)).astype(np.float32)   # unit-variance labels
    return X, Z
from comparators import evaluation
def phase_arm():
    rng=np.random.default_rng(11); phase=np.random.default_rng(14)
    X=[];Z=[]
    for i in range(800):
        z=blocky(1024,rng,CONV_LAYER,CONV_RC,CONV_TREND)
        w=phase_rotate(wav,np.deg2rad(phase.uniform(-45,45)))
        X.append(fwd_np(z,w,20,rng))
        Z.append(band_limit(z,dt,band))
    Y=np.array(Z,'f')
    return np.array(X,'f'),(Y-Y.mean())/Y.std()
def init(seed):
    rng=np.random.default_rng(seed)
    p=[]
    for n,m in [(129,24),(24,12),(12,1)]:
        p.extend([rng.normal(size=(n,m)).astype('f')*np.float32(np.sqrt((2 if m>1 else 1)/n)),np.zeros(m,'f')])
    return p
def forward(x,p):
    u,v,w,b,q,c=p
    h=np.ascontiguousarray(sliding_window_view(np.pad(x,((0,0),(64,64))),129,axis=1).reshape(-1,129))
    a=np.maximum(h@u+v,0); g=np.maximum(a@w+b,0)
    return (g@q+c).reshape(x.shape),(h,a,g)
def back(d,p,z):
    h,a,g=z
    t=d.reshape(-1,1)
    r=(t@p[4].T)*(g>0)
    s=(r@p[2].T)*(a>0)
    return [h.T@s,s.sum(0),a.T@r,r.sum(0),g.T@t,t.sum(0)]
def rec(y,x,tv):
    def filt(u):return fftconvolve(u,wav[None,:].astype(u.dtype),axes=1,mode='same')
    tr=filt(.5*np.diff(y,axis=1,append=y[:,-1:]))
    z=tr-tr.mean(1,keepdims=True);den=np.sqrt((z*z).mean(1,keepdims=True)+1e-10);z=z/den
    residual=z-x
    loss=(residual**2).mean()
    dr=2*(residual-residual.mean(1,keepdims=True)-z*(residual*z).mean(1,keepdims=True))/(den*y.size)
    # Adjoint of the same-length convolution and forward difference.
    h=fftconvolve(dr,wav[None,::-1].astype(dr.dtype),axes=1,mode='same')[:,:-1]*.5
    if tv:
        dif=np.diff(y,axis=1)
        loss+=tv*np.abs(dif).mean()
        h+=tv*np.sign(dif)/dif.size
    grad=np.zeros_like(y);grad[:,:-1]-=h;grad[:,1:]+=h
    return loss,grad
def verify():
    rng=np.random.default_rng(38);x=std(rng.normal(size=(2,1024)));p=[k.astype(float) for k in init(90)]
    y,z=forward(x,p)
    report=[]
    for tv in [0,.05]:
        l,d=rec(y,x,tv);g=back(d,p,z)
        for k in range(3):
            delta=[rng.normal(size=a.shape) for a in p]
            def val(t):return rec(forward(x,[a+t*b for a,b in zip(p,delta)])[0],x,tv)[0]
            eps=1e-7
            num=(val(eps)-val(-eps))/(2*eps)
            exact=sum((a*b).sum() for a,b in zip(g,delta))
            report.append([tv,k,num,exact,abs(num-exact)])
            assert np.isclose(num,exact,rtol=1e-4,atol=1e-6),(num,exact)
    write('gradcheck',[['tv','direction','finite_difference','analytic','abs_error']]+report)
def train(p,X,Y,seed,steps=250,lr=.001,tv=0):
    p=[x.copy() for x in p]
    m=[np.zeros_like(k) for k in p];v=[np.zeros_like(k) for k in p]
    rng=np.random.default_rng(seed)
    for step in range(1,steps+1):
        if Y is None:idx=rng.integers(len(X),size=32)
        else:
            j=(step-1)%25
            if not j: order=rng.permutation(len(X)).reshape(25,32)
            idx=order[j]
        x=X[idx]
        y,z=forward(x,p)
        if Y is None:loss,d=rec(y,x,tv)
        else:
            diff=y-Y[idx];loss=(diff**2).mean();d=diff*(2/y.size)
        gs=back(d,p,z)
        for a,g,mu,vv in zip(p,gs,m,v):
            mu*=.9;mu+=.1*g;vv*=.999;vv+=.001*g*g
            a-=lr*(mu/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1e-8)
        if step%50==0:print(step,round(float(loss),6),flush=True)
    return p
def main():
    verify()
    assert len(wav)==201
    trainsets={}
    for k,random in [('restricted',False),('broad',True)]:
        trainsets[k]=make_population(800,1024,wav,dt,band,np.random.default_rng(11),random,float(a['peak_centroid'][1]))
    trainsets['phase']=phase_arm()
    assert np.allclose(trainsets['restricted'][1],trainsets['phase'][1],atol=2e-6)
    rng=np.random.default_rng(7);F=[];cropidx=[]
    for j in range(1,5):
        section=read(j)
        for i in rng.integers(496,size=100):
            first=rng.integers(0,4394-1024)
            F.append(section[i,first:first+1024]);cropidx.append([j,i,first])
    F=std(np.array(F,'f'))
    assert F.shape==(400,1024) and np.isfinite(F).all()
    write('crop_index',[['line','trace_zero_based','sample_zero_based']]+cropidx)
    print('400 field crops',hashlib.sha256(F.tobytes()).hexdigest(),flush=True)
    tests=[evaluation('broad',1001,250),evaluation('shift',1002,250)]+[evaluation('phase',2002,120,ang) for ang in [0,60,90]]
    results=[['seed','arm','broad','shifted','phase0','phase60','phase90','field_fit']]
    for seed in (7,17,27):
        def score(name,p):
            def pred(x):return np.concatenate([forward(x[i:i+32],p)[0] for i in range(0,len(x),32)])
            vals=[corr(pred(std(X).astype('f')),Z).mean() for X,Z in tests]
            y=pred(F)
            s=fftconvolve(.5*np.diff(y,axis=1,append=y[:,-1:]),wav[None,:],mode='same',axes=1)
            vals.append(corr(s,F).mean())
            assert np.all(np.isfinite(vals))
            results.append([seed,name,*vals])
            print(seed,name,*[round(float(t),5)for t in vals],flush=True)
            write('compact',results)
            np.savez(dest/f'compact_{seed}_{name}.npz',*p)
        for key,(x,y) in trainsets.items():
            trained=train(init(seed),std(x),y,seed)
            score(key,trained)
            if key=='broad':base=trained
        for tv in (0,.05):score('rec_tv' if tv else 'rec',train(init(seed),F,None,seed,tv=tv))
        for lr,name in [(.0001,'adapt4'),(.00001,'adapt5')]:score(name,train(base,F,None,seed,steps=60,lr=lr))
if __name__=='__main__':main()

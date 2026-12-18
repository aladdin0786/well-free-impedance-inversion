"""Reconstruct script 12 evaluation inputs, add paired classical references."""
from audit import *
def evaluation(mode,seed,n,phase=0):
    rng=np.random.default_rng(seed); X=[];Z=[]
    for _ in range(n):
        if mode=='shift':
            z=block(rng,(5,45),(.06,.18));w=rotate(wav,np.deg2rad(30.));sn=rng.uniform(4,16)
        else:
            z=block(rng);w=wav
            if mode=='broad':
                if rng.random()<.5:
                    fc=float(a['peak_centroid'][1])*rng.uniform(.7,1.3)
                    t=(np.arange(201)-100)*dt
                    v=(np.pi*fc*t)**2;w=((1-2*v)*np.exp(-v)).astype('f')
                w=rotate(w,np.deg2rad(rng.uniform(-45,45)))
            else:w=rotate(w,np.deg2rad(float(phase)))
            sn=rng.uniform(6,30)
        y=signal(z,w);X.append((y+rng.normal(0,np.sqrt((np.mean(y*y)+1e-12)/10**(sn/10)),y.shape)).astype('f'));Z.append(bp(z))
    return np.array(X),np.array(Z)
rows=[['condition','n','restricted','randomized','integration','wiener']]
with open(out/'revision_E1_generator.csv') as f:
    L=list(csv.reader(f));assert len(L)==3
for j,(m,seed,n,p) in enumerate([('broad',1001,250,0),('shift',1002,250,30)]+[('phase',2002,120,v) for v in (0,30,45,60,75,90)]):
    X,Z=evaluation(m,seed,n,p);rows.append([L[0][j+1],n,L[1][j+1],L[2][j+1],*[corr(x,Z).mean() for x in classical(X.astype(float))]])
write('comparison',rows)

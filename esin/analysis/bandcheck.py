from audit import *
rows=[['line','below','above','filtered_recon_learned','filtered_recon_zero','filtered_coherence','raw_seismic_coherence']]
for i in range(1,5):
    z=np.load(out/f'my_data_{i}_inverted_impedance.npy').T.astype(float);x=read(i).astype(float)
    f=np.fft.rfftfreq(z.shape[1],.003);p=(abs(np.fft.rfft((z-z.mean(1,keepdims=True))*np.hanning(z.shape[1])))**2).sum(0)
    b=bp(z);R=.5*np.diff(b,axis=1,append=b[:,-1:])
    rows.append([i,p[:45].sum()/p.sum(),p[216:].sum()/p.sum(),*[corr(fftconvolve(R,w[None,:],axes=1,mode='same'),x).mean()for w in (fw,wav)],corr(b[:-1],b[1:]).mean(),corr(x[:-1],x[1:]).mean()])
write('bandcheck',rows)

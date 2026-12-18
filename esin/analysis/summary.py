from audit import *
with open(dest/'compact.csv') as f:
    rows=list(csv.reader(f))
h=rows.pop(0)
outrows=[['arm']+ [l+s for l in h[2:] for s in ['_avg','_sd']]]
for arm in ('restricted','phase','broad','rec','rec_tv','adapt4','adapt5'):
    r=np.array([row[2:] for row in rows if row[1]==arm],float)
    assert r.shape==(3,6)
    outrows.append([arm,*np.stack([r.mean(0),r.std(0,ddof=1)],axis=-1).ravel()])
    print(arm,' '.join(f'{m:.4f} ± {s:.4f}' for m,s in zip(r.mean(0),r.std(0,ddof=1))))
write('compact_summary',outrows)

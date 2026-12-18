"""Public numerical checks. No model weights, field data or network access needed."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"

def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.reader(stream))

def check(actual, expected, tol=1e-10):
    np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float),
                               atol=tol, rtol=0, equal_nan=False)

def main():
    # A: compare the transposed original summaries with the plot data.
    a = read("revision_E1_generator")
    comp = read("comparison")
    assert a[0][1:] == [row[0] for row in comp[1:]]
    check([r[1:] for r in a[1:]], np.asarray([r[2:4] for r in comp[1:]],float).T)
    check((np.array([r[0] for r in read("revision_E4_trainsize")[1:]],int)//32)*10,
          [60,150,310,620])
    print("A  Tables 2 and 3: archived network scores and update counts agree.")
    # B: regenerate the paired percentile bootstrap from synthetic profile scores.
    profiles = read("profiles")
    scores = np.array(profiles[1:],float)
    assert scores.shape == (300,5) and np.all(np.abs(scores)<=1)
    idx = np.random.default_rng(81263).integers(300,size=(2000,300))
    def summary(values):
        return [values.mean(), *np.quantile(values[idx].mean(axis=1), [.025,.975])]
    rows = read("benchmark")[1:]
    assert profiles[0] == [r[0] for r in rows]
    for j,r in enumerate(rows):
        check(summary(scores[:,j])+summary(scores[:,0]-scores[:,j]),r[1:])
        print(f"   {r[0]:15} r = {scores[:,j].mean():.4f}")
    for name,start in [("factorial",3),("controls",2)]:
        for row in read(name)[1:]:
            v=np.array(row[start:], float)
            check(v[0]-v[2],v[3])
            assert v[4] <= v[3] <= v[5]
    print("B  Table 4: all means, paired differences and bootstrap limits agree.")
    print("   Tables 5 and 6: differences and interval ordering checked only.")
    # C: no field-fit measurements are included.
    data=read("compact")[1:]
    expected=read("compact_summary")[1:]
    assert len(data)==21 and len(expected)==7
    for row in expected:
        items=[r for r in data if r[1]==row[0]]
        assert sorted(int(r[0]) for r in items)==[7,17,27]
        x=np.array([r[2:] for r in items],float)
        check(np.stack([x.mean(0),x.std(0,ddof=1)],axis=1).ravel(),row[1:])
    print("C  Table 8: all synthetic means and sample SDs agree across three seeds.")
    assert max(float(row[-1]) for row in read("gradcheck")[1:]) < 2e-9
    print("Completed. Field analysis and model fitting are outside this check.")

if __name__=="__main__":
    main()

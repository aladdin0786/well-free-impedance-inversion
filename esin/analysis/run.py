"""Run the paper audit in a fresh output folder, without training."""
import argparse, os, sys, subprocess, hashlib
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("archive",type=Path,help="Extracted directory containing outputs_inv")
p.add_argument("destination",type=Path,help="New output directory")
a=p.parse_args()
source=a.archive.resolve()
dest=a.destination.resolve()
kit=Path(__file__).resolve().parent
for line in (kit/'inputs.sha256').read_text().splitlines():
    digest,path=line.split('  ',1)
    f=source/path
    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        sys.exit(f"Expected the original version of {path} for this checkpoint-specific audit.")
dest.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
with (dest/'audit.log').open('w') as log:
    for s in ('audit','comparators','alignment','bandcheck','figures','controls','compact','summary','field_panels'):
        print('Running',s,flush=True)
        subprocess.run([sys.executable,str(kit/(s+'.py')),str(source),str(dest)],env=env,stdout=log,check=True)
print('Finished',dest)

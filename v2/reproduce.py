"""Run a fresh nested search in a new directory, or test one two-trial job."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
import pandas as pd
from features import HOME, matrix
from frozen_partitions import load_frozen


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, choices=range(1,9), default=1)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    for pattern in ('*.py','*.csv','*.json','*.txt'):
        for path in HOME.glob(pattern):
            shutil.copyfile(path,work/path.name)
    cfg = json.loads((work/'config.json').read_text())
    frame = pd.read_csv(work/'split.csv')
    raw = pd.read_csv(work/'nir2_emission_dataset.csv')
    for a,b in [('canonical_smiles','SMILES'),('Solvent','Solvent'),('λem (nm)','y_nm')]:
        np.testing.assert_array_equal(raw[a],frame[b])
    x, sm = matrix(frame)
    np.testing.assert_array_equal(sm,frame.SMILES)
    load_frozen(work/'Frozen_Partitions.json',work/'nir2_emission_dataset.csv',sm.tolist(),cfg)
    np.savez_compressed(work/'data.npz', X=x[:,:2540], cf=x[:,2540:])

    def call(*argv):
        subprocess.run([sys.executable,'-B',*argv],cwd=work,check=True)
    if args.smoke:
        call('run_one.py','fold01','GBR','--probe')
        return
    tasks = [(c,a) for c in [f'fold{i:02d}' for i in range(1,11)]+['final'] for a in cfg['order']]
    with ThreadPoolExecutor(args.jobs) as workers:
        list(workers.map(lambda pair: call('run_one.py', *pair),tasks))
    call('audit.py')
    audit = (work/'audit.json').read_bytes()
    lock = dict(winners=json.loads(audit)['winners'],audit_sha256=hashlib.sha256(audit).hexdigest())
    (work/'lock.json').write_text(json.dumps(lock,indent=2))
    call('summarize.py')


if __name__ == '__main__':
    main()

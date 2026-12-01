"""Compare saved physical continuations against a pre-audit installed package.

Requires the checkout's generated feature checkpoints and the arrays extra.
The baseline directory must contain an independently installed older wheel.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


SCRIPT = '''import json,sys
import numpy as np
import matterweave
from matterweave.checkpoint import restart
from matterweave.native import potential_spec
frames=list(restart(sys.argv[1],steps=3,pressure=True));result={}
for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques','charges'):
 values=[getattr(f,name) for f in frames]
 if all(v is not None for v in values):result[name]=np.asarray(values)
result['metadata']=np.asarray(json.dumps([dict(step=f.step,potential=f.potential_energy,kinetic=f.kinetic_energy,rotational=f.rotational_kinetic_energy,extended=f.extended_energy,pressure=f.pressure_tensor,chain=f.chain_state,dt=f.settings.dt,potentials=[potential_spec(p) for p in f.settings.potentials],box=f.settings.box,cell=None if f.settings.cell is None else [f.settings.cell.lengths,f.settings.cell.tilts]) for f in frames],sort_keys=True,default=lambda value:value.tolist()))
np.savez(sys.argv[2],**result)
print(matterweave.__file__)
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    baseline=args.baseline_dir.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if not (baseline/'matterweave/__init__.py').is_file():raise ValueError('baseline must contain an installed package')
    families=('softcore-lj','softcore-class2','softcore-charmm','softcore-coulomb','softcore-ewald-real','softcore-morse','gapsys-lj','gapsys-coulomb','softcore-tip4p','activation-schedule')
    cases=[]
    for family in families:
        paths=sorted((root/'benchmarks/results'/family).glob('**/phase*.npz'))
        if not paths:raise ValueError('missing generated checkpoints for '+family)
        selected={paths[0]}
        for marker in ('source-','typed-','weighted-','point','sphere','body','nvt','npt','langevin','protocol'):
            matching=[p for p in paths if marker in str(p.relative_to(root/'benchmarks/results'/family))]
            if matching:selected.add(matching[0])
        if family=='gapsys-lj':
            for name in ('GapsysLennardJones','GapsysClass2LennardJones'):
                matching=[p for p in paths if name in str(p)]
                if matching:selected.add(matching[0])
        cases.extend((family,p) for p in sorted(selected))
    records=[]
    with tempfile.TemporaryDirectory(prefix='mw-audit-continuation-') as isolated:
        for index,(family,checkpoint) in enumerate(cases):
            modules={}
            for role,package in (('baseline',baseline),('corrected',root)):
                # Keep only the selected package and NumPy import directories.
                env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(package),str(Path(np.__file__).resolve().parent.parent))),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
                process=subprocess.run([sys.executable,'-c',SCRIPT,str(checkpoint),str(out/(role+'-'+str(index)+'.npz'))],env=env,cwd=isolated,text=True,capture_output=True,check=True)
                modules[role]=process.stdout.strip()
                if not Path(modules[role]).is_relative_to(package):raise AssertionError('unexpected imported package')
            with np.load(out/('baseline-'+str(index)+'.npz')) as a,np.load(out/('corrected-'+str(index)+'.npz')) as b:
                assert a.files==b.files
                for key in a.files:
                    np.testing.assert_array_equal(a[key],b[key])
                    assert a[key].dtype==b[key].dtype and a[key].shape==b[key].shape and a[key].tobytes()==b[key].tobytes(),key
            record=dict(family=family,checkpoint=str(checkpoint.relative_to(root)),modules=modules,all_arrays_and_metadata_exact=True,blocks=len(a.files))
            records.append(record);print(json.dumps(record),flush=True)
    (out/'verification.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(dict(complete=True,exact_cases=len(records),byte_identical_blocks=sum(row['blocks'] for row in records))),flush=True)


if __name__=='__main__':main()

"""Actual source MBAR vector files, source conversion parity and complete native pooling."""

import argparse
import hashlib
from itertools import product
import json
from math import log
from pathlib import Path
from random import Random
import subprocess
import sys

import numpy as np

from matterweave import MBARSample,iter_mbar,read_mbar,write_mbar,multistate_free_energy
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source
from tests.test_berendsen_pressure import system
from dataclasses import replace
from matterweave import Cell


def convert(args,root,name,path,window):
    output=root/(name+'.npy');source=args.lammps_root/'tools/fep/lmp2ukln.py';result=subprocess.run([sys.executable,str(source),str(path),str(window),str(output)],capture_output=True,text=True,timeout=45);(root/(name+'.stdout')).write_text(result.stdout);(root/(name+'.stderr')).write_text(result.stderr)
    if result.returncode:raise AssertionError(('source MBAR converter',result.returncode,result.stdout,result.stderr))
    return np.load(output)


def compare(args,name,count,window,unequal,skew):
    root=args.out/name;root.mkdir();s=replace(system(),cell=Cell((8.,9.,10.),(.6,-.3,.4) if skew else (0.,)*3));write_data(root/'system.data',s,{});steps=count*window-int(unequal);commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style lj/cut/soft 2 .5 3.5','pair_coeff * * .2 1.1 0','neighbor .1 nsq','fix motion all nve',f'compute target all mbar .7 pair lj/cut/soft lambda * * 0 1 {count}','fix samples all ave/time 1 1 1 c_target mode vector format " %.17g" file source.mbar',f'variable coupling equal "(step<{(count-1)*window})*floor(step/{window})/{count-1}+(step>={(count-1)*window})"',f'fix coupling all adapt/fep {window} pair lj/cut/soft lambda * * v_coupling','timestep .002','thermo_style custom step pe','thermo_modify norm no format float %.17g','thermo 1','run '+str(steps)];run_source(args,root,commands,2);data=read_mbar(root/'source.mbar',window,require_all_states=True);expected=(window+1,)+(window,)*(count-2)+(window-int(unequal),);assert data.sample_counts==expected;source=convert(args,root,'source-array',root/'source.mbar',window);minimum=min(expected);wanted=np.asarray([[sample.reduced_potentials for sample,label in zip(data.samples,data.sampling_states) if label==state][:minimum] for state in range(count)]).transpose(0,2,1);assert source.tobytes()==wanted.tobytes();write_mbar(root/'native.mbar',data.samples);other=read_mbar(root/'native.mbar',window,require_all_states=True);assert data==other;roundtrip=convert(args,root,'native-array',root/'native.mbar',window);assert source.tobytes()==roundtrip.tobytes();record=dict(case=name,states=count,window=window,short_final_window=unequal,cell_lengths=s.cell.lengths,cell_tilts=s.cell.tilts,native_sample_counts=data.sample_counts,native_total_samples=len(data.samples),source_truncated_samples=count*minimum,all_float_values_roundtrip_byte_exact=True,source_converter_array_byte_exact=True);(root/'verification.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent(args):
    rng=Random(175);records=[]
    for i in range(24):
        root=args.out/('partition-'+str(i));root.mkdir();weights=tuple(tuple(rng.randint(1,4) for _ in range(3)) for _ in range(2+i%3));samples=[]
        for state,row in enumerate(weights):
            offset=0
            for x,count in enumerate(row):
                for _ in range(count):offset+=1;samples.append(MBARSample(state*100+offset,tuple(-log(target[x]) for target in weights)))
        path=root/'samples.mbar';write_mbar(path,samples);data=read_mbar(path,100,require_all_states=True);result=multistate_free_energy(data.reduced_potentials,data.sample_counts);expected=tuple(-log(count/data.sample_counts[0]) for count in data.sample_counts);error=max(abs(a-b) for a,b in zip(result.reduced_free_energies,expected))
        if error>4e-10:raise AssertionError(('MBAR file analytic partition',i,error))
        records.append(dict(case=root.name,sample_counts=data.sample_counts,expected=expected,actual=result.reduced_free_energies,error=error,all_samples_retained=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--lammps-root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.lammps_root=args.lammps_root.resolve();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True);source=[]
    for i,(count,window,unequal,skew) in enumerate(product((2,3,5),(2,4),(False,True),(False,True))):source.append(compare(args,'source-'+str(i),count,window,unequal,skew))
    result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),converter_sha256=hashlib.sha256((args.lammps_root/'tools/fep/lmp2ukln.py').read_bytes()).hexdigest(),source=source,independent=independent(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_samples=sum(v['native_total_samples'] for v in source),independent_controls=len(result['independent']))),flush=True)


if __name__=='__main__':main()

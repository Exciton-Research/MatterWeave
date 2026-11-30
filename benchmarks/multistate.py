"""Source compute-mbar vectors, fixed physical trajectories and analytic MBAR partitions."""

import argparse
from dataclasses import asdict,replace
import hashlib
from itertools import product
import json
from math import log
from pathlib import Path
from random import Random

import numpy as np

from matterweave import Cell,SoftCoreLennardJones,SoftCoreMorse,SoftCoreCoulomb,multistate_energies,multistate_free_energy
from matterweave.array_md import periodic_md
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system
from tests.test_multistate import finite_partition


def compare(args,name,s,kind,temperature,shift,count,explicit):
    root=args.out/name;root.mkdir();write_data(root/'system.data',s,{});grid=tuple((j/(count-1))**2 if explicit else j/(count-1) for j in range(count));common=dict(cutoff=3.5,cutoff_mode=shift);charges=None
    if kind=='lj':
        p=SoftCoreLennardJones(.2,1.1,.3,**common);models=tuple((replace(p,activation=value),) for value in grid);style='lj/cut/soft 2 .5 3.5';coeff='.2 1.1 .3';attribute='pair lj/cut/soft lambda * *';actual_grid=grid
    elif kind=='morse':
        p=SoftCoreMorse(.2,1.3,1.1,.3,**common);actual_grid=tuple(.5+1.5*value for value in grid);models=tuple((replace(p,alpha=value),) for value in actual_grid);style='morse/soft 4 .9 3.5';coeff='.2 1.3 1.1 .3';attribute='pair morse/soft alpha * *'
    else:
        p=SoftCoreCoulomb(activation=.3,softness=.5,**common);actual_grid=tuple(-.4+.6*value for value in grid);models=((p,),)*count;charges=tuple(tuple(value if i==1 else charge for i,charge in enumerate(s.charges)) for value in actual_grid);style='coul/cut/soft 2 .5 3.5';coeff='.3';attribute='atom charge 2'
    values='['+','.join(format(value,'.17g') for value in actual_grid)+']';schedule='v_grid' if explicit else f'{actual_grid[0]:.17g} {actual_grid[-1]:.17g} {count}';commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style '+style,'pair_coeff * * '+coeff,'neighbor .1 nsq']+(['pair_modify shift yes'] if shift=='energy_shift' else [])+(['variable grid vector '+values] if explicit else [])+[f'compute target all mbar {temperature:.17g} {attribute} {schedule}','fix motion all nve','timestep .002','thermo_style custom step pe '+' '.join('c_target['+str(i+1)+']' for i in range(count)),'thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 4'];thermo=run_source(args,root,commands,count+2);owners=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[p],dt=.002,steps=4,pressure=True));records=[];errors=np.zeros(5)
    if len(thermo)!=5 or len(owners)!=5:raise AssertionError('source MBAR frame count')
    for f,row,raw in zip(frames,thermo,owners):
        state=replace(s,positions=tuple(map(tuple,f.positions)),velocities=tuple(map(tuple,f.velocities)));before=repr(state);observation=multistate_energies(state,models,temperature,charges_by_state=charges);assert repr(state)==before;errors=np.maximum(errors,(np.max(abs(f.positions-raw[:,1:4])),np.max(abs(f.velocities-raw[:,4:7])),np.max(abs(f.forces-raw[:,7:10])),abs(f.potential_energy-row[1]),np.max(abs(np.asarray(observation.reduced_potentials)-row[2:]))));records.append(asdict(observation))
    if max(errors)>8e-12:raise AssertionError(('source MBAR',name,errors))
    continuation(root/'phase.npz',frames,mid=2);(root/'observations.json').write_text(json.dumps(records,indent=2)+'\n');result=dict(case=name,kind=kind,temperature=temperature,cutoff_mode=shift,states=count,explicit=explicit,source_frames=5,cell_lengths=s.cell.lengths,cell_tilts=s.cell.tilts,position_error=float(errors[0]),velocity_error=float(errors[1]),force_error=float(errors[2]),energy_error=float(errors[3]),reduced_energy_error=float(errors[4]),exact_checkpoint=True);print(json.dumps(result),flush=True);return result


def independent():
    rng=Random(174);records=[]
    for i in range(48):
        counts=tuple(tuple(rng.randint(1,4) for _ in range(3)) for _ in range(2+i%3));matrix,samples=finite_partition(counts);result=multistate_free_energy(matrix,samples);expected=tuple(-log(count/samples[0]) for count in samples);error=max(abs(a-b) for a,b in zip(result.reduced_free_energies,expected))
        if error>4e-10:raise AssertionError(('analytic MBAR partition',i,error))
        records.append(dict(state_multiplicities=counts,sample_counts=samples,expected=expected,result=asdict(result),error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True);source=[];base=replace(system(),charges=(.3,-.2,.1,-.4))
    for i,(skew,kind,temperature,shift,count,explicit) in enumerate(product((False,True),('lj','morse','coul'),(.7,2.),('none','energy_shift'),(3,5),(False,True))):
        if kind=='coul' and shift!='none':continue
        s=replace(base,cell=Cell((8.,9.,10.),(.6,-.3,.4) if skew else (0.,)*3));source.append(compare(args,'source-'+str(i),s,kind,temperature,shift,count,explicit))
    result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),independent_controls=len(result['independent']))),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Zero bonded topology: matched source dynamics, exclusions and exact restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import ZeroBonds,ZeroAngles,ZeroDihedrals,ZeroImpropers,Morse,SpecialBonds,State,Cell,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample
from benchmarks.native_physics import reference,write_data


FIELDS=('bonds','angles','dihedrals','impropers')
CLASSES=(ZeroBonds,ZeroAngles,ZeroDihedrals,ZeroImpropers)
TOPOLOGY=(((0,1,1),(1,2,2),(2,3,1)),((0,1,2,1),(1,2,3,2)),((0,1,2,3,1),),((0,1,2,3,1),))
COEFFICIENTS=(((1,1.1),(2,)),((1,1.2),(2,)),((1,),),((1,),))


def motion(state,terms,dt,steps):return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,potentials=terms,dt=dt,steps=steps,pressure=True))


def matched(args):
    records=[]
    for kind,skew,dt,pair,nocoeff in product((*FIELDS,'all'),(False,True),(.001,.02),(False,True),(False,True)):
        tag='-'.join(map(str,(kind,int(skew),dt,int(pair),int(nocoeff))));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);indices=range(4) if kind=='all' else (FIELDS.index(kind),);topology={FIELDS[i]:TOPOLOGY[i] for i in indices};terms=[CLASSES[i](TOPOLOGY[i],tuple((row[0],) for row in COEFFICIENTS[i]) if nocoeff else COEFFICIENTS[i]) for i in indices];commands=[]
        if pair:
            graph=SpecialBonds(TOPOLOGY[0] and tuple(row[:-1] for row in TOPOLOGY[0]),lj=(0.,0.,.5)) if 'bonds' in topology else None;terms.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=3.5,special_bonds=graph));commands+=['pair_style morse 3.5','pair_coeff * * .03 1.3 1.1']
        else:commands+=['pair_style zero 1.8','pair_coeff * *']
        for i in indices:
            name=FIELDS[i][:-1];commands.append(name+'_style zero'+(' nocoeff' if nocoeff else ''))
            for row in COEFFICIENTS[i]:commands.append(name+'_coeff '+str(row[0])+(' ignored arbitrary coefficients' if nocoeff else (' '+str(row[1]*180/np.pi if i==1 else row[1]) if len(row)==2 else '')))
        if pair and not evaluate(state,terms).energy:raise AssertionError('interacting zero-topology control must retain a nonzero pair energy')
        source,raw=reference(root,args.lmp,state,topology,commands,dt,12,special='special_bonds lj/coul 0 0 .5');native=motion(state,terms,dt,12);maximum=np.zeros(6)
        for row,owners,frame in zip(source,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),max(abs(frame.pressure_tensor.scalar-row[4]),np.max(abs(np.asarray(frame.pressure_tensor)-row[5:])))))
        if not np.isfinite(maximum).all() or max(maximum)>5e-12:raise AssertionError(('zero topology source',tag,maximum))
        continuation(root/'phase.npz',native);payload=dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,potentials=[potential_spec(p) for p in terms],dt=dt,steps=12);(root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');record=dict(case=tag,frames=len(native),exact_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[]
    for skew,dt,scale in product((False,True),(.001,.02),(1.,3.)):
        state=sample(skew);state=replace(state,masses=tuple(scale*m for m in state.masses));terms=tuple(cls(rows,coeff) for cls,rows,coeff in zip(CLASSES,TOPOLOGY,COEFFICIENTS));frames=motion(state,terms,dt,16);maximum=0.
        with localcontext() as context:
            context.prec=100;D=Decimal
            for frame in frames:
                expected=[[float(D(x)+D(dt)*frame.step*D(v)) for x,v in zip(row,speed)] for row,speed in zip(state.positions,state.velocities)];maximum=max(maximum,float(np.max(abs(frame.positions-np.asarray(expected)))))
                if np.any(frame.forces) or frame.potential_energy!=0 or not np.array_equal(frame.velocities,np.asarray(state.velocities)):raise AssertionError('zero topology ballistic invariants')
        if maximum>4e-14:raise AssertionError('100-digit ballistic zero topology')
        tag='ballistic-'+str(skew)+'-'+str(dt)+'-'+str(scale);continuation(args.out/(tag+'.npz'),frames);records.append(dict(case=tag,max_position=maximum,exact_checkpoint=True))
    for positions in (((0.,)*3,)*4,((1e308,0.,0.),(-1e308,0.,0.),(0.,1e308,0.),(0.,0.,-1e308))):
        state=State(range(4),(1.,)*4,positions,((0.,)*3,)*4);result=evaluate(state,tuple(cls(rows,coeff) for cls,rows,coeff in zip(CLASSES,TOPOLOGY,COEFFICIENTS)),virial=True)
        if result.energy!=0 or any(v for row in result.forces for v in row) or any(result.virial):raise AssertionError('zero geometry must remain unused')
        records.append(dict(case='coincident-geometry' if not positions[0][0] else 'overflowing-geometric-differences',energy=result.energy,forces=result.forces,virial=result.virial))
    return records


def imported(args):
    records=[]
    for nocoeff in (False,True):
        root=args.out/('import-nocoeff' if nocoeff else 'import-zero');root.mkdir(parents=True,exist_ok=True);state=sample(True);path=root/'system.data';write_data(path,state,dict(zip(FIELDS,TOPOLOGY)));text=path.read_text()
        for i,(field,coeff) in enumerate(zip(FIELDS,COEFFICIENTS)):
            text+='\n'+field[:-1].title()+' Coeffs\n\n'
            for row in coeff:text+=str(row[0])+(' ignored arbitrary text' if nocoeff else (' '+str(row[1]*180/np.pi if i==1 else row[1]) if len(row)==2 else ''))+'\n'
        path.write_text(text);payload=dict(version=1,system=dict(file='system.data'),potentials=[dict(style='zero_'+field,topology='system',lammps_coefficients='zero/nocoeff' if nocoeff else 'zero') for field in FIELDS]+[dict(style='morse',depth=.03,alpha=1.3,length=1.1,cutoff=3.5)],special_bonds=dict(lj=[0.,0.,.5]),dt=.001,steps=12);runpath=root/'input.json';runpath.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(runpath);path.rename(root/'archived-system.data');runpath.rename(root/'archived-input.json');frames=motion(run.state,run.potentials,run.dt,run.steps);continuation(root/'phase.npz',frames);records.append(dict(case=root.name,deleted_original_inputs=True,exact_checkpoint=True,coefficients=[potential_spec(p)['coefficients'] for p in run.potentials[:4]],exclusion_bonds=run.potentials[-1].special_bonds.bonds))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);imports=imported(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,imports=imports);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent_controls=len(analytic),deleted_input_controls=len(imports),exact_checkpoints=len(source)+sum(row.get('exact_checkpoint',False) for row in analytic)+len(imports))),flush=True)


if __name__=='__main__':main()

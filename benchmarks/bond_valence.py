"""Scalar/vector bond valence: source trajectories and independent site laws."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import BondValence,BondValenceVector,State,Cell,read_lammps_data,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_bond_valence import system,model,oracle,dimer_oracle,write_data


def commands(p,power=2.):
    style='bondval/vec' if p._vector else 'bondval'
    return [f'pair_style hybrid/overlay zero {p._search_cutoff} {style} {power} {p.cutoff}','pair_coeff * * zero']+[f'pair_coeff {a} {b} {style} '+' '.join(format(v,'.17g') for v in values) for a,b,*values in p.coefficients]


def compare(args,label,p,s=None,bath='static',imported=False):
    s=system() if s is None else s;root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);options={};fixes=[];source={}
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    if imported:
        path=root/'molecule.data';write_data(path,p,s);p=type(p)(read_lammps_data(path).pair_coefficients('bondval/vec' if p._vector else 'bondval'),cutoff=p.cutoff);source=dict(data_file=path,read_data_options=('nocoeff',))
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,{},commands(p),.0001,steps,fixes=fixes,record_cells=True,independent_thermo=True,**source)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for vector,r0,alpha,penalty,target,r in product((False,True),(0.,.9),(0.,2.,3.5),(-.2,0.,.3),(0.,.5),(.5,.9,1.5,3.5,4.)):
        cls=BondValenceVector if vector else BondValence;p=cls(((1,1,r0,alpha,penalty,target),),cutoff=3.5);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3));a=evaluate(s,(p,));e,f=dimer_oracle(vector,r0,alpha,penalty,target,r,3.5);error=max(abs(a.energy-e)/max(1.,abs(e)),abs(a.forces[1][0]-f)/max(1.,abs(f)))
        if error>3e-14:raise AssertionError(('independent dimer',vector,r0,alpha,penalty,target,r,error))
        rows.append(dict(vector=vector,r0=r0,alpha=alpha,penalty=penalty,target=target,distance=r,energy=a.energy,radial_force=a.forces[1][0],max_scaled_error=error))
    for vector in (False,True):
        p=model(vector);a=evaluate(system(),(p,));e,_,atomic=oracle(p,system());error=max(abs(a.energy-e),max(abs(x-y) for x,y in zip(p.atomic_energies(system()),atomic)))
        if error>4e-15:raise AssertionError(('heterogeneous independent site sums',vector,error))
        rows.append(dict(case='heterogeneous-site-sums',vector=vector,energy=a.energy,max_scaled_error=error))
    return rows


def audits(args):
    rows=[];s=replace(system(),velocities=((0.,)*3,)*4)
    for vector,power in product((False,True),(0.,1.,3.,4.)):
        p=model(vector);label=f'audit-power-{vector}-{power}';root=args.out/label;root.mkdir(parents=True,exist_ok=True);thermo,atoms=reference(root,args.lmp,s,{},commands(p,power),.0001,0);a=evaluate(s,(p,),virial=True);factor=power/2
        energy_error=abs(a.energy-thermo[0,1]);force_error=np.max(abs(np.array(a.forces)*factor-atoms[0][:,7:10]));pressure_error=np.max(abs(np.array(a.virial)*factor/s.cell.volume-thermo[0,5:11]));raw=np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))
        if max(energy_error,force_error,pressure_error)>2e-12 or raw<1e-4:raise AssertionError((label,energy_error,force_error,pressure_error,raw))
        (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');rows.append(dict(case=label,power=power,source_energy=float(thermo[0,1]),native_quadratic_energy=a.energy,force_scale=factor,max_raw_force_difference=float(raw),energy_residual=energy_error,force_prediction_residual=float(force_error),pressure_prediction_residual=float(pressure_error)))
    return rows


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for vector in (False,True):
        p=model(vector)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name=f'ensemble-{vector}-{geometry}-{bath}';continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',vector,drifts,ratios))
        refinement.append(dict(vector=vector,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for vector,bath,kind in product((False,True),('static','nve','nvt','npt'),('typed','uniform-cutoffs','imported')):
        p=model(vector)
        if kind=='uniform-cutoffs':p=replace(p,coefficients=tuple((*row[:6],3.5) for row in p.coefficients))
        rows.append(compare(args,f'{vector}-{kind}',p,bath=bath,imported=kind=='imported'))
    for vector,alpha,r in product((False,True),(0.,2.,3.5),(.7,1.3,3.49,3.51)):
        cls=BondValenceVector if vector else BondValence;p=cls(((1,1,.9,alpha,.3,.5),),cutoff=3.5);s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3));rows.append(compare(args,f'dimer-{vector}-{alpha}-{r}',p,s))
    for vector,tilt,bath in product((False,True),(False,True),('static','nve','nvt','npt')):
        cls=BondValenceVector if vector else BondValence;p=cls(((1,1,.5,3.,.2,.3),),cutoff=2.2,images=True);s=State((0,),(1.,),((.2,.3,.4),),((.0,.0,.0),),Cell((1.73,)*3,(.2,.1,.15) if tilt else (0.,)*3));rows.append(compare(args,f'primitive-{vector}-{tilt}',p,s,bath))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(row['frames'] for row in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Live-diameter Lennard-Jones source comparisons and analytic limit checks."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import SphereLennardJones,SphereLennardJonesMixture,PeriodicImages,State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_sphere_lj import model,write_data,oracle,system


def compare(args,label,p,table,s,bath='nve',static=False):
    root=args.out/(label+'-'+('static' if static else bath));root.mkdir(parents=True,exist_ok=True)
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    path=root/'spheres.data';diagonal=all(a==b for a,b,*_ in table.coefficients);write_data(path,table,s,diagonal=diagonal)
    options={};fixes=['unfix integrate','uncompute full','compute full all temp/sphere','compute_modify full extra/dof 0','fix integrate all nve/sphere']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes+=['unfix integrate','fix bath all nvt/sphere temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3);fixes+=['unfix integrate','fix bath all npt/sphere temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    law=p.pair if isinstance(p,PeriodicImages) else p
    steps=0 if static else 12;rows,atoms,cells=reference(root,args.lmp,s,{},[f'pair_modify mix {law.mix} shift '+('yes' if law.cutoff_mode=='energy_shift' else 'no')],.0001,steps,data_file=path,pre_commands=(f'pair_style lj/cut/sphere {table.cutoff_ratio}',),fixes=fixes,record_cells=True,independent_thermo=True,atom_style='sphere')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>4e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));(root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for rule,mode,ra,rb in product(('geometric','arithmetic'),('none','energy_shift','force_shift'),(0.,.2,.5),(.3,.5)):
        p=SphereLennardJones(.4,2.5,mix=rule,cutoff_mode=mode);sigma=p._sigma(ra,rb)
        for r in ((0.,1.) if not sigma else (.8*sigma,sigma,1.3*sigma,2*sigma,nextafter(2.5*sigma,0.),2.5*sigma)):
            actual=p.radial(r,ra,rb);expected=oracle(p,r,ra,rb);errors=[abs(a/b-1) if b else abs(a) for a,b in zip(actual,expected)]
            if max(errors)>6e-13:raise AssertionError(('independent diameter LJ',rule,mode,ra,rb,r,actual,expected,errors))
            records.append(dict(mix=rule,mode=mode,radii=[ra,rb],distance=r,energy=actual[0],radial_force=actual[1],max_relative_error=max(errors)))
    for scale in (1e-200,1e200):
        p=SphereLennardJones(scale);s=State((0,1),(1/scale,)*2,((0.,0.,0.),(scale,0.,0.)),((0.,)*3,)*2,radii=(scale/2,)*2);a=evaluate(s,(p,));error=abs(a.forces[1][0]/24-1)
        if a.energy or error>1e-12:raise AssertionError(('extreme scale',scale,a))
        records.append(dict(case='extreme-unit-scale',scale=scale,energy=a.energy,radial_force=a.forces[1][0],max_relative_error=error))
    return records


def ensembles(args):
    s=replace(system(),cell=Cell((10.,)*3),angular_velocities=((.01,.02,.03),)*4);rows=[];refinement=[]
    for kind in ('uniform','typed'):
        p=SphereLennardJones(.4,2.5) if kind=='uniform' else model()
        for mode,bath in product(('none','energy_shift','force_shift'),('nve','nvt','npt','langevin')):
            controls={'nvt':NoseHoover(.1,.3)} if bath=='nvt' else ({'npt':IsotropicNPT(.1,.001,.3,1.)} if bath=='npt' else ({'thermostat':Langevin(.1,.3,81)} if bath=='langevin' else {}));q=replace(p,cutoff_mode=mode);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(q,),dt=.0001,steps=8,pressure=True,**controls));name=f'ensemble-{kind}-{mode}-{bath}';continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(p,),dt=dt,steps=round(.08/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',kind,drifts,ratios))
        refinement.append(dict(case=kind,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for rule,mode,override,bath in product(('geometric','arithmetic'),('none','energy_shift'),(False,True),('nve','nvt','npt')):
        p=model(rule,mode,override);rows.append(compare(args,f'{rule}-{mode}-override-{override}',p,p,system(),bath))
    for rule,mode,bath in product(('geometric','arithmetic'),('none','energy_shift'),('nve','nvt','npt')):
        p=SphereLennardJones(.4,2.5,mix=rule,cutoff_mode=mode);table=SphereLennardJonesMixture(((1,1,.4),(2,2,.4)),cutoff_ratio=2.5,mix=rule,cutoff_mode=mode);rows.append(compare(args,f'uniform-{rule}-{mode}',p,table,system(),bath))
    for rule,mode,tilt,bath in product(('geometric','arithmetic'),('none','energy_shift'),(False,True),('nve','nvt','npt')):
        p=SphereLennardJones(.3,2.2,mix=rule,cutoff_mode=mode);table=SphereLennardJonesMixture(((1,1,.3,2.2),),mix=rule,cutoff_mode=mode);s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3,(.2,.1,.15) if tilt else (0.,)*3),radii=(.5,))
        rows.append(compare(args,f'primitive-{rule}-{mode}-{tilt}',PeriodicImages(p),table,s,bath))
    for rule,mode,radii in product(('geometric','arithmetic'),('none','energy_shift'),((.2,.3),(.3,.5),(.4,.3))):
        p=SphereLennardJones(.4,2.5,mix=rule,cutoff_mode=mode);table=SphereLennardJonesMixture(((1,1,.4,2.5),),mix=rule,cutoff_mode=mode);sigma=p._sigma(*radii);r=1.3*sigma if sigma else 1.;s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),radii=radii);rows.append(compare(args,f'dimer-{rule}-{mode}-{radii[0]}-{radii[1]}',p,table,s,static=True))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(row['frames'] for row in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

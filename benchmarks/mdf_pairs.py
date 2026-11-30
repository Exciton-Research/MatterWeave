"""MDF energy taper, LJ mixing, image cell work and reproducible continuations."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import MDFPairs,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_mdf_pairs import model,STYLES,system,write_data,oracle


def compare(args,label,p,bath='static',s=None,weighted=False,images=False,shift=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=replace(system(),charges=(0.,)*4) if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    special=SpecialBonds(((0,1),(1,2),(2,3)),(.3,.6,.9),(0.,0.,0.)) if weighted else None
    if special is not None:p=replace(p,special_bonds=special)
    data=root/'molecule.data';write_data(data,p,s,special);pre=[f'pair_style {STYLES[p.model]} {p.inner} {p.cutoff}'];commands=['pair_modify mix '+p.mix];fixes=[];options={}
    if weighted:pre+=['bond_style harmonic']
    if shift:commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj .3 .6 .9 coul 0 0 0' if weighted else 'special_bonds lj/coul 1 1 1')
    term=PeriodicImages(p) if images else p;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(term,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>2e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for kind,types in product(STYLES,((1,1),(1,2),(2,2))):
        p=model(kind);inner,cut=p._parameters[types][-2:]
        for r in (.5,.9,inner,nextafter(inner,float('inf')),(inner+cut)/2,nextafter(cut,0.),cut):
            expected=oracle(p,r,*types);error=max(abs(a/b-1) if b else abs(a) for a,b in zip(p.radial(r,*types),expected))
            if error>2e-13:raise AssertionError(('independent taper',kind,types,r,error))
            rows.append(dict(model=kind,types=types,distance=r,max_relative_error=error))
    p=model();sigma=p._parameters[1,1][1]
    for r in (nextafter(sigma,0.),nextafter(sigma,float('inf'))):
        error=abs(p.radial(r)[0]/oracle(p,r)[0]-1)
        if error>2e-14:raise AssertionError(('LJ zero crossing',r,error))
        rows.append(dict(model='lj-zero-crossing',types=(1,1),distance=r,max_relative_error=error))
    return rows


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for kind in STYLES:
        p=model(kind)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+kind+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',kind,drifts,ratios))
        refinement.append(dict(model=kind,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for kind in STYLES:
        p=model(kind)
        for bath,weighted in product(('nve','nvt','npt'),(False,True)):rows.append(compare(args,kind+('-weighted' if weighted else ''),p,bath,weighted=weighted))
        for r in (.8,1.1,1.4,1.5,1.6,1.8,2.1,2.5,2.8,3.):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));rows.append(compare(args,kind+'-scan-'+str(r),p,s=s))
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,));rows.append(compare(args,kind+'-primitive',p,s=s,images=True));rows.append(compare(args,kind+'-source-shift-ignored',p,shift=True))
        if kind=='lj':
            for rule,bath in product(('arithmetic','sixthpower'),('nve','nvt','npt')):rows.append(compare(args,'lj-mix-'+rule,model(mix=rule),bath))
        else:
            signed=replace(p,coefficients=tuple((*row[:2],-row[2],*row[3:-3],-row[-3],*row[-2:]) for row in p.coefficients))
            for bath in ('nve','nvt','npt'):rows.append(compare(args,kind+'-signed',signed,bath))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

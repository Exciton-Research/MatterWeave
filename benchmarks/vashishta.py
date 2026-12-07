"""Vashishta source trajectories, published files and high-precision checks."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import nextafter
from pathlib import Path
import platform
import shutil

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from matterweave import Vashishta,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_vashishta import model,heterogeneous,system,pair_oracle,oracle,write_model,extreme_pairs


def compare(args,label,p,s=None,bath='static',source_file=None):
    s=system() if s is None else s;root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);path=root/'model.vashishta'
    if source_file is None:write_model(path,p)
    else:shutil.copyfile(source_file,path)
    mapping=' '.join(p._labels[t] or 'NULL' for t in range(1,max(s.types)+1));commands=['pair_style vashishta',f'pair_coeff * * {path.name} {mapping}'];options={};fixes=[]
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3);fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;units='metal' if source_file is not None else 'lj';thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,fixes=fixes,units=units,record_cells=True,independent_thermo=True)
    if source_file is None:
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
        for f,row,a,cell in zip(frames,thermo,atoms,cells):
            geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        if max(errors)>3e-10:raise AssertionError((label,bath,errors))
        if steps:continuation(root/'restart.npz',frames)
        record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    else:
        a=evaluate(s,(p,),virial=True);errors=[abs(a.energy-thermo[0,1]),np.max(abs(np.array(a.forces)-atoms[0][:,7:10])),np.max(abs(np.array(a.virial)*1602176.5/s.cell.volume-thermo[0,5:11]))*s.cell.volume/1602176.5]
        if max(errors)>2e-8:raise AssertionError(('published file',label,errors))
        record=dict(case=root.name,frames=1,exact_restart=False,units=units,coulomb_constant=p.coulomb_constant,energy_force_virial_errors=list(map(float,errors)),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for eta,l1,l4,constant in product((0.,1.,7.,12.),(0.,1.,2.),(0.,.8,3.),(0.,1.,14.399645)):
        p=model(coulomb_constant=constant);row=list(p.records[0]);row[4]=eta;row[7]=l1;row[9]=l4;p=replace(p,records=(tuple(row),))
        for r in (.2,.7,1.2,2.9,nextafter(p.cutoff,0.),p.cutoff):
            actual=p.pair_radial(r);expected=pair_oracle(p,r);error=max(abs(a/b-1) if b else abs(a) for a,b in zip(actual,expected))
            if error>3e-12:raise AssertionError(('independent screened pair',eta,l1,l4,constant,r,error))
            records.append(dict(eta=eta,lambda1=l1,lambda4=l4,coulomb_constant=constant,distance=r,energy=actual[0],radial_force=actual[1],max_relative_error=error))
    for factory,c,gamma in product((model,heterogeneous),(0.,2.,100.),(0.,.7,3.)):
        p=factory();rows=[]
        for record in p.records:
            row=list(record);row[3]=row[5]=row[6]=row[8]=row[10]=0.;row[15]=c
            if row[1]==row[2]:row[13]=gamma
            rows.append(tuple(row))
        p=replace(p,records=tuple(rows));s=system() if factory is model else replace(system(),types=(1,2,1,2));actual=evaluate(s,(p,)).energy;expected=oracle(p,s);error=abs(actual-expected)/max(1.,abs(expected))
        if error>3e-15:raise AssertionError(('independent angular sum',c,gamma,error))
        records.append(dict(case='angular-sum',heterogeneous=factory is heterogeneous,C=c,gamma=gamma,energy=actual,expected=expected,max_scaled_error=error))
    for p,s,r in extreme_pairs():
        a=evaluate(s,(p,));e,f=pair_oracle(p,r);error=max(abs(a.energy/e-1),abs(a.forces[1][0]/f-1))
        if error>5e-13:raise AssertionError(('extreme charge product',r,error))
        records.append(dict(case='extreme-charge-product',distance=r,energy=a.energy,radial_force=a.forces[1][0],max_relative_error=error))
    return records


def ensembles(args):
    records=[];refinement=[]
    for name,factory in (('single',model),('mixed',heterogeneous)):
        p=factory();s=replace(system(),cell=Cell((8.,9.,10.)),types=(1,)*4 if name=='single' else (1,2,1,2))
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label=f'ensemble-{name}-{geometry}-{bath}';continuation(args.out/(label+'.npz'),frames);records.append(dict(case=label,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',name,drifts,ratios))
        refinement.append(dict(case=name,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--potentials',type=Path,default=lammps_potentials());args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for name,component,bath in product(('single','mixed'),('pair','angle','combined'),('static','nve','nvt','npt')):
        factory=model if name=='single' else heterogeneous;p=factory();rows=[]
        for record in p.records:
            row=list(record)
            if component=='pair':row[12]=0.
            elif component=='angle':row[3]=row[5]=row[6]=row[8]=row[10]=0.
            rows.append(tuple(row))
        p=replace(p,records=tuple(rows));s=replace(system(),types=(1,)*4 if name=='single' else (1,2,1,2));records.append(compare(args,f'{name}-{component}',p,s,bath))
    for name,tilt,bath in product(('single','mixed'),(False,True),('static','nve','nvt','npt')):
        p=model() if name=='single' else heterogeneous();positions=((.2,.3,.4),) if name=='single' else ((.2,.3,.4),(1.,.9,.7));length=1.73 if name=='single' else 2.73;s=State(tuple(range(len(positions))),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((length,)*3,(.2,.1,.15) if tilt else (0.,)*3),types=(1,) if name=='single' else (1,2));records.append(compare(args,f'primitive-{name}-{tilt}',p,s,bath))
    for filename,names in (('SiC.vashishta',('Si','C')),('InP.vashishta',('In','P')),('SiO.1990.vashishta',('Si','O')),('SiO.1994.vashishta',('Si','O')),('SiO.1997.vashishta',('Si','O'))):
        path=args.potentials/filename;p=Vashishta.from_file(path,type_elements=tuple(enumerate(names,1)),coulomb_constant=14.399645);s=replace(system(),positions=((2.,2.,2.),(3.65,2.1,2.2),(2.5,3.6,2.4),(3.5,3.7,2.3)),velocities=((0.,)*3,)*4,types=(1,2,2,1),cell=Cell((20.,)*3));records.append(compare(args,'published-'+filename,p,s,source_file=path))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

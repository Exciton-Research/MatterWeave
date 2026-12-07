"""Embedded-ion source splines, analytic charges and continued dynamics."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import hypot,isfinite
from pathlib import Path
import platform
import shutil

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from matterweave import EIM,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_eim import model,system,radial_oracle,oracle,write_model,write_data


def source_commands(p,s,path):
    mapping=tuple(p._labels[t] for t in range(1,max(s.types)+1));names=tuple(dict.fromkeys(e for e in mapping if e is not None));return ['pair_style eim','pair_coeff * * '+' '.join((*names,str(path),*(e or 'NULL' for e in mapping)))]


def compare(args,label,p,s=None,bath='static',source_file=None):
    s=system() if s is None else s;root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);path=root/'model.eim';data=root/'atoms.data'
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    if source_file is None:write_model(path,p)
    else:shutil.copyfile(source_file,path)
    write_data(data,s);options={};fixes=[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3);fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;units='metal' if source_file is not None else 'lj';thermo,atoms,cells=reference(root,args.lmp,s,{},source_commands(p,s,path.name),.0001,steps,fixes=fixes,units=units,data_file=data,atom_style='atomic',record_cells=True,independent_thermo=True)
    if source_file is None:
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
        for f,row,a,cell in zip(frames,thermo,atoms,cells):
            geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        if not np.all(np.isfinite(errors)) or max(errors)>5e-10:raise AssertionError((label,bath,errors))
        if steps:continuation(root/'restart.npz',frames)
        record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    else:
        a=evaluate(s,(p,),virial=True);errors=[abs(a.energy-thermo[0,1]),np.max(abs(np.array(a.forces)-atoms[0][:,7:10])),np.max(abs(np.array(a.virial)*1602176.5/s.cell.volume-thermo[0,5:11]))*s.cell.volume/1602176.5]
        if not np.all(np.isfinite(errors)) or max(errors)>3e-8:raise AssertionError(('published file',label,errors))
        record=dict(case=root.name,frames=1,exact_restart=False,units=units,energy_force_virial_errors=list(map(float,errors)),ionic_charges=p.ionic_charges(s),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for kind,baseline in product((1,2),(False,True)):
        p=model(kind,'analytic',baseline);s=system();a=evaluate(s,(p,));e,q,v,forces=oracle(p,s);error=max(abs(a.energy-e),max(abs(x-y) for x,y in zip(p.ionic_charges(s),q)),max(abs(x-y) for x,y in zip(p.electric_potentials(s),v)),max(abs(x-y) for x,y in zip(sum(a.forces,()),sum(forces,()))))
        if error>1e-13:raise AssertionError(('independent ionic environment',kind,baseline,error))
        records.append(dict(case='ionic-environment',kind=kind,baseline=baseline,energy=a.energy,ionic_charges=p.ionic_charges(s),electric_potentials=p.electric_potentials(s),max_absolute_error=error))
        for first,second,r in product((1,2),(1,2),(.1,.3,.7,1.,1.2,1.8,2.,2.2001,2.8,3.4,3.6)):
            actual=p.radial_functions(r,first,second);expected=radial_oracle(p,r,first,second);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>1e-13:raise AssertionError(('independent EIM functions',kind,baseline,first,second,r,error))
            records.append(dict(case='radial-functions',kind=kind,baseline=baseline,types=[first,second],distance=r,max_scaled_error=error))
    return records


def audits(args):
    records=[];p=model();pairs=tuple((*row[:4],0.,*row[5:]) for row in p.pairs);p=replace(p,pairs=pairs);r=2.2001;s=State((0,1),(1.,2.),((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));root=args.out/'audit-charge-tail';root.mkdir(parents=True,exist_ok=True);path=root/'model.eim';data=root/'atoms.data';write_model(path,p);write_data(data,s);thermo,atoms=reference(root,args.lmp,s,{},source_commands(p,s,path.name),.0001,0,data_file=data,atom_style='atomic');a=evaluate(s,(p,));analytic=evaluate(s,(replace(p,mode='analytic'),));error=max(abs(a.energy-thermo[0,1]),float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))))
    if error>3e-20 or analytic.energy!=0. or not a.energy:raise AssertionError(('spline charge tail',error,a.energy,analytic.energy))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');records.append(dict(case=root.name,distance=hypot(*s.displacement(0,1)),source_energy=float(thermo[0,1]),spline_energy=a.energy,analytic_energy=analytic.energy,spline_charges=p.ionic_charges(s),max_source_residual=error))
    p=model();s=State((0,1),(1.,2.),((1.,1.,1.),)*2,((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));root=args.out/'audit-flat-core';root.mkdir(parents=True,exist_ok=True);path=root/'model.eim';data=root/'atoms.data';write_model(path,p);write_data(data,s);thermo,atoms=reference(root,args.lmp,s,{},source_commands(p,s,path.name),.0001,0,data_file=data,atom_style='atomic');a=evaluate(s,(p,),virial=True)
    if abs(a.energy/thermo[0,1]-1)>1e-13 or np.all(np.isfinite(atoms[0][:,7:10])) or a.forces!=((0.,)*3,)*2:raise AssertionError('source flat-core overlap audit')
    (root/'thermo.json').write_text(json.dumps([[float(x) if isfinite(x) else str(x) for x in row] for row in thermo])+'\n');records.append(dict(case=root.name,source_energy=float(thermo[0,1]),native_energy=a.energy,source_forces_nonfinite=True,native_forces=a.forces,native_virial=a.virial));return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for kind,mode in product((1,2),('spline','analytic')):
        p=model(kind,mode)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label=f'ensemble-{kind}-{mode}-{geometry}-{bath}';continuation(args.out/(label+'.npz'),frames);records.append(dict(case=label,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',kind,mode,drifts,ratios))
        refinement.append(dict(kind=kind,mode=mode,max_energy_drifts=drifts,ratios=ratios))
    tables=[]
    for kind in (1,2):
        p=model(kind,'analytic');r=p.cutoff/3;expected=radial_oracle(p,r);rows=[]
        for count in (501,1001,2001,4001):
            actual=replace(p,mode='spline',grid_points=count).radial_functions(r,1,2);rows.append(dict(grid_points=count,value_error=max(abs(actual[i]-expected[i]) for i in (0,2,4)),derivative_error=max(abs(actual[i]-expected[i]) for i in (1,3,5))))
        if not all(b['value_error']<a['value_error'] and b['derivative_error']<a['derivative_error'] for a,b in zip(rows,rows[1:])):raise AssertionError(('spline refinement',kind,rows))
        tables.append(dict(kind=kind,distance=r,errors=rows))
    return records,refinement,tables


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--potentials',type=Path,default=lammps_potentials());args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for kind,baseline,bath in product((1,2),(False,True),('nve','nvt','npt')):
        p=model(kind,baseline=baseline);records.append(compare(args,f'cluster-{kind}-baseline-{baseline}',p,bath=bath))
    for kind,basis,tilt,bath in product((1,2),('single','mixed'),(False,True),('nve','nvt','npt')):
        p=model(kind,baseline=True);p=replace(p,type_elements=((1,'A'),)) if basis=='single' else p;positions=((.2,.3,.4),) if basis=='single' else ((.2,.3,.4),(1.,.9,.7));length=1.73 if basis=='single' else 2.73;types=(1,) if basis=='single' else (1,2);s=State(tuple(range(len(positions))),p.masses_for_types(types),positions,((0.,)*3,)*len(positions),Cell((length,)*3,(.2,.1,.15) if tilt else (0.,)*3),types=types);records.append(compare(args,f'primitive-{kind}-{basis}-{tilt}',p,s,bath))
    path=args.potentials/'ffield.eim'
    for names in (('Na','Cl'),('Li','F'),('K','Br'),('Cs','Id')):
        p=EIM.from_file(path,type_elements=tuple(enumerate(names,1)));s=system();s=replace(s,masses=p.masses_for_types(s.types),positions=tuple(tuple(1.8*v for v in row) for row in s.positions),velocities=((0.,)*3,)*4,cell=Cell((24.,)*3));records.append(compare(args,'published-'+'-'.join(names),p,s,source_file=path))
    native,refinement,tables=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,spline_refinement=tables,exact_continuations=sum(row['exact_restart'] for row in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Analytic EDIP/multi, source grid audits and independent environments."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import exp,hypot
from pathlib import Path
import platform
import shutil

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from matterweave import EDIP,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_edip import model,heterogeneous,system,oracle,write_model,small_angle,scaled


def compare(args,label,p,s=None,bath='static',source_file=None):
    s=system() if s is None else s;root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);path=root/'model.edip'
    if source_file is None:write_model(path,p)
    else:shutil.copyfile(source_file,path)
    mapping=' '.join(p._labels[t] or 'NULL' for t in range(1,max(s.types)+1));commands=['pair_style edip/multi',f'pair_coeff * * {path.name} {mapping}'];options={};fixes=[]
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
        if max(errors)>4e-10:raise AssertionError((label,bath,errors))
        if steps:continuation(root/'restart.npz',frames)
        record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    else:
        a=evaluate(s,(p,),virial=True);errors=[abs(a.energy-thermo[0,1]),np.max(abs(np.array(a.forces)-atoms[0][:,7:10])),np.max(abs(np.array(a.virial)*1602176.5/s.cell.volume-thermo[0,5:11]))*s.cell.volume/1602176.5]
        if max(errors)>2e-8:raise AssertionError(('published file',label,errors))
        record=dict(case=root.name,frames=1,exact_restart=False,units=units,energy_force_virial_errors=list(map(float,errors)),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for factory,alpha,beta,eta in product((model,heterogeneous),(0.,.5,1.5,4.),(0.,.08,.3),(0.,.2,1.)):
        p=factory();records=[]
        for original in p.records:
            row=list(original);row[9]=eta
            if row[1]==row[2]:row[7]=alpha;row[8]=beta
            records.append(tuple(row))
        p=replace(p,records=records);s=system() if factory is model else replace(system(),types=(1,2,1,2));a=evaluate(s,(p,));e,z,atomic=oracle(p,s);error=max(abs(a.energy-e)/max(1.,abs(e)),max(abs(x-y) for x,y in zip(p.coordination(s),z)),max(abs(x-y)/max(1.,abs(y)) for x,y in zip(p.atomic_energies(s),atomic)))
        if error>7e-15:raise AssertionError(('independent EDIP',factory.__name__,alpha,beta,eta,error))
        rows.append(dict(heterogeneous=factory is heterogeneous,alpha=alpha,beta=beta,eta=eta,energy=a.energy,coordination=p.coordination(s),max_scaled_error=error))
    p,s=small_angle();a=evaluate(s,(p,));error=max(abs(a.energy/6e-61-1),abs(a.forces[1][1]/-1.2e-30-1))
    if error>8e-14:raise AssertionError(('tiny angular energy',error))
    rows.append(dict(case='tiny-angular-energy',energy=a.energy,force_y=a.forces[1][1],max_relative_error=error))
    p=model();s=system();a=evaluate(s,(p,),virial=True);length,energy=1e-10,1e-21;q=scaled(p,length,energy);tiny=replace(s,positions=tuple(tuple(v*length for v in row) for row in s.positions),cell=Cell(tuple(v*length for v in s.cell.lengths),tuple(v*length for v in s.cell.tilts)));b=evaluate(tiny,(q,),virial=True);error=max(abs(b.energy/energy-a.energy),max(abs(x*length/energy-y) for x,y in zip(sum(b.forces,()),sum(a.forces,()))),max(abs(x/energy-y) for x,y in zip(b.virial,a.virial)))
    if error>5e-14:raise AssertionError(('unit covariance',error))
    rows.append(dict(case='unit-covariance',length_scale=length,energy_scale=energy,max_scaled_error=error));return rows


def audits(args):
    rows=[]
    for distance in (.913579,1.357913):
        root=args.out/('audit-grid-'+str(distance));root.mkdir(parents=True,exist_ok=True);p=model();record=list(p.records[0]);record[8]=record[11]=0.;p=replace(p,records=(record,));path=root/'model.edip';write_model(path,p);s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+distance,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3));thermo,atoms=reference(root,args.lmp,s,{},['pair_style edip',f'pair_coeff * * {path.name} X'],.0001,0);a=evaluate(s,(p,));q=p._parameters(1,1,1);r=hypot(*s.displacement(0,1));location=(r-.1)*8000;index=int(location);fraction=location-index;node=.1
        # The source constructs its nodes by repeated floating-point addition.
        for _ in range(index):node+=1/8000
        def point(x):return (q.B/x)**q.rho,q.A*exp(q.sigma/(x-q.a))
        power0,screen0=point(node);power1,screen1=point(node+1/8000);power=power0+(power1-power0)*fraction;screen=screen0+(screen1-screen0)*fraction;predicted_e=2*(power-1)*screen;predicted_f=2*screen*(q.rho*power/r+(power-1)*q.sigma/(q.a-r)**2);e_res=abs(predicted_e-thermo[0,1]);f_res=abs(predicted_f-atoms[0][1,7])
        if max(e_res,f_res)>4e-12 or max(abs(a.energy-thermo[0,1]),abs(a.forces[1][0]-atoms[0][1,7]))<1e-10:raise AssertionError(('source grid prediction',distance,e_res,f_res,a.energy,thermo[0,1]))
        (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');rows.append(dict(case=root.name,distance=r,source_energy=float(thermo[0,1]),native_energy=a.energy,source_force=float(atoms[0][1,7]),native_force=a.forces[1][0],predicted_source_energy=predicted_e,predicted_source_force=predicted_f,energy_residual=e_res,force_residual=f_res))
    root=args.out/'audit-cutoff-buffer';root.mkdir(parents=True,exist_ok=True);p=model();record=list(p.records[0]);record[8]=record[10]=record[11]=record[14]=0.;p=replace(p,records=(record,));path=root/'model.edip';write_model(path,p);r=p.cutoff-5e-7;s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3));thermo,atoms=reference(root,args.lmp,s,{},['pair_style edip/multi',f'pair_coeff * * {path.name} X'],.0001,0);a=evaluate(s,(p,));q=p._parameters(1,1,1);r=hypot(*s.displacement(0,1));predicted_e=2*q.A*((q.B/r)**q.rho-1);predicted_f=2*q.A*q.rho*(q.B/r)**q.rho/r
    if thermo[0,1]!=0. or atoms[0][1,7]!=0. or max(abs(a.energy-predicted_e),abs(a.forces[1][0]-predicted_f))>3e-16:raise AssertionError('EDIP/multi cutoff buffer audit')
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');rows.append(dict(case=root.name,distance=r,source_energy=float(thermo[0,1]),source_force=float(atoms[0][1,7]),native_energy=a.energy,native_force=a.forces[1][0],analytic_energy=predicted_e,analytic_force=predicted_f))
    root=args.out/'audit-tiny-angle';root.mkdir(parents=True,exist_ok=True);p,s=small_angle();path=root/'model.edip';write_model(path,p);thermo,atoms=reference(root,args.lmp,s,{},['pair_style edip/multi',f'pair_coeff * * {path.name} A B'],.0001,0);a=evaluate(s,(p,));force_error=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10])))
    if thermo[0,1]!=0. or abs(a.energy/6e-61-1)>8e-14 or force_error>5e-44:raise AssertionError(('tiny EDIP angle audit',thermo[0,1],a.energy,force_error))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');rows.append(dict(case=root.name,source_energy=float(thermo[0,1]),native_energy=a.energy,analytic_energy=6e-61,max_force_difference=force_error))
    root=args.out/'audit-si-buffer';root.mkdir(parents=True,exist_ok=True);length,energy=1e-10,1e-21;p=scaled(model(),length,energy);s=system();s=replace(s,positions=tuple(tuple(v*length for v in row) for row in s.positions),velocities=((0.,)*3,)*4,cell=Cell(tuple(v*length for v in s.cell.lengths),tuple(v*length for v in s.cell.tilts)));path=root/'model.edip';write_model(path,p);thermo,atoms=reference(root,args.lmp,s,{},['pair_style edip/multi',f'pair_coeff * * {path.name} X'],.0001,0,units='si',fixes=[f'neighbor {.3*length} bin']);a=evaluate(s,(p,));expected=evaluate(system(),(model(),)).energy*energy
    if thermo[0,1]!=0. or np.any(atoms[0][:,7:10]) or abs(a.energy/expected-1)>5e-14:raise AssertionError(('SI endpoint buffer audit',thermo[0,1],a.energy,expected))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');rows.append(dict(case=root.name,units='si',length_scale=length,energy_scale=energy,source_energy=float(thermo[0,1]),native_energy=a.energy,analytic_scaled_energy=expected,max_native_force=float(np.max(abs(np.array(a.forces))))));return rows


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
        p=model() if name=='single' else heterogeneous();rows=[]
        for record in p.records:
            row=list(record)
            if component=='pair':row[11]=0.
            elif component=='angle':row[3]=0.
            rows.append(tuple(row))
        p=replace(p,records=rows);s=replace(system(),types=(1,)*4 if name=='single' else (1,2,1,2));records.append(compare(args,f'{name}-{component}',p,s,bath))
    for name,tilt,bath in product(('single','mixed'),(False,True),('static','nve','nvt','npt')):
        p=model() if name=='single' else heterogeneous();positions=((.2,.3,.4),) if name=='single' else ((.2,.3,.4),(1.,.9,.7));length=1.73 if name=='single' else 2.73;s=State(tuple(range(len(positions))),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((length,)*3,(.2,.1,.15) if tilt else (0.,)*3),types=(1,) if name=='single' else (1,2));records.append(compare(args,f'primitive-{name}-{tilt}',p,s,bath))
    for filename,names in (('Si.edip',('Si',)),('SiC.edip',('Si','C'))):
        path=args.potentials/filename;p=EDIP.from_file(path,type_elements=tuple(enumerate(names,1)));s=replace(system(),positions=((2.,2.,2.),(3.65,2.1,2.2),(2.5,3.6,2.4),(3.5,3.7,2.3)),velocities=((0.,)*3,)*4,types=(1,)*4 if len(names)==1 else (1,2,2,1),cell=Cell((20.,)*3));records.append(compare(args,'published-'+filename,p,s,source_file=path))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

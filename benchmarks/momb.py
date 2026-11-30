"""MOMB Morse/dispersion forces, source shift conventions and damped limits."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform

import numpy as np

from matterweave import MOMB,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_momb import model,table,system,write_data,oracle


def profiles():
    p=model();return (('momb',p),('morse-only',replace(p,scale=0.)),('dispersion-only',replace(p,depth=0.)),('half-damping',replace(p,damping=0.)),('broad',replace(p,damping=5.,scale=.5)),('constant-morse',replace(p,alpha=0.)))


def compare(args,label,p,bath='static',s=None,weighted=False,images=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=replace(system(),charges=(0.,)*4) if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    t=table(p);special=SpecialBonds(((0,1),(1,2),(2,3)),(.3,.6,.9),(0.,0.,0.)) if weighted else None
    if weighted:t=replace(t,special_bonds=special)
    data=root/'molecule.data';write_data(data,t,s,special);pre=[f'pair_style momb {p.cutoff} {p.scale} {p.damping}'];commands=[];fixes=[];options={}
    if weighted:pre+=['bond_style harmonic']
    if p.cutoff_mode=='energy_shift':commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj .3 .6 .9 coul 0 0 0' if weighted else 'special_bonds lj/coul 1 1 1')
    term=PeriodicImages(t) if images else t;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(term,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for label,p in (*profiles(),('strong-damping',replace(model(),depth=0.,dispersion=1e300,damping=1000.)),('scaled-radius',replace(model(),radius=1e-309,damping=1e-308))):
        for r in (.1,.5,.9,1.1,1.5,1.8,2.5,3.5):
            expected=oracle(p,r);error=max(abs(a/b-1) if b else abs(a) for a,b in zip(p.radial(r),expected))
            if error>5e-13:raise AssertionError(('independent MOMB',label,r,error))
            records.append(dict(case=label,distance=r,max_relative_error=error))
    return records


def audits(args):
    records=[]
    for label,p,r in (('morse-only-shift',replace(model(),cutoff_mode='energy_shift'),1.2),('strong-damping',replace(model(),depth=0.,dispersion=1e300,damping=1000.),.1)):
        root=args.out/('audit-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((12.,)*3),types=(1,2));t=table(p);child=t._parameters[1,2];data=root/'molecule.data';write_data(data,t,s);commands=['pair_modify shift yes'] if p.cutoff_mode=='energy_shift' else []
        thermo,atoms=reference(root,args.lmp,s,{},commands,.0001,0,data_file=data,pre_commands=[f'pair_style momb {p.cutoff} {p.scale} {p.damping}']);native=evaluate(s,(t,));record=dict(case=label,source_energy=float(thermo[0,1]) if isfinite(thermo[0,1]) else str(thermo[0,1]),source_radial_force=float(atoms[0][1,7]) if isfinite(atoms[0][1,7]) else str(atoms[0][1,7]),native_energy=native.energy,native_radial_force=native.forces[1][0])
        if label=='morse-only-shift':
            prediction=oracle(child,child.cutoff)[0]-oracle(replace(child,scale=0.),child.cutoff)[0];residual=abs(thermo[0,1]-native.energy-prediction)
            if residual>5e-15 or abs(atoms[0][1,7]-native.forces[1][0])>5e-15:raise AssertionError((label,residual))
            record.update(predicted_energy_difference=prediction,independent_source_residual=residual)
        else:
            e,f=oracle(child,r);residual=max(abs(native.energy/e-1),abs(native.forces[1][0]/f-1))
            if residual>5e-13 or np.all(np.isfinite(atoms[0][:,7:10])):raise AssertionError((label,residual))
            record['independent_native_relative_error']=residual
        (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in thermo])+'\n');records.append(record)
    return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for mode in ('none','energy_shift','force_shift'):
        p=replace(model(),cutoff_mode=mode)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+mode+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',mode,drifts,ratios))
        refinement.append(dict(mode=mode,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):records.append(compare(args,label,p,bath))
        for r in (.8,1.1,1.4,1.5,1.8,2.3,3.3,3.5):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));records.append(compare(args,label+'-scan-'+str(r),p,s=s))
    records.append(compare(args,'morse-shifted',replace(model(),scale=0.,cutoff_mode='energy_shift')))
    for bath in ('nve','nvt','npt'):records.append(compare(args,'weighted',model(),bath,weighted=True))
    s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,));records.append(compare(args,'primitive',model(),s=s,images=True));native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Matched Beck/Pirani/Wang-Frenkel radial forces, singular limits and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite,nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import (Beck,Pirani,WangFrenkel,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_special_radial import models,STYLES,system,write_data,oracle


def profiles():
    b,p,w=models()
    return (('beck',b),('beck-signed',replace(b,amplitude=-b.amplitude,dispersion=-b.dispersion,core=-b.core)),
        ('beck-even-core',replace(b,alpha=0.)),('pirani',p),('pirani-lj',replace(p,alpha=0.,beta=12.)),
        ('pirani-ion',replace(p,gamma=1.)),('pirani-cross',Pirani(4.,2.,3.,1.,.2,3.)),
        ('wf',w),('wf-1-1',replace(w,nu=1,mu=1)),('wf-3-2',replace(w,nu=3,mu=2)))


def compare(args,label,p,bath='static',s=None,images=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    data=root/'molecule.data';write_data(data,p,s);style,fields=STYLES[type(p)];options={};fixes=[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    commands=['pair_modify shift yes'] if p.cutoff_mode=='energy_shift' and not isinstance(p,Beck) else []
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=(f'pair_style {style} {p.cutoff}',),fixes=fixes,record_cells=True,independent_thermo=True)
    potential=PeriodicImages(p) if images else p
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(potential,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for label,p in (*profiles(),('pirani-log',replace(models()[1],alpha=0.,beta=6.))):
        for r in (.2,.5,.7,.9,1.,1.1,1.3,1.7,2.3,nextafter(p.cutoff,0.)):
            actual=p.radial(r);expected=oracle(p,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>8e-14:raise AssertionError(('independent law',label,r,error))
            records.append(dict(case=label,distance=r,scaled_error=error))
    for nu,mu in product((1,2,3),(1,2,3)):
        p=WangFrenkel(.3,.9,nu,mu,1.2);r=nextafter(p.cutoff,0.);actual=p.radial(r);expected=oracle(p,r)
        error=max(abs(a/b-1) for a,b in zip(actual,expected) if b)
        if error>8e-14:raise AssertionError(('independent cutoff tail',nu,mu,error))
        records.append(dict(case='wf-cutoff-relative',nu=nu,mu=mu,max_relative_error=error))
    return records


def source_audits(args):
    records=[]
    cases=(('pirani-exponent-cross',Pirani(4.,2.,3.,1.,.2,3.),.5),('pirani-constant-exponent-limit',Pirani(0.,6.,6.,1.1,.2,3.),.9),
        ('beck-smooth-overlap',replace(models()[0],alpha=0.),0.))
    for label,p,r in cases:
        root=args.out/('audit-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));data=root/'molecule.data';write_data(data,p,s)
        rows,atoms=reference(root,args.lmp,s,{},[],.0001,0,data_file=data,pre_commands=(f'pair_style {STYLES[type(p)][0]} {p.cutoff}',))
        a=evaluate(s,(p,));energy,force=oracle(p,r);native_error=max(abs(a.energy-energy),abs(a.forces[1][0]-force))
        if native_error>8e-14:raise AssertionError(('independent singular-limit audit',label,native_error))
        raw=dict(energy=str(rows[0,1]),forces=[[str(v) for v in row] for row in atoms[0][:,7:10]])
        if np.all(np.isfinite(atoms[0][:,7:10])):raise AssertionError(('expected source undefined force',label,raw))
        (root/'raw-thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in rows])+'\n')
        records.append(dict(case=label,raw_source=raw,native_energy=a.energy,native_radial_force=force,independent_native_error=native_error))
    return records


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    controls=[]
    for p,mode in product(models(),('none','energy_shift','force_shift')):controls.append((type(p).__name__+'-'+mode,replace(p,cutoff_mode=mode)))
    controls.extend((('pirani-log',replace(models()[1],alpha=0.,beta=6.)),('pirani-cross',Pirani(4.,2.,3.,1.,.2,3.))))
    for label,p in controls:
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**options));name='ensemble-'+label+'-'+geometry+'-'+bath
                continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for r in (.85,1.,1.1,1.4,1.8,nextafter(p.cutoff,0.),p.cutoff):
            s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));rows.append(compare(args,label+'-scan-'+str(r),p,s=s))
        if isinstance(p,WangFrenkel):
            s=State((0,1),(1.,)*2,((0.,0.,0.),(p.minimum,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));rows.append(compare(args,label+'-minimum',p,s=s))
        if not isinstance(p,Beck):rows.append(compare(args,label+'-shifted',replace(p,cutoff_mode='energy_shift')))
    for p in models():
        label=type(p).__name__;s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.7,)*3));rows.append(compare(args,label+'-primitive',p,s=s,images=True))
    native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),source_audits=source_audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

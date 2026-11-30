"""Finite Slater pair charge forces, regular overlap, cutoff mixing and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform

import numpy as np

from matterweave import SlaterCoulomb,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_slater_coulomb import model,table,system,write_data,oracle


def compare(args,label,p,bath='static',s=None,mix='geometric',weighted=False,images=False,shift=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    t=table(p,mix);special=SpecialBonds(((0,1),(1,2),(2,3)),(0.,0.,0.),(.3,.6,.9)) if weighted else None
    if weighted:t=replace(t,special_bonds=special)
    data=root/'molecule.data';write_data(data,t,s,special);pre=[f'pair_style coul/slater/cut {p.decay_length} {p.cutoff}'];commands=[f'dielectric {p.dielectric}','pair_modify mix '+mix];fixes=[];options={}
    if weighted:pre+=['bond_style harmonic']
    if shift:commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj 0 0 0 coul .3 .6 .9' if weighted else 'special_bonds lj/coul 1 1 1')
    term=PeriodicImages(t) if images else t;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(term,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for length,dielectric,r in product((.3,1.,2.,1e100),(1.,78.),(0.,1e-200,1e-10,.01,.3,.49,.5,.51,1.,3.5)):
        p=SlaterCoulomb(length,dielectric=dielectric);expected=oracle(p,r);error=max(abs(a/b-1) if b else abs(a) for a,b in zip(p.radial(r),expected))
        if error>4e-13:raise AssertionError(('independent Slater law',length,dielectric,r,error))
        records.append(dict(decay_length=length,dielectric=dielectric,distance=r,max_relative_error=error))
    for r,q,length in ((0.,1e-200,1e-309),(1e-100,1e-200,1e-100),(1.,1e200,1e200)):
        p=SlaterCoulomb(length);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(q,-q));a=evaluate(s,(p,));e,f=oracle(p,r,q,-q);error=max(abs(a.energy/e-1) if e else abs(a.energy),abs(a.forces[1][0]/f-1) if f else abs(a.forces[1][0]))
        if error>5e-13:raise AssertionError(('independent charge product',r,q,length,error))
        records.append(dict(case='extreme-charge-product',distance=r,charge=q,decay_length=length,max_relative_error=error))
    return records


def audits(args):
    records=[]
    for label,r,p,q in (('overlap',0.,model(),.2),('small-core',1e-9,model(),.2),('charge-product',1e-100,SlaterCoulomb(1e-100),1e-200)):
        root=args.out/('audit-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((12.,)*3),types=(1,2),charges=(q,-q));t=table(p);data=root/'molecule.data';write_data(data,t,s)
        thermo,atoms=reference(root,args.lmp,s,{},['dielectric 1'],.0001,0,data_file=data,pre_commands=[f'pair_style coul/slater/cut {p.decay_length} {p.cutoff}']);native=evaluate(s,(t,));e,f=oracle(p,r,q,-q);error=max(abs(native.energy/e-1) if e else abs(native.energy),abs(native.forces[1][0]/f-1) if f else abs(native.forces[1][0]))
        if error>5e-13:raise AssertionError(('source-limit native check',label,error))
        if label=='overlap' and np.all(np.isfinite(atoms[0][:,7:10])):raise AssertionError('expected undefined source overlap')
        if label in ('small-core','charge-product') and atoms[0][1,7]!=0.:raise AssertionError(('expected source lost core force',label,atoms[0][1,7]))
        record=dict(case=label,source_energy=float(thermo[0,1]) if isfinite(thermo[0,1]) else str(thermo[0,1]),source_radial_force=float(atoms[0][1,7]) if isfinite(atoms[0][1,7]) else str(atoms[0][1,7]),native_energy=native.energy,native_radial_force=native.forces[1][0],independent_native_relative_error=error)
        (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in thermo])+'\n');records.append(record)
    return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for mode in ('none','energy_shift','force_shift'):
        p=replace(model(),cutoff_mode=mode)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+mode+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=dt,steps=round(.08/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',mode,drifts,ratios))
        refinement.append(dict(mode=mode,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for length in (.3,1.,2.):
        for dielectric,bath in product((1.,78.),('nve','nvt','npt')):records.append(compare(args,f'lambda-{length}-epsilon-{dielectric}',SlaterCoulomb(length,dielectric=dielectric),bath))
        for r in (.1,.3,.49,.5,.51,1.,2.3,3.,3.5):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2),charges=(.2,-.2));records.append(compare(args,f'lambda-{length}-scan-{r}',SlaterCoulomb(length),s=s))
    for mix,weighted,bath in product(('geometric','arithmetic','sixthpower'),(False,True),('nve','nvt','npt')):records.append(compare(args,'mixed-'+mix+('-weighted' if weighted else ''),model(),bath,mix=mix,weighted=weighted))
    for length in (.3,1.,2.):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,),charges=(.2,));records.append(compare(args,'primitive-'+str(length),SlaterCoulomb(length),s=s,images=True))
    records.append(compare(args,'source-shift-ignored',model(),shift=True));native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

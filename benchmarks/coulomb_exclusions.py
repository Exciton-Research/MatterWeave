"""Complete molecular Coulomb corrections, source neighbor reach and continuation."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform

import numpy as np

from matterweave import CoulombExclusions,Ewald,State,Cell,SpecialBonds,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_coulomb_exclusions import model,system


def compare(args,label,p,bath='static',s=None):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    topology={'bonds':tuple((a,b,1) for a,b in p.special_bonds.bonds)};commands=['bond_style harmonic','bond_coeff 1 0 1','pair_style coul/exclude 3.5','pair_coeff * *',f'dielectric {p.dielectric}'];special='special_bonds lj '+' '.join(map(str,p.special_bonds.lj))+' coul '+' '.join(map(str,p.special_bonds.coul));fixes=[];options={}
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,topology,commands,.0001,steps,fixes=fixes,special=special,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for a,b,w,r,d in product((.2,),(-.2,.2,0.),(0.,.2,.4,1.),(.01,.5,1.,3.5,4.5),(1.,78.)):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(a,b));p=CoulombExclusions(d,SpecialBonds(((0,1),),(0.,)*3,(w,)*3));actual=evaluate(s,(p,))
        with localcontext() as ctx:
            ctx.prec=100;qa,qb,qw,qr,qd=map(Decimal,(a,b,w,r,d));e=(qw-1)*qa*qb/(qd*qr);f=e/qr
        error=max(abs(actual.energy/float(e)-1) if e else abs(actual.energy),abs(actual.forces[1][0]/float(f)-1) if f else abs(actual.forces[1][0]))
        if error>5e-13:raise AssertionError(('independent exclusion',a,b,w,r,d,error))
        records.append(dict(first=a,second=b,weight=w,distance=r,dielectric=d,max_relative_error=error))
    for r,charge in ((1e-200,1e-200),(1e100,1e180)):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(charge,-charge));p=CoulombExclusions(2.,SpecialBonds(((0,1),),(0.,)*3,(0.,)*3));a=evaluate(s,(p,))
        with localcontext() as ctx:ctx.prec=100;q,x=map(Decimal,(charge,r));e=q*q/(2*x);f=e/x
        error=max(abs(a.energy/float(e)-1),abs(a.forces[1][0]/float(f)-1))
        if error>5e-13:raise AssertionError(('extreme exclusion',r,charge,error))
        records.append(dict(case='extreme-charge-product',distance=r,charge=charge,max_relative_error=error))
    return records


def audits(args):
    records=[]
    for label,r,charge in (('neighbor-buffer',3.65,.2),('outside-neighbors',3.85,.2),('tiny-exclusion',1e-200,1e-200)):
        root=args.out/('audit-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((12.,)*3),charges=(charge,-charge));p=CoulombExclusions(1.,SpecialBonds(((0,1),),(0.,)*3,(0.,)*3));commands=['bond_style harmonic','bond_coeff 1 0 1','pair_style coul/exclude 3.5','pair_coeff * *']
        thermo,atoms=reference(root,args.lmp,s,{'bonds':((0,1,1),)},commands,.0001,0,special='special_bonds lj/coul 0 0 0');a=evaluate(s,(p,));record=dict(case=label,distance=r,source_energy=float(thermo[0,1]) if isfinite(thermo[0,1]) else str(thermo[0,1]),source_radial_force=float(atoms[0][1,7]) if isfinite(atoms[0][1,7]) else str(atoms[0][1,7]),native_energy=a.energy,native_radial_force=a.forces[1][0])
        if label=='neighbor-buffer' and max(abs(a.energy-thermo[0,1]),abs(a.forces[1][0]-atoms[0][1,7]))>4e-17:raise AssertionError('source included buffer exclusion')
        if label=='outside-neighbors' and (thermo[0,1]!=0. or atoms[0][1,7]!=0. or not a.energy):raise AssertionError('source outside-neighbor exclusion audit')
        if label=='tiny-exclusion' and np.all(np.isfinite(atoms[0][:,7:10])):raise AssertionError('source tiny exclusion expected nonfinite force')
        (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in thermo])+'\n');records.append(record)
    return records


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)));p=model()
    for label,terms in (('correction',(p,)),('full-ewald',(Ewald(cutoff=3.5,alpha=.5,kmax=3,dielectric=2.),p))):
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=dt,steps=round(.08/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for dielectric,coul,lj,bath in product((1.,2.,78.),((0.,0.,0.),(.2,.4,.6),(1.,1.,1.)),(0.,1.),('nve','nvt','npt')):
        p=CoulombExclusions(dielectric,SpecialBonds(((0,1),(1,2),(2,3)),(lj,)*3,coul));rows.append(compare(args,f'epsilon-{dielectric}-coul-{coul[0]}-lj-{lj}',p,bath))
    for sign,r in product((-1.,1.),(.2,.5,1.1,2.3,3.3)):
        s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),charges=(.2,sign*.2));p=CoulombExclusions(1.,SpecialBonds(((0,1),),(0.,)*3,(0.,)*3));rows.append(compare(args,f'pair-{sign}-{r}',p,s=s))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

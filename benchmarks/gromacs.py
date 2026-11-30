"""GROMACS LJ/Coulomb force switching, cutoff tails, source mixing and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite,nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import GromacsLennardJones,GromacsCoulomb,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_gromacs import models,table,system,write_data,oracle,actual


def compare(args,label,combined=False,mix='geometric',dielectric=1.,qinner=1.2,bath='static',s=None,weighted=False,images=False,coulomb_only=False,shift=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    lj=table(mix,uniform=combined);q=GromacsCoulomb(qinner,3.4,dielectric);special=SpecialBonds(((0,1),(1,2),(2,3)),(.2,.4,.6),(.8,.7,.5)) if weighted else None
    if coulomb_only:lj=GromacsLennardJones.mixture(((1,1,0.,1.,1.6,3.),(2,2,0.,1.,1.6,3.)))
    if weighted:lj=replace(lj,special_bonds=special);q=replace(q,special_bonds=special)
    data=root/'molecule.data';write_data(data,lj,s,combined,special);pre=['pair_style '+(f'lj/gromacs/coul/gromacs 1.6 3 {qinner} 3.4' if combined else 'lj/gromacs 1.6 3')];commands=['pair_modify mix '+mix,f'dielectric {dielectric}'];fixes=[];options={}
    if weighted:pre+=['bond_style harmonic']
    if shift:commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj .2 .4 .6 coul .8 .7 .5' if weighted else 'special_bonds lj/coul 1 1 1');terms=(lj,q) if combined else (lj,)
    if images:terms=tuple(PeriodicImages(p) for p in terms)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>5e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def independent():
    lj,q=models();records=[]
    profiles=(lj,q,replace(q,inner=0.),replace(lj,inner=lj.cutoff),replace(q,inner=q.cutoff),replace(lj,inner=nextafter(lj.cutoff,0.)),replace(q,inner=nextafter(q.cutoff,0.)))
    for p in profiles:
        for r in (.01,.5,1.,p.inner or .1,(p.inner+p.cutoff)/2,2.5,nextafter(p.cutoff,0.),p.cutoff):
            expected=oracle(p,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual(p,r),expected))
            if error>5e-13:raise AssertionError(('independent switched law',p,r,error))
            records.append(dict(model=type(p).__name__,inner=p.inner,cutoff=p.cutoff,distance=r,scaled_error=error))
        if p.inner<p.cutoff:
            r=nextafter(p.cutoff,0.);error=max(abs(a/b-1) for a,b in zip(actual(p,r),oracle(p,r)) if b)
            if error>5e-13:raise AssertionError(('independent last interior float',p,error))
            records.append(dict(case='last-interior-relative',model=type(p).__name__,inner=p.inner,cutoff=p.cutoff,max_relative_error=error))
    for p in (replace(lj,inner=lj.cutoff,cutoff_mode='force_shift'),replace(q,inner=q.cutoff,cutoff_mode='force_shift')):
        r=nextafter(p.cutoff,0.);error=max(abs(a/b-1) for a,b in zip(actual(p,r),oracle(p,r)) if b)
        if error>5e-13:raise AssertionError(('independent sharp force shift tail',error))
        records.append(dict(case='sharp-force-shift-relative',model=type(p).__name__,max_relative_error=error))
    for r,charge,p in ((1e-100,1e-200,q),(nextafter(1e100,0.),1e180,GromacsCoulomb(5e99,1e100))):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(charge,-charge));a=evaluate(s,(p,));e,f=oracle(p,r,charge,-charge);error=max(abs(a.energy/e-1),abs(a.forces[1][0]/f-1))
        if error>5e-13:raise AssertionError(('independent charge product',r,charge,error))
        records.append(dict(case='extreme-charge-product',distance=r,charge=charge,max_relative_error=error))
    return records


def audits(args):
    records=[]
    for label,combined,r,p in (('zero-width',False,1.1,GromacsLennardJones(inner=3.)),('cutoff-tail',True,nextafter(3.4,0.),models()[1])):
        root=args.out/('audit-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((12.,)*3),types=(1,2),charges=(.2,-.2));data=root/'molecule.data'
        lj=GromacsLennardJones.mixture(((1,1,p.epsilon,p.sigma,p.inner,p.cutoff),(2,2,p.epsilon,p.sigma,p.inner,p.cutoff))) if not combined else GromacsLennardJones.mixture(((1,1,0.,1.,1.6,3.),(2,2,0.,1.,1.6,3.)))
        write_data(data,lj,s,combined);pre=['pair_style '+('lj/gromacs/coul/gromacs 1.6 3 1.2 3.4' if combined else 'lj/gromacs 3 3')];thermo,atoms=reference(root,args.lmp,s,{},[],.0001,0,data_file=data,pre_commands=pre);a=evaluate(s,(p,));e,f=oracle(p,r,.2,-.2) if combined else oracle(p,r)
        error=max(abs(a.energy/e-1) if e else abs(a.energy),abs(a.forces[1][0]/f-1) if f else abs(a.forces[1][0]))
        if error>5e-13:raise AssertionError(('source audit native oracle',label,error))
        if not combined and isfinite(thermo[0,1]):raise AssertionError('expected undefined source zero-width energy')
        record=dict(case=label,source_energy=float(thermo[0,1]) if isfinite(thermo[0,1]) else str(thermo[0,1]),source_radial_force=float(atoms[0][1,7]) if isfinite(atoms[0][1,7]) else str(atoms[0][1,7]),native_energy=a.energy,native_radial_force=a.forces[1][0],independent_native_relative_error=error)
        (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in thermo])+'\n');records.append(record)
    return records


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for label,terms in (('lj',(table(),)),('coulomb',(models()[1],)),('combined',(table(uniform=True),models()[1]))):
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for mix,bath in product(('geometric','arithmetic','sixthpower'),('nve','nvt','npt')):rows.append(compare(args,'lj-'+mix,mix=mix,bath=bath))
    for mix,dielectric,inner,bath in product(('geometric','arithmetic','sixthpower'),(1.,78.),(0.,1.2),('nve','nvt','npt')):rows.append(compare(args,f'combined-{mix}-epsilon-{dielectric}-inner-{inner}',True,mix,dielectric,inner,bath))
    for r in (.8,1.,1.5,1.6,2.,2.5,2.9,3.):
        s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2),charges=(.2,-.2));rows.append(compare(args,'scan-'+str(r),s=s))
    for bath in ('nve','nvt','npt'):rows.append(compare(args,'weighted',combined=True,bath=bath,weighted=True))
    for label,combined,coulomb_only in (('lj',False,False),('coulomb',True,True),('combined',True,False)):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,),charges=(.2,));rows.append(compare(args,'primitive-'+label,combined=combined,s=s,images=True,coulomb_only=coulomb_only))
    rows.append(compare(args,'source-shift-ignored',combined=True,shift=True));native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

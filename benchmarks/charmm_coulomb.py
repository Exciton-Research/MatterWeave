"""CHARMM explicit/implicit charge switches, implicit 1-4 audit and continuations."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import hypot,pi
from pathlib import Path
import platform

import numpy as np

from matterweave import (CharmmCoulomb,CharmmDihedrals,CharmmImplicitDihedrals,CharmmLennardJones,
    SpecialBonds,PeriodicImages,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_charmm_coulomb import system,models,decimal_reference
from tests.test_charmm import PAIRS
from tests.test_rebo_images import repeated


BONDS=((0,1),(1,2),(2,3))


def correction(s,kernel,torsion=None):
    total=0.
    if not kernel.implicit:
        for i in range(len(s.ids)):
            for j in range(i+1,len(s.ids)):
                r=hypot(*s.displacement(i,j))
                if r>=kernel.cutoff:continue
                weight=kernel.special_bonds._coul_weights.get((s.ids[i],s.ids[j]),1.) if kernel.special_bonds is not None else 1.
                if not weight or not s.charges[i]*s.charges[j]:continue
                switch=1.
                if r>kernel.inner:
                    a,b=kernel.inner**2,kernel.cutoff**2
                    switch=(b-r*r)**2*(b+2*r*r-3*a)/(b-a)**3
                integral=decimal_reference(r,kernel.inner,kernel.cutoff,kernel.dielectric)[0]
                total+=weight*s.charges[i]*s.charges[j]*(integral-switch/(r*kernel.dielectric))
    if type(torsion) is CharmmImplicitDihedrals:
        index={pid:i for i,pid in enumerate(s.ids)};weights={row[0]:row[-1] for row in torsion.coefficients}
        for first,_,_,last,label in torsion.dihedrals:
            i,j=index[first],index[last];r=hypot(*(a-b for a,b in zip(s.positions[i],s.positions[j])))
            total-=.5*weights[label]*s.charges[i]*s.charges[j]/(torsion.dielectric*r*r)
    return total


def compare(args,implicit,dielectric,bath,*,weighted=False,composite=False,alternate=False):
    name=f'implicit-{implicit}-epsilon-{dielectric}-{bath}'+('-weighted' if weighted else '')+('-composite' if composite else '')+('-alternate' if alternate else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    topology={};terms=();torsion=None
    if composite:
        lj,kernel,torsion=models(implicit,dielectric);terms=(lj,kernel,torsion)
        if alternate:
            lj=replace(lj,inner=1.2,cutoff=3.6);kernel=replace(kernel,inner=.9,cutoff=2.8);terms=(lj,kernel,torsion)
        topology=dict(bonds=[(*row,1) for row in BONDS],dihedrals=[(0,1,2,3,1)])
    else:
        special=SpecialBonds(BONDS,lj=(.2,.4,.6),coul=(.6,.4,.2)) if weighted else None
        kernel=CharmmCoulomb(1.4,3.2,dielectric,implicit,special_bonds=special);terms=(kernel,)
        if weighted:topology=dict(bonds=[(*row,1) for row in BONDS])
        lj=None
    style='lj/charmm/coul/charmm'+('/implicit' if implicit else '')
    ri,rc=(lj.inner,lj.cutoff) if lj is not None else (1.1,3.)
    commands=[f'pair_style {style} {ri} {rc} {kernel.inner} {kernel.cutoff}',f'dielectric {dielectric}','pair_modify mix arithmetic']
    commands+=([f'pair_coeff {i} {j} '+ ' '.join(map(str,values)) for i,j,*values in PAIRS] if composite else ['pair_coeff * * 0 1'])
    if topology:commands+=['bond_style harmonic','bond_coeff 1 0 1']
    if torsion is not None:commands+=['dihedral_style charmm','dihedral_coeff 1 .2 3 180 .75']
    fixes=[];controls={}
    if bath=='nvt':
        controls['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        controls['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    special=kernel.special_bonds;weights='special_bonds lj/coul 1 1 1' if special is None else (
        'special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul)))
    rows,atoms,cells=reference(root,args.lmp,s,topology,commands,.0002,16,fixes=fixes,record_cells=True,independent_thermo=True,charges=True,special=weights)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,
        dt=.0002,steps=16,pressure=True,**controls));errors=np.zeros(7);raw_energy=0.;adjustments=[]
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        snapshot=replace(s,positions=a[:,1:4],charges=a[:,10],cell=cell);adjustment=correction(snapshot,kernel,torsion)
        adjustments.append(adjustment);raw_energy=max(raw_energy,abs(f.potential_energy-row[1]))
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]-adjustment),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,max_raw_energy_difference=raw_energy,independent_energy_corrections=adjustments,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def static_controls(args):
    records=[]
    for implicit in (False,True):
        for inner in (0.,1.4):
            p=CharmmCoulomb(inner,3.2,2.3,implicit)
            for index,r in enumerate((.8,1.4-1e-8,1.4,1.4+1e-8,2.4,3.2-1e-8,3.2)):
                name=f'edge-implicit-{implicit}-inner-{inner}-{index}';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
                s=State((0,1),(1.,)*2,((1.,2.,3.),(1.+r,2.,3.)),((0.,)*3,)*2,Cell((12.,)*3),charges=(.7,-.4))
                style='lj/charmm/coul/charmm'+('/implicit' if implicit else '')
                rows,atoms=reference(root,args.lmp,s,{},[f'pair_style {style} 1 3 {inner} 3.2','pair_coeff * * 0 1','dielectric 2.3'],.0002,0)
                a=evaluate(s,(p,),virial=True);adjustment=correction(s,p)
                errors=dict(energy=abs(a.energy-rows[0,1]-adjustment),force=float(np.max(abs(np.asarray(a.forces)-atoms[0][:,7:10]))))
                if max(errors.values())>3e-12:raise AssertionError((name,errors))
                records.append(dict(case=name,radius=r,frames=1,native_energy=a.energy,source_energy=float(rows[0,1]),independent_energy_correction=adjustment,max_errors=errors))
        p=CharmmCoulomb(1.4,3.2,2.3,implicit);name=f'images-implicit-{implicit}';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((2.1,)*3),charges=(.7,));big=repeated(s,(4,)*3)
        style='lj/charmm/coul/charmm'+('/implicit' if implicit else '')
        rows,atoms=reference(root,args.lmp,big,{},[f'pair_style {style} 1 3 1.4 3.2','pair_coeff * * 0 1','dielectric 2.3'],.0002,0)
        actual=evaluate(s,(PeriodicImages(p),),virial=True);adjustment=correction(big,p)/64
        errors=dict(energy=abs(actual.energy-rows[0,1]/64-adjustment),force=float(np.max(abs(atoms[0][:,7:10].mean(axis=0)))),
            pressure=max(abs(v/s.cell.volume-w) for v,w in zip(actual.virial,rows[0,5:11])))
        if actual.forces!=((0.,)*3,) or max(errors.values())>3e-12:raise AssertionError((name,errors))
        records.append(dict(case=name,frames=1,source_particles=64,independent_energy_correction=adjustment,max_errors=errors))
    return records


def independent():
    records=[]
    for implicit,inner in product((False,True),(0.,.1,1.4,3.1999999)):
        p=CharmmCoulomb(inner,3.2,2.3,implicit)
        for r in (max(.01,.8*inner),max(.01,inner),inner+.25*(3.2-inner),inner+.8*(3.2-inner),3.2):
            expected=decimal_reference(r,inner,3.2,2.3,implicit);actual=p.radial(r)
            error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>2e-11:raise AssertionError(('80-digit CHARMM charge law',inner,implicit,r,error))
            records.append(dict(implicit=implicit,inner=inner,radius=r,max_scaled_error=error))
    return records


def force_audits(args):
    from tests.test_charmm import state as quartet
    records=[]
    for implicit14 in (False,True):
        name='implicit-14-energy' if implicit14 else 'explicit-switch-energy';root=args.out/('audit-'+name)
        if implicit14:
            s=quartet();p=CharmmImplicitDihedrals(((0,1,2,3,1),),((1,0.,1,0.,.75),),dielectric=2.3)
            topology=dict(bonds=[(*row,1) for row in BONDS],dihedrals=[(0,1,2,3,1)])
            commands=['pair_style lj/charmm/coul/charmm/implicit 1 3 1.4 3.2','pair_coeff * * 0 1',
                'dielectric 2.3','bond_style harmonic','bond_coeff 1 0 1','dihedral_style charmm','dihedral_coeff 1 0 1 0 .75']
            special='special_bonds lj/coul 0 0 0';particle,axis=3,0
        else:
            s=State((0,1),(1.,)*2,((1.,2.,3.),(3.4,2.,3.)),((0.,)*3,)*2,Cell((12.,)*3),charges=(.7,-.4))
            p=CharmmCoulomb(1.4,3.2,2.3);topology={};commands=['pair_style lj/charmm/coul/charmm 1 3 1.4 3.2',
                'pair_coeff * * 0 1','dielectric 2.3'];special='special_bonds lj/coul 1 1 1';particle,axis=1,0
        results=[];native=[];force=None
        for label,sign in (('center',0),('minus',-1),('plus',1)):
            folder=root/label;folder.mkdir(parents=True,exist_ok=True);x=[list(row) for row in s.positions];x[particle][axis]+=sign*1e-5
            shifted=replace(s,positions=x);rows,atoms=reference(folder,args.lmp,shifted,topology,commands,.0002,0,special=special)
            results.append(float(rows[0,1]));actual=evaluate(shifted,(p,),virial=True);native.append(actual.energy)
            if not sign:force=float(atoms[0][particle,7+axis]);native_force=actual.forces[particle][axis]
        source_gradient=-(results[2]-results[1])/2e-5;native_gradient=-(native[2]-native[1])/2e-5
        if abs(force-native_force)>3e-13 or abs(native_gradient-native_force)>1e-8 or abs(source_gradient-force)<1e-3:
            raise AssertionError(('CHARMM charge source energy derivative audit',name,force,native_force,source_gradient,native_gradient))
        if implicit14 and abs(source_gradient/2-force)>1e-8:raise AssertionError('implicit CHARMM 1-4 source force is not half its energy derivative')
        records.append(dict(case=name,source_force=force,native_force=native_force,negative_source_energy_derivative=source_gradient,
            negative_native_energy_derivative=native_gradient,source_energy=results[0],native_energy=native[0],
            source_derivative_error=abs(source_gradient-force),native_derivative_error=abs(native_gradient-native_force)))
    return records


def native_controls(args):
    from tests.test_charge_sites import system as water_state,model as water_model,BONDS as water_bonds
    records=[];refinement={};s=system()
    for implicit in (False,True):
        terms=models(implicit);label=f'implicit-{implicit}'
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6)),
                ('body',dict(semiaxes=((.2,.3,.4),)*6,angular_momenta=((.01,.02,.03),)*6))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,
                    dt=.0002,steps=8,pressure=True,**params,**control));case=f'{label}-ensemble-{geometry}-{bath}'
                continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        w=water_state();p=water_model(CharmmCoulomb(2.,4.5,implicit=implicit,special_bonds=SpecialBonds(water_bonds,lj=(0.,)*3,coul=(0.,)*3)))
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(w.positions,w.velocities,w.cell,masses=w.masses,types=w.types,charges=w.charges,potentials=(p,),
                dt=.0002,steps=8,pressure=True,**control));case=f'{label}-tip4p-{bath}'
            continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.001,.0005,.00025):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=dt,steps=round(.02/dt)))
            energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('CHARMM charges NVE refinement',implicit,drifts,ratios))
        refinement[label]=dict(max_energy_drifts=drifts,ratios=ratios)
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for implicit,dielectric,weighted,bath in product((False,True),(.7,2.3),(False,True),('nve','nvt','npt')):
        rows.append(compare(args,implicit,dielectric,bath,weighted=weighted))
    for implicit,alternate,bath in product((False,True),(False,True),('nve','nvt','npt')):
        rows.append(compare(args,implicit,2.3,bath,composite=True,alternate=alternate))
    rows.extend(static_controls(args));native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        native_ensembles=native,refinement=refinement,independent=independent(),source_force_audits=force_audits(args),
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

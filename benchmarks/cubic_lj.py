"""Cubic LJ type mixing, splice/cutoff limits, trajectories and exact restart."""

import argparse
from dataclasses import replace
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import (CubicLennardJones,CubicLennardJonesMixture,PeriodicImages,SpecialBonds,State,Cell,
    NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_cubic_lj import model,write_data,decimal_reference
from tests.test_mie import system
from tests.test_rebo_images import repeated


def compare(args,rule,override,bath,uniform=False,crossing=False):
    name=f'{rule}-override-{override}-{bath}'+('-uniform' if uniform else '')+('-crossing' if crossing else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system();p=model(rule,override=override)
    if uniform or crossing:
        p=CubicLennardJones(.4,.9)
    special=None if uniform or crossing else SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
    commands=['pair_style lj/cubic',f'pair_modify mix {rule}']
    data=None
    if uniform or crossing:commands+=['pair_coeff * * .4 .9']
    else:
        p=replace(p,special_bonds=special);data=root/'coefficients.data';write_data(data,p,diagonal=not override)
        data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
            '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        commands=['pair_modify mix '+rule,'bond_style harmonic','bond_coeff 1 0 1']
    if crossing:s=State((0,1),(1.,)*2,((2.,3.,3.),(2.+p.cutoff-.001,3.,3.)),((-.2,0.,0.),(.2,0.,0.)),Cell((10.,)*3))
    controls={};fixes=[]
    if bath=='nvt':
        controls['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        controls['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0005,16,data_file=data,
        pre_commands=('pair_style lj/cubic',) if data is not None else (),fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6 coul 1 1 1' if special is not None else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0005,steps=16,pressure=True,**controls))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def static_controls(args):
    p=CubicLennardJones(.4,.9);records=[]
    for index,r in enumerate((.8,p.splice-1e-8,p.splice,p.splice+1e-8,(p.splice+p.cutoff)/2,p.cutoff-1e-8,nextafter(p.cutoff,0.),p.cutoff,p.cutoff+1e-8)):
        root=args.out/f'edge-{index}';root.mkdir(parents=True,exist_ok=True)
        s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3))
        rows,atoms=reference(root,args.lmp,s,{},['pair_style lj/cubic','pair_coeff * * .4 .9'],.0005,0)
        a=evaluate(s,(p,),virial=True);errors=dict(energy=abs(a.energy-rows[0,1]),force=float(np.max(abs(np.asarray(a.forces)-atoms[0][:,7:10]))))
        if max(errors.values())>3e-13:raise AssertionError(('cubic edge',r,errors))
        records.append(dict(case=f'edge-{index}',radius=r,native_energy=a.energy,source_energy=float(rows[0,1]),
            native_force=a.forces[1][0],source_force=float(atoms[0][1,7]),frames=1,max_errors=errors))
    for typed in (False,True):
        name='images-typed' if typed else 'images-self';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        s=(State((0,1),(1.,2.),((.1,.2,.3),(1.2,.4,.5)),((0.,)*3,)*2,Cell((2.5,)*3),types=(1,2)) if typed else
            State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.1,)*3)))
        p=model('sixthpower') if typed else CubicLennardJones(.4,1.)
        commands=['pair_style lj/cubic','pair_modify mix sixthpower','pair_coeff 1 1 .4 .9','pair_coeff 2 2 .7 1.1'] if typed else [
            'pair_style lj/cubic','pair_coeff * * .4 1.']
        big=repeated(s,(4,)*3);rows,atoms=reference(root,args.lmp,big,{},commands,.0005,0)
        a=evaluate(s,(PeriodicImages(p),),virial=True);force=atoms[0][:,7:10].reshape(64,len(s.ids),3).mean(axis=0)
        errors=dict(energy=abs(a.energy-rows[0,1]/64),force=float(np.max(abs(np.asarray(a.forces)-force))),
            pressure=max(abs(v/s.cell.volume-w) for v,w in zip(a.virial,rows[0,5:11])))
        if max(errors.values())>3e-12:raise AssertionError((name,errors))
        records.append(dict(case=name,source_particles=len(big.ids),frames=1,max_errors=errors))
    return records


def independent():
    records=[]
    for epsilon,sigma in ((.4,.9),(1.,1.),(.7,1.1)):
        p=CubicLennardJones(epsilon,sigma)
        for r in (.8*sigma,sigma,1.1*sigma,p.splice,p.splice+1e-8,(p.splice+p.cutoff)/2,p.cutoff-1e-8,nextafter(p.cutoff,0.)):
            actual=p.radial(r);expected=decimal_reference(p,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>3e-14:raise AssertionError(('Decimal cubic LJ',r,error))
            records.append(dict(radius=r,epsilon=epsilon,sigma=sigma,max_scaled_error=error))
    return records


def native_controls(args):
    s=system();p=model('sixthpower',override=True);records=[]
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),
            ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                dt=.0005,steps=8,pressure=True,**params,**control));case=f'ensemble-{geometry}-{bath}'
            continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
    drifts=[]
    for dt in (.004,.002,.001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
        energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('cubic LJ NVE refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for rule in ('geometric','arithmetic','sixthpower'):
        for override in (False,True):
            for bath in ('nve','nvt','npt'):rows.append(compare(args,rule,override,bath))
    for bath in ('nve','nvt','npt'):rows.append(compare(args,'geometric',False,bath,uniform=True))
    rows.append(compare(args,'geometric',False,'nve',crossing=True));rows.extend(static_controls(args))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        native_ensembles=native,refinement=refinement,independent=independent(),
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

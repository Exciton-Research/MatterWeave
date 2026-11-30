"""Radius-driven LJ source controls, endpoint offsets and growing-radius phases."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (SphereExpandedLennardJones,SphereExpandedLennardJonesMixture,PeriodicImages,
    State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_sphere_expanded_lj import model,write_data
from tests.test_particle_expressions import system


def offset_bias(s,p):
    total=0.
    for i in range(len(s.ids)):
        for j in range(i+1,len(s.ids)):
            child=p._parameters[s.types[i],s.types[j]] if hasattr(p,'_parameters') else p._core
            r=sum(v*v for v in s.displacement(i,j))**.5;shift=s.radii[i]+s.radii[j]
            if r>=child.core_cutoff+shift:continue
            def lj(h):
                x=child.sigma/h;return 4*child.epsilon*(x**12-x**6)
            total+=lj(child.core_cutoff+shift)-lj(child.core_cutoff)
    return total


def compare(args,rule,mode,override,bath,uniform=False,crossing=False,tilted=False):
    name=f'{rule}-{mode}-override-{override}-{bath}'+('-uniform' if uniform else '')
    if crossing:name+='-crossing'
    if tilted:name+='-tilted'
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    if tilted:s=replace(s,cell=Cell((10.,)*3,(.4,-.3,.2)))
    table=model(rule,mode,override);p=table
    if uniform:
        p=SphereExpandedLennardJones(.4,.4,1.8,cutoff_mode=mode)
        table=SphereExpandedLennardJonesMixture(((1,1,.4,.4,1.8),(1,2,.4,.4,1.8),(2,2,.4,.4,1.8)),mix=rule,cutoff_mode=mode)
    if crossing:
        s=State((0,1),(1.,)*2,((1.,2.,3.),(3.299,2.,3.)),((-.1,0.,0.),(.1,0.,0.)),Cell((10.,)*3),radii=(.2,.3))
        p=SphereExpandedLennardJones(.4,.4,1.8,cutoff_mode=mode)
        table=SphereExpandedLennardJonesMixture(((1,1,.4,.4,1.8),),cutoff_mode=mode)
    data=root/'spheres.data';write_data(data,table,s,diagonal=not override and not uniform)
    options,fixes={},['unfix integrate','uncompute full','compute full all temp/sphere','compute_modify full extra/dof 0',
        'fix integrate all nve/sphere']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes+=['unfix integrate','fix bath all nvt/sphere temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes+=['unfix integrate','fix bath all npt/sphere temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=(.001,16) if crossing else (.0005,12)
    rows,atoms,cells=reference(root,args.lmp,s,{},[f'pair_modify mix {rule} shift '+('yes' if mode=='energy_shift' else 'no')],dt,steps,
        data_file=data,pre_commands=('pair_style lj/expand/sphere 2.2',),fixes=fixes,record_cells=True,
        independent_thermo=True,atom_style='sphere')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
        angular_velocities=s.angular_velocities,potentials=(p,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);raw_energy=0.;biases=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        source=replace(s,positions=a[:,1:4],velocities=a[:,4:7],cell=cell)
        bias=offset_bias(source,p) if mode=='energy_shift' else 0.;biases.append(bias)
        raw_energy=max(raw_energy,abs(f.potential_energy-t[1]));current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-(t[1]+bias)),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    if crossing and not (frames[0].potential_energy!=0. and frames[-1].potential_energy==0.):raise AssertionError('sphere-expanded LJ crossing absent')
    continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,raw_energy_max_error=raw_energy,source_energy_corrections=biases,
        max_errors=dict(zip(('position','velocity','force','corrected_energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    x=[tuple(v+2*d for v,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,x,((0.,)*3,)*64,Cell((8.,)*3),radii=(.3,)*64)
    table=SphereExpandedLennardJonesMixture(((1,1,.4,.5,1.9),));data=root/'spheres.data';write_data(data,table,s)
    rows,atoms=reference(root,args.lmp,s,{},[],.0005,0,data_file=data,pre_commands=('pair_style lj/expand/sphere 1.9',),atom_style='sphere')
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),radii=(.3,))
    actual=evaluate(one,(PeriodicImages(SphereExpandedLennardJones(.4,.5,1.9)),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('sphere-expanded primitive images',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors);print(json.dumps(result),flush=True);return result


def native_runs(args):
    s=system();records=[];refinement=[]
    for name,p in (('uniform',SphereExpandedLennardJones(.4,.4,2.,cutoff_mode='force_shift')),('typed',model(mode='force_shift'))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
                angular_velocities=((.1,.2,.3),)*4,potentials=(p,),dt=.0005,steps=8,pressure=True,**control))
            case=f'ensemble-{name}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
                potentials=(p,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-energies[0]) for v in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('sphere-expanded LJ refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    from tests.test_mdr import pair,model as contact_model
    s=pair();s=replace(s,ids=(0,1,2),masses=(*s.masses,1.),types=(1,1,2),charges=(0.,)*3,
        positions=(*s.positions,(4.5,2.4,2.)),velocities=(*s.velocities,(0.,)*3),radii=(*s.radii,.2),
        angular_velocities=(*s.angular_velocities,(.1,.2,.3)))
    p=SphereExpandedLennardJonesMixture(((1,1,0.,.2,3.),(2,2,0.,.2,3.),(1,2,.001,.2,3.)))
    for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
            ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81,omega=True)))):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
            angular_velocities=s.angular_velocities,potentials=(contact_model(),p),dt=.0001,steps=100,pressure=True,**control))
        if not frames[-1].radii[0]>frames[0].radii[0]:raise AssertionError('sphere-expanded LJ plastic radius did not grow')
        case='plastic-'+bath;continuation(args.out/(case+'.npz'),frames)
        records.append(dict(case=case,exact_restart=True,initial_radii=frames[0].radii.tolist(),final_radii=frames[-1].radii.tolist()))
    return records,refinement


def independent():
    rows=[]
    for radii,mode in product(((.1,.2),(.2,.3),(.35,.4)),('none','energy_shift','force_shift')):
        p=SphereExpandedLennardJones(.4,.4,1.9,cutoff_mode=mode);a,b=.8+sum(radii),1.8+sum(radii);n=8192;step=(b-a)/n
        def force(r):
            h=r-sum(radii);x=.4/h;value=9.6/h*(2*x**12-x**6)
            if mode=='force_shift':
                x=.4/1.9;value-=9.6/1.9*(2*x**12-x**6)
            return value
        work=step/3*sum((1 if i in (0,n) else 4 if i%2 else 2)*force(a+i*step) for i in range(n+1))
        energies=[]
        for r in (a,b):
            s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,radii=radii);energies.append(evaluate(s,(p,)).energy)
        error=abs(energies[0]-energies[1]-work)
        if error>2e-14:raise AssertionError(('sphere-expanded LJ independent work',radii,mode,error))
        rows.append(dict(radii=radii,mode=mode,energy_difference=energies[0]-energies[1],integrated_force=work,max_error=error))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,rule,mode,override,bath) for rule,mode,override,bath in
        product(('geometric','arithmetic','sixthpower'),('none','energy_shift'),(False,True),('nve','nvt','npt'))]
    rows += [compare(args,'geometric',mode,False,bath,uniform=True) for mode,bath in product(('none','energy_shift'),('nve','nvt','npt'))]
    rows += [compare(args,'geometric','energy_shift',False,bath,uniform=True,crossing=True) for bath in ('nve','nvt','npt')]
    rows.append(compare(args,'arithmetic','energy_shift',True,'nve',tilted=True));rows.append(images(args))
    ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

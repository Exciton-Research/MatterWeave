"""Live particle charge/radius formulas against source and analytic pair work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp
from pathlib import Path
import platform

import numpy as np

from matterweave import (ChargeExpressionPair,SphereExpressionPair,RadialMixture,SpecialBonds,PeriodicImages,
    State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference
from tests.test_particle_expressions import system,models,mixed,table,write_data


def continuation(path,frames):
    mid=(len(frames)-1)//2;save_checkpoint(path,frames[mid])
    actual=list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(actual)!=len(frames)-mid:raise AssertionError('particle expression continuation length')
    for a,b in zip(actual,frames[mid:]):
        for name in ('positions','velocities','forces','charges','radii','quaternions','angular_momenta','angular_velocities','torques'):
            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if (a.contact_history!=b.contact_history or a.potential_energy!=b.potential_energy or a.extended_energy!=b.extended_energy or
                a.pressure_tensor!=b.pressure_tensor or a.settings.cell!=b.settings.cell):
            raise AssertionError('particle expression continuation energy or cell')


def compare(args,kind,typed,weighted,dielectric,bath,tilted=False):
    name=f'{kind}-typed-{typed}-weighted-{weighted}-epsilon-{dielectric}-{bath}'+('-tilted' if tilted else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    if tilted:s=replace(s,cell=Cell((10.,)*3,(.4,-.3,.2)))
    child=models()[kind=='sphere']
    if kind=='charge':child=replace(child,dielectric=dielectric)
    p=table(kind) if typed else RadialMixture(((1,1,child),(1,2,child),(2,2,child)))
    if typed and kind=='charge':p=RadialMixture(tuple((a,b,replace(c,dielectric=dielectric)) for a,b,c in p.pairs))
    data=root/'particles.data';write_data(data,kind,p,s,compact=True)
    commands=[f'dielectric {dielectric}'] if kind=='charge' else []
    if weighted:
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.8,.7,.5));p=replace(p,special_bonds=special)
        data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
            '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        commands+=['bond_style harmonic','bond_coeff 1 0 1']
    options,fixes={},[];suffix='/sphere' if kind=='sphere' else ''
    if kind=='sphere':
        fixes=['unfix integrate','uncompute full','compute full all temp/sphere','compute_modify full extra/dof 0',
            'fix integrate all nve/sphere']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes+=['unfix integrate',f'fix bath all nvt{suffix} temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes+=['unfix integrate',f'fix bath all npt{suffix} temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=.0005,16;style='lepton/coul' if kind=='charge' else 'lepton/sphere'
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,dt,steps,data_file=data,pre_commands=(f'pair_style {style} 3.2',),
        fixes=fixes,record_cells=True,independent_thermo=True,atom_style='full' if kind=='charge' else 'sphere',
        special='special_bonds lj .2 .4 .6 coul .8 .7 .5' if weighted else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities) if kind=='sphere' else {}
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=(p,),dt=dt,steps=steps,pressure=True,**geometry,**options))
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


def images(args,kind):
    root=args.out/(kind+'-primitive-images');root.mkdir(parents=True,exist_ok=True)
    positions=[tuple(x+2*d for x,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,positions,((0.,)*3,)*64,Cell((8.,)*3),charges=(.4,)*64,radii=(.3,)*64,types=(1,)*64)
    child=ChargeExpressionPair('qi*qj*exp(-r)/r',2.8) if kind=='charge' else SphereExpressionPair('.4*(r-radi-radj)^2',2.8)
    p=RadialMixture(((1,1,child),));data=root/'particles.data';write_data(data,kind,p,s,compact=True)
    style='lepton/coul' if kind=='charge' else 'lepton/sphere'
    rows,atoms=reference(root,args.lmp,s,{},[],.0005,0,data_file=data,pre_commands=(f'pair_style {style} 2.8',),
        atom_style='full' if kind=='charge' else 'sphere')
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),charges=(.4,),radii=(.3,))
    actual=evaluate(one,(PeriodicImages(child),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('particle expression primitive source',kind,errors))
    result=dict(case=kind+'-primitive-images',frames=1,source_particles=64,max_errors=errors)
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for kind,mode,r,dielectric in product(('charge','sphere'),('none','energy_shift','force_shift'),(.7,1.2,2.4),(1.,2.)):
        child=replace(models()[kind=='sphere'],cutoff_mode=mode)
        if kind=='charge':child=replace(child,dielectric=dielectric)
        def law(distance):
            if kind=='charge':
                value=.7*(-.4)/dielectric*exp(-.4*distance)/distance;other=.3*exp(-distance)
                return value+other,value*(.4+1/distance)+other
            delta=distance-.2-.35
            return .4*delta*delta+.1*.2*.35/distance,-.8*delta+.1*.2*.35/distance**2
        s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,charges=(.7,-.4),radii=(.2,.35))
        energy,force=law(r)
        if mode!='none':
            edge,edge_force=law(child.cutoff);energy-=edge
            if mode=='force_shift':energy+=(r-child.cutoff)*edge_force;force-=edge_force
        result=evaluate(s,(child,));error=max(abs(result.energy-energy),abs(result.forces[0][0]-force))
        if error>3e-15:raise AssertionError(('independent particle expression',kind,mode,error))
        records.append(dict(model=kind,mode=mode,distance=r,dielectric=dielectric,energy=energy,force=force,max_error=error))
    return records


def native_runs(args):
    s=system();records=[];refinement=[]
    for name,p in (('charge',replace(models()[0],cutoff_mode='force_shift')),
            ('sphere',replace(models()[1],cutoff_mode='force_shift')),('mixed',mixed('force_shift'))):
        geometries=(('sphere',dict(radii=s.radii)),)
        if name=='charge':geometries+=(('point',{}),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)))
        for geometry,params in geometries:
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=(p,),dt=.0005,steps=8,pressure=True,**params,**control))
                case=f'ensemble-{name}-{geometry}-{bath}';continuation(args.out/(case+'.npz'),frames)
                records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,
                potentials=(p,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('particle expression refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,'charge',typed,weighted,epsilon,bath)
        for typed,weighted,epsilon,bath in product((False,True),(False,True),(1.,2.),('nve','nvt','npt'))]
    rows += [compare(args,'sphere',typed,False,1.,bath) for typed,bath in product((False,True),('nve','nvt','npt'))]
    rows += [compare(args,kind,True,False,2. if kind=='charge' else 1.,'nve',True) for kind in ('charge','sphere')]
    rows += [images(args,kind) for kind in ('charge','sphere')];ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Gaussian wells/barriers: source mixing, signed parameters, occupancy and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (GaussianPair,GaussianBarrier,GaussianMixture,SpecialBonds,PeriodicImages,State,Cell,
    NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_gaussian_pairs import mixture,write_data
from tests.test_mie import system


def compare(args,method,rule,mode,override,bath,uniform=False):
    name=f'{method}-{rule}-{mode}-override-{override}-{bath}'+('-uniform' if uniform else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    table=mixture(method,rule,mode,override)
    if uniform:
        row=(.4,.8,3.2) if method=='well' else (.4,1.1,.5,3.2)
        table=GaussianMixture(((1,1,*row),(2,2,*row)),method=method,mix=rule,cutoff_mode=mode)
    p=table._table.pairs[0][2] if uniform else table
    special=None if uniform else SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
    if special is not None:p=replace(p,special_bonds=special)
    data=root/'gaussian.data';write_data(data,table,diagonal=not override)
    style='gauss' if method=='well' else 'gauss/cut'
    commands=[f'pair_modify mix {rule} shift '+('yes' if mode=='energy_shift' else 'no')]
    if special is not None:
        data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
            '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        commands+=['bond_style harmonic','bond_coeff 1 0 1']
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0005,16,data_file=data,pre_commands=(f'pair_style {style} 3.2',),
        fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6 coul 1 1 1' if special is not None else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
        dt=.0005,steps=16,pressure=True,**options));errors=np.zeros(7)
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
    records=[];s=system()
    cases=(('zero-decay',GaussianPair(.4,0.,3.2),'gauss','.4 0'),
        ('negative-decay',GaussianPair(.4,-.2,3.2),'gauss','.4 -.2'),
        ('negative-center',GaussianBarrier(.4,-.3,.7,3.2),'gauss/cut','.4 -.3 .7'),
        ('negative-integral',GaussianBarrier(-.4,1.2,.6,3.2),'gauss/cut','-.4 1.2 .6'))
    for name,p,style,coefficients in cases:
        root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        rows,atoms=reference(root,args.lmp,s,{},[f'pair_style {style} 3.2','pair_coeff * * '+coefficients],.0005,0)
        actual=evaluate(s,(p,),virial=True);errors=dict(energy=abs(actual.energy-rows[0,1]),
            force=float(np.max(abs(np.asarray(actual.forces)-atoms[0][:,7:10]))),
            pressure=max(abs(v/1000.-q) for v,q in zip(actual.virial,rows[0,5:11]-
                np.array([sum(m*v[a]*v[b] for m,v in zip(s.masses,s.velocities))/1000.
                    for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]))))
        if max(errors.values())>3e-13:raise AssertionError(('signed Gaussian',name,errors))
        result=dict(case=name,frames=1,max_errors=errors);print(json.dumps(result),flush=True);records.append(result)
    root=args.out/'occupancy';root.mkdir(parents=True,exist_ok=True);p=GaussianPair(.4,.1,3.2)
    rows,atoms=reference(root,args.lmp,s,{},['pair_style gauss 3.2','pair_coeff * * .4 .1','compute sites all pair gauss'],.0005,0,
        post_commands=('print "$(c_sites[1]:%.17g)" file occupancy.txt',))
    source=float((root/'occupancy.txt').read_text().strip());native=p.occupancy(s)
    if native!=source:raise AssertionError(('Gaussian occupancy',native,source))
    result=dict(case='occupancy',frames=1,native_count=native,source_count=source);print(json.dumps(result),flush=True);records.append(result)
    return records


def images(args,method):
    root=args.out/(method+'-primitive-images');root.mkdir(parents=True,exist_ok=True)
    x=[tuple(v+2*d for v,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,x,((0.,)*3,)*64,Cell((8.,)*3))
    p=GaussianPair(.4,.8,2.8) if method=='well' else GaussianBarrier(.4,1.1,.5,2.8)
    style='gauss' if method=='well' else 'gauss/cut';coeff='.4 .8' if method=='well' else '.4 1.1 .5'
    rows,atoms=reference(root,args.lmp,s,{},[f'pair_style {style} 2.8','pair_coeff * * '+coeff],.0005,0)
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3));actual=evaluate(one,(PeriodicImages(p),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('Gaussian primitive images',method,errors))
    result=dict(case=method+'-primitive-images',frames=1,source_particles=64,max_errors=errors)
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for method,mode,r in product(('well','barrier'),('none','energy_shift','force_shift'),(.0,.4,1.2,2.4)):
        p=GaussianPair(-.4,.8,2.8,cutoff_mode=mode) if method=='well' else GaussianBarrier(-.4,1.,.5,2.8,cutoff_mode=mode)
        def law(r):
            if method=='well':value=.4*exp(-.8*r*r);return value,1.6*r*value
            value=-.4/sqrt(2*pi)/.5*exp(-.5*((r-1.)/.5)**2);return value,(r-1.)/.25*value
        energy,force=law(r);actual_energy,actual_force=p.radial(r)
        if mode!='none':
            edge,edge_force=p.radial(p.cutoff);e,f=law(p.cutoff);energy-=e;actual_energy-=edge
            if mode=='force_shift':energy+=(r-p.cutoff)*f;force-=f;actual_energy+=(r-p.cutoff)*edge_force;actual_force-=edge_force
        error=max(abs(energy-actual_energy),abs(force-actual_force))
        if error>2e-15:raise AssertionError(('independent Gaussian',method,mode,r,error))
        records.append(dict(method=method,mode=mode,radius=r,energy=energy,force=force,max_error=error))
    return records


def native_runs(args):
    s=system();records=[];refinement=[]
    for method in ('well','barrier'):
        p=mixture(method,mode='force_shift')
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{method}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.16/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('Gaussian refinement',method,drifts,ratios))
        refinement.append(dict(model=method,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,method,rule,mode,override,bath) for method,rule,mode,override,bath in
        product(('well','barrier'),('geometric','arithmetic','sixthpower'),('none','energy_shift'),(False,True),('nve','nvt','npt'))]
    rows += [compare(args,method,'geometric',mode,False,bath,True) for method,mode,bath in
        product(('well','barrier'),('none','energy_shift'),('nve','nvt','npt'))]
    rows += [images(args,method) for method in ('well','barrier')];rows+=static_controls(args)
    ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

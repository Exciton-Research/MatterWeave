"""Custom radial pair source controls, typed tables, images and continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,exp,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (ExpressionPair,RadialMixture,SpecialBonds,PeriodicImages,State,Cell,
    NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_pair_expression import model,write_data
from tests.test_mie import system


def compare(args,typed,mode,weighted,bath):
    name=f'{typed}-{mode}-weighted-{weighted}-{bath}';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system();child=ExpressionPair('.4*exp(-r)',2.8,cutoff_mode=mode)
    table=model(mode) if typed else RadialMixture(((1,1,child),(1,2,child),(2,2,child)))
    special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6)) if weighted else None
    p=replace(table,special_bonds=special) if typed else replace(child,special_bonds=special)
    data=root/'molecule.data';write_data(data,table,s,compact=True)
    commands=['pair_modify shift '+('yes' if mode=='energy_shift' else 'no')]
    if weighted:
        text=data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')
        data.write_text(text+'\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        commands+=['bond_style harmonic','bond_coeff 1 0 1']
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=.0005,16
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,dt,steps,data_file=data,
        pre_commands=('pair_style lepton 3.2',),fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6' if weighted else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=steps,pressure=True,**options))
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


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    positions=[tuple(x+2*d for x,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,positions,((0.,)*3,)*64,Cell((8.,)*3))
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style lepton 2.8','pair_coeff * * ".4*exp(-r)"'],.0005,0,record_cells=True)
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
    actual=evaluate(one,(PeriodicImages(ExpressionPair('.4*exp(-r)',2.8)),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('pair expression primitive source',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors)
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for mode in ('none','energy_shift','force_shift'):
        p=model(mode)
        for a,b,child in p.pairs:
            def law(r):
                if (a,b)==(1,1):
                    t=exp(-1.5*(r-1.1));return .4*(t*t-2*t),1.2*t*(t-1)
                if a!=b:
                    v=.3*exp(-.8*r)/r;return v,v*(.8+1/r)
                return .2*(1+cos(pi*r/3)),.2*pi/3*sin(pi*r/3)
            for r in (.7,1.1,2.4):
                s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2);expected,force=law(r)
                if mode!='none':
                    edge,edge_force=law(child.cutoff);expected-=edge
                    if mode=='force_shift':expected+=(r-child.cutoff)*edge_force;force-=edge_force
                actual=evaluate(s,(child,));error=max(abs(actual.energy-expected),abs(actual.forces[0][0]-force))
                if error>1e-14:raise AssertionError(('independent pair expression',a,b,r,mode,error))
                records.append(dict(pair=(a,b),radius=r,mode=mode,energy=expected,force=force,max_error=error))
    return records


def native_runs(args):
    s=system();records=[];refinement=[]
    for name,p in (('uniform',ExpressionPair('.4*exp(-r)',3.2,cutoff_mode='force_shift')),('typed',model('force_shift'))):
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{name}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('pair expression refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,typed,mode,weighted,bath) for typed,mode,weighted,bath in
        product((False,True),('none','energy_shift'),(False,True),('nve','nvt','npt'))]
    rows.append(images(args));ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=len(rows)-1+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

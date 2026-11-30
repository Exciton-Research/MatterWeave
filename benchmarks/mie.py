"""Mie source mixing, typed imports, independent powers and continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (Mie,MieMixture,PeriodicImages,State,Cell,SpecialBonds,
    NoseHoover,IsotropicNPT,Langevin,evaluate,read_lammps_data)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference,write_data
from benchmarks.charge_dynamics import continuation
from tests.test_mie import system,COEFFICIENTS,decimal_reference


def compare(args,mix,mode,bath,explicit=False):
    name='-'.join((mix,mode,bath,'explicit' if explicit else 'mixed'));root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system();edges=((0,1),(1,2),(2,3));weights=(.2,.4,.6)
    special=SpecialBonds(edges,lj=weights)
    coefficients=(*COEFFICIENTS,(1,2,.3,1.,13.1,5.8,3.)) if explicit else COEFFICIENTS
    p=MieMixture(coefficients,mix=mix,cutoff_mode=mode,special_bonds=special)
    commands=[f'pair_modify mix {mix} shift '+('yes' if mode=='energy_shift' else 'no'),
        'bond_style harmonic','bond_coeff 1 0 1']
    topology=dict(bonds=tuple((*edge,1) for edge in edges));data=root/'input.data';write_data(data,s,topology)
    lines=['\n'+('PairIJ Coeffs' if explicit else 'Pair Coeffs')+' # mie/cut\n']
    for a,b,*values in coefficients:
        lines.append(' '.join(format(v,'.17g') for v in ((a,b,*values) if explicit else (a,*values))))
    data.write_text(data.read_text()+'\n'.join(lines)+'\n')
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=.0005,16
    rows,atoms,cells=reference(root,args.lmp,s,topology,commands,dt,steps,
        fixes=fixes,special='special_bonds lj .2 .4 .6',record_cells=True,independent_thermo=True,
        data_file=data,pre_commands=('pair_style mie/cut 3.2',))
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(p,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    imported=read_lammps_data(data).pair_coefficients('mie/cut')
    source=replace(s,positions=atoms[-1][:,1:4],cell=cells[-1])
    original=evaluate(source,(p,));parsed=evaluate(source,(MieMixture(imported,mix=mix,cutoff_mode=mode,special_bonds=special),))
    coefficient_error=max(abs(original.energy-parsed.energy),float(np.max(abs(np.asarray(original.forces)-parsed.forces))))
    if max(errors)>2e-10 or coefficient_error>2e-13:raise AssertionError((name,errors,coefficient_error))
    continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,max_import_error=coefficient_error,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    p=Mie(.4,.9,14.2,6.3,2.8);one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
    positions=[tuple(x+2*d for x,d in zip(one.positions[0],shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,positions,((0.,)*3,)*64,Cell((8.,)*3))
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style mie/cut 2.8','pair_coeff * * .4 .9 14.2 6.3'],.0005,0,record_cells=True)
    actual=evaluate(one,(PeriodicImages(p),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('Mie primitive source',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors)
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for n,m in ((12.,6.),(14.2,6.3),(6.000000000001,6.),(.7,.2)):
        p=Mie(.4,.9,n,m)
        for radius in (.7,.9,1.1,2.):
            actual=p.radial(radius);expected=decimal_reference(p,radius)
            relative=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if relative>2e-14:raise AssertionError(('Mie 80-digit reference',n,m,radius,relative))
            records.append(dict(repulsive=n,attractive=m,radius=radius,energy=expected[0],radial_force=expected[1],scaled_error=relative))
    return records


def native_runs(args):
    s=system();records=[];refinement=[]
    for style,p in (('uniform',Mie(.4,.9,14.2,6.3,3.,cutoff_mode='force_shift')),
            ('mixture',MieMixture(COEFFICIENTS,cutoff_mode='force_shift'))):
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                name=f'ensemble-{style}-{kind}-{bath}';continuation(args.out/(name+'.npz'),frames)
                records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.8<r<4.2 for r in ratios):raise AssertionError(('Mie refinement',style,drifts,ratios))
        refinement.append(dict(style=style,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,mix,mode,bath,explicit) for mix,mode,bath,explicit in
        product(('geometric','arithmetic','sixthpower'),('none','energy_shift'),('nve','nvt','npt'),(False,True))]
    rows.append(images(args));ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,analytic=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=len(rows)-1+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

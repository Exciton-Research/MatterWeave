"""Screened collision functions: source units, typed trajectories and work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (ExpressionPair,RadialMixture,SpecialBonds,PeriodicImages,State,Cell,
    NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_particle_expressions import system,write_data
from tests.test_zbl_expression import model,decimal_zbl


UNITS={'lj':(1.,1.,1.),'metal':(14.399645,1.,1.6021765e6),
    'real':(332.06371,1.,68568.415),'nano':(230.7078669,.1,1.)}


def compare(args,kind,typed,bath,mode='none',units='lj'):
    name=f'{kind}-typed-{typed}-{mode}-{bath}-{units}';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    c,length,pressure_factor=UNITS[units];s=system()
    if units!='lj':
        s=replace(s,positions=tuple(tuple(v*length for v in x) for x in s.positions),velocities=((0.,)*3,)*4,
            cell=Cell(tuple(v*length for v in s.cell.lengths)),radii=tuple(v*length for v in s.radii))
    p=model(kind,mode,typed=typed)
    if not typed:p=RadialMixture(((1,1,p),(1,2,p),(2,2,p)))
    if length!=1.:p=RadialMixture(tuple((a,b,replace(child,cutoff=child.cutoff*length)) for a,b,child in p.pairs))
    if kind=='charge':p=RadialMixture(tuple((a,b,replace(child,dielectric=2.)) for a,b,child in p.pairs))
    data=root/'particles.data';write_data(data,'sphere' if kind=='sphere' else 'charge',p,s,compact=True)
    if kind=='ordinary':data.write_text(data.read_text().replace('# lepton/coul','# lepton'))
    commands=['pair_modify shift '+('yes' if mode=='energy_shift' else 'no')]
    if kind=='charge':commands+=['dielectric 2']
    weighted=typed and kind!='sphere' and units=='lj'
    if weighted:
        p=replace(p,special_bonds=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.8,.7,.5)))
        data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
            '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        commands+=['bond_style harmonic','bond_coeff 1 0 1']
    options,fixes={},[];suffix='/sphere' if kind=='sphere' else ''
    if kind=='sphere':fixes=['unfix integrate','uncompute full','compute full all temp/sphere',
        'compute_modify full extra/dof 0','fix integrate all nve/sphere']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes+=['unfix integrate',f'fix bath all nvt{suffix} temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes+=['unfix integrate',f'fix bath all npt{suffix} temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    style={'ordinary':'lepton','charge':'lepton/coul','sphere':'lepton/sphere'}[kind];steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0005,steps,data_file=data,pre_commands=(f'pair_style {style} {3.2*length}',),
        fixes=fixes,record_cells=True,independent_thermo=True,atom_style='sphere' if kind=='sphere' else 'full',units=units,
        special='special_bonds lj .2 .4 .6 coul .8 .7 .5' if weighted else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    # The source custom function converts its own units independently of qi/qj.
    if units!='lj':
        children=tuple((a,b,replace(child,expression='C/L*'+child.expression.replace(',r)',',r/L)',1),
            parameters=(('C',c),('L',length)))) for a,b,child in p.pairs)
        p=replace(p,pairs=children);s=replace(s,charges=tuple(q*sqrt(c) for q in s.charges))
    geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities) if kind=='sphere' else {}
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=(p,),dt=.0005,steps=steps,pressure=True,**geometry,**options))
    errors=np.zeros(7);scaled=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        values=((f.positions,a[:,1:4]),(f.velocities,a[:,4:7]),(f.forces,a[:,7:10]),(f.potential_energy,t[1]),
            (f.kinetic_energy,t[2]),(f.pressure_tensor,t[5:11]/pressure_factor),(current.vectors,cell.vectors))
        errors=np.maximum(errors,[np.max(abs(np.asarray(x)-y)) for x,y in values])
        scaled=np.maximum(scaled,[np.max(abs(np.asarray(x)-y)/np.maximum(1.,np.abs(y))) for x,y in values])
    if max(scaled)>3e-12:raise AssertionError((name,errors,scaled))
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))),
        max_scaled_error=float(max(scaled)),source_pressure_conversion=pressure_factor)
    print(json.dumps(result),flush=True);return result


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    x=[tuple(v+2*d for v,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,x,((0.,)*3,)*64,Cell((8.,)*3))
    rows,atoms=reference(root,args.lmp,s,{},['pair_style lepton 2.8','pair_coeff * * "zbl(6,8,r)"'],.0005,0)
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
    actual=evaluate(one,(PeriodicImages(ExpressionPair('zbl(6,8,r)',2.8)),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>3e-15:raise AssertionError(('ZBL primitive images',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors,max_scaled_error=max(errors.values()))
    print(json.dumps(result),flush=True);return result


def native_runs(args):
    s=system();records=[];refinement=[]
    for kind in ('ordinary','charge','sphere'):
        p=model(kind,'force_shift',typed=True)
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,
                angular_velocities=((.1,.2,.3),)*4,potentials=(p,),dt=.0005,steps=8,pressure=True,**control))
            case=f'ensemble-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,
                potentials=(p,),dt=dt,steps=round(.08/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('ZBL expression refinement',kind,drifts,ratios))
        refinement.append(dict(model=kind,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def independent():
    records=[]
    for zi,zj,r in product((1.,6.,29.,92.),(1.,8.),(.02,.2,1.,3.,100.)):
        actual=ExpressionPair('zbl(zi,zj,r)',150.,parameters=(('zi',zi),('zj',zj))).radial(r);expected=decimal_zbl(zi,zj,r)
        error=max(abs(a/e-1) for a,e in zip(actual,expected))
        if error>2e-13:raise AssertionError(('independent ZBL',zi,zj,r,error))
        records.append(dict(zi=zi,zj=zj,radius=r,energy=expected[0],force=expected[1],relative_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,kind,typed,bath) for kind,typed,bath in product(('ordinary','charge','sphere'),(False,True),('nve','nvt','npt'))]
    rows += [compare(args,'ordinary',True,bath,'energy_shift') for bath in ('nve','nvt','npt')]
    rows += [compare(args,kind,True,'static',units=units) for kind,units in product(('ordinary','charge','sphere'),('metal','real','nano'))]
    rows.append(images(args));ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

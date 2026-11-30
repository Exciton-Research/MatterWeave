"""Switched nuclear pairs: source trajectories, cutoff crossings and mixing."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import (ZBL,ZBLMixture,SpecialBonds,PeriodicImages,State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_zbl import mixture,decimal_reference,write_data
from tests.test_particle_expressions import system


def compare(args,kind,inner,bath,crossing=False):
    name=f'{kind}-inner-{inner}-{bath}'+('-crossing' if crossing else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system();cutoff=3.2
    if kind=='uniform':p=ZBL(6,6,inner,cutoff)
    else:p=replace(mixture(kind=='override'),inner=inner)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    if crossing:
        s=State((0,1),(1.,)*2,((1.,2.,3.),(4.199,2.,3.)),((-.1,0.,0.),(.1,0.,0.)),Cell((10.,)*3))
        commands=[f'pair_style zbl {inner} {cutoff}','pair_coeff * * 6 6'];data=None;pre=()
    else:
        table=p if kind!='uniform' else ZBLMixture(((1,1,6,6),(2,2,6,6)),inner=inner,cutoff=cutoff)
        data=root/'collision.data';write_data(data,table,diagonal=kind!='override')
        commands=[];pre=(f'pair_style zbl {inner} {cutoff}',)
    dt,steps=(.001,24) if crossing else (.0005,16)
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,dt,steps,data_file=data,pre_commands=pre,
        fixes=fixes,record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
        dt=dt,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    if crossing and not (frames[0].potential_energy>0 and frames[-1].potential_energy==0.):
        raise AssertionError('ZBL source/native cutoff crossing did not occur')
    result=dict(case=name,frames=len(frames),exact_restart=True,cutoff_crossing=crossing,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def audit(args):
    root=args.out/'source-molecular-weight-audit';root.mkdir(parents=True,exist_ok=True)
    s=State((0,1),(1.,)*2,((1.,2.,3.),(2.2,2.,3.)),((0.,)*3,)*2,Cell((10.,)*3))
    p=ZBL(6,6,1.,3.2);weighted=replace(p,special_bonds=SpecialBonds(((0,1),),lj=(.2,.4,.6)))
    rows,atoms=reference(root,args.lmp,s,dict(bonds=((0,1,1),)),
        ['pair_style zbl 1 3.2','pair_coeff * * 6 6','bond_style harmonic','bond_coeff 1 0 1'],.0005,0,
        special='special_bonds lj .2 .4 .6 coul .8 .7 .5')
    bare=evaluate(s,(p,));native=evaluate(s,(weighted,))
    error=max(abs(bare.energy-rows[0,1]),float(np.max(abs(np.asarray(bare.forces)-atoms[0][:,7:10]))))
    if error>3e-14 or abs(native.energy-.2*bare.energy)>1e-15:raise AssertionError(('ZBL source molecular audit',error))
    result=dict(case='source-molecular-weight-audit',frames=1,source_energy=float(rows[0,1]),
        native_unweighted_energy=bare.energy,native_weighted_energy=native.energy,
        source_matches_unweighted_max_error=error,native_weight=.2)
    print(json.dumps(result),flush=True);return result


def limits(args):
    rows=[]
    for index,p in enumerate((ZBL(6,6,1,3),ZBL(6,6,2.999999,3),ZBL(6,6,.1,.3,coulomb_constant=230.7078669,angstrom=.1))):
        for j,r in enumerate((p.inner,p.cutoff*(1-1e-8),nextafter(p.cutoff,0.))):
            root=args.out/f'cutoff-{index}-{j}';root.mkdir(parents=True,exist_ok=True)
            units='nano' if index==2 else 'lj';native_c=p.coulomb_constant
            s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3))
            source,atoms=reference(root,args.lmp,s,{},
                [f'pair_style zbl {p.inner} {p.cutoff}','pair_coeff * * 6 6'],.0005,0,units=units)
            actual=evaluate(s,(p,));expected=decimal_reference(p,r)
            relative=max(abs(a/e-1) for a,e in zip((actual.energy,-actual.forces[0][0]),expected))
            if relative>5e-13:raise AssertionError(('ZBL precise cutoff',index,j,relative))
            result=dict(case=f'cutoff-{index}-{j}',frames=1,radius=r,native_energy=actual.energy,
                native_radial_force=-actual.forces[0][0],source_energy=float(source[0,1]),source_radial_force=float(-atoms[0][0,7]),
                independent_energy=expected[0],independent_force=expected[1],independent_relative_error=relative,
                coulomb_constant=native_c)
            print(json.dumps(result),flush=True);rows.append(result)
    return rows


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    x=[tuple(v+2*d for v,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,x,((0.,)*3,)*64,Cell((8.,)*3))
    rows,atoms=reference(root,args.lmp,s,{},['pair_style zbl 1 2.8','pair_coeff * * 6 6'],.0005,0)
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3));p=ZBL(6,6,1,2.8)
    actual=evaluate(one,(PeriodicImages(p),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('ZBL primitive images',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors)
    print(json.dumps(result),flush=True);return result


def native_runs(args):
    s=system();records=[];refinement=[]
    for name,p in (('uniform',ZBL(6,8,1,3.2)),('typed',mixture(True))):
        for kind,geometry in (('point',{}),('sphere',dict(radii=s.radii,angular_velocities=((.1,.2,.3),)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{name}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('ZBL refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def independent():
    records=[]
    for z1,z2,r in product((1.,6.,29.),(1.,8.),(.02,.3,1.,1.8,2.8)):
        p=ZBL(z1,z2,1.,3.);actual=p.radial(r);expected=decimal_reference(p,r)
        error=max(abs(a/e-1) for a,e in zip(actual,expected))
        if error>5e-13:raise AssertionError(('independent switched ZBL',z1,z2,r,error))
        records.append(dict(z1=z1,z2=z2,radius=r,energy=expected[0],force=expected[1],relative_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,kind,inner,bath) for kind,inner,bath in product(('uniform','mixed','override'),(.6,1.,2.5),('nve','nvt','npt'))]
    rows += [compare(args,'uniform',1.,bath,True) for bath in ('nve','nvt','npt')];rows.append(images(args))
    audit_result=audit(args);limit_results=limits(args);ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        molecular_weight_audit=audit_result,cutoff_controls=limit_results,independent=independent(),native_ensembles=ensembles,
        refinement=refinement,exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows)+1+len(limit_results),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

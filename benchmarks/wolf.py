"""Wolf source-force controls, conservative energy audit and continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (Coulomb,PeriodicImages,SpecialBonds,State,Cell,
    NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_wolf import system,source_energy


def energy_correction(s,p):
    """Independent integral of the source's constant force subtraction."""
    a,rc=p.alpha,p.cutoff
    edge_force=(erfc(a*rc)/rc+2*a/sqrt(pi)*exp(-(a*rc)**2))/rc
    correction=0.
    for i in range(len(s.ids)):
        for j in range(i):
            r=sqrt(sum(x*x for x in s.displacement(i,j)))
            if r<rc:correction+=s.charges[i]*s.charges[j]/p.dielectric*(r-rc)*edge_force
    return correction


def compare(args,alpha,dielectric,weighted,bath):
    name=f'alpha-{alpha}-dielectric-{dielectric}-weighted-{weighted}-{bath}';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system();edges=((0,1),(1,2),(2,3));weights=(0.,.3,.6) if weighted else (1.,)*3
    p=Coulomb(3.2,method='wolf',alpha=alpha,dielectric=dielectric,special_bonds=SpecialBonds(edges,lj=(1.,)*3,coul=weights))
    commands=[f'pair_style coul/wolf {alpha} 3.2','pair_coeff * *',f'dielectric {dielectric}',
        'bond_style harmonic','bond_coeff 1 0 1']
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=.0005,16
    rows,atoms,cells=reference(root,args.lmp,s,dict(bonds=tuple((*edge,1) for edge in edges)),commands,dt,steps,
        fixes=fixes,special='special_bonds coul '+' '.join(map(str,weights)),record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=(p,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);raw=0.;oracle=0.;corrections=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box);source=replace(s,positions=a[:,1:4],cell=cell)
        correction=energy_correction(source,p);corrections.append(correction)
        oracle=max(oracle,abs(source_energy(source,p)-t[1]))
        raw=max(raw,abs(f.potential_energy-t[1]))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]-correction),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>2e-10 or oracle>3e-15:raise AssertionError((name,errors,oracle))
    (root/'energy-correction.json').write_text(json.dumps(corrections)+'\n');continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,max_raw_energy_difference=raw,max_source_energy_oracle=oracle,
        max_errors=dict(zip(('position','velocity','force','corrected_energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def audit(args):
    records=[];r,h=1.2,1e-5
    for shift in (-h,0.,h):
        name='source-energy-audit-'+str(shift);root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        s=State((0,1),(1.,)*2,((2+r+shift,2.,2.),(2.,)*3),((0.,)*3,)*2,Cell((10.,)*3),charges=(.7,-.4))
        rows,atoms=reference(root,args.lmp,s,{},['pair_style coul/wolf .3 3','pair_coeff * *'],.0005,0)
        records.append(dict(case=name,frames=1,radius=r+shift,energy=float(rows[0,1]),radial_force=float(atoms[0][0,7])))
    derivative=-(records[2]['energy']-records[0]['energy'])/(2*h);force=records[1]['radial_force']
    expected=.28*(erfc(.9)/9+2*.3/sqrt(pi)*exp(-.9**2)/3)
    if abs(force-derivative-expected)>2e-10:raise AssertionError(('Wolf source energy-force audit',force,derivative,expected))
    return records,dict(source_force=force,negative_source_energy_derivative=derivative,difference=force-derivative,expected=expected,spacing=h)


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    positions=[tuple(x+2*d for x,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,positions,((0.,)*3,)*64,Cell((8.,)*3),charges=(.4,)*64)
    p=Coulomb(2.8,method='wolf',alpha=.3)
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style coul/wolf .3 2.8','pair_coeff * *'],.0005,0,record_cells=True)
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),charges=(.4,))
    actual=evaluate(one,(PeriodicImages(p),),virial=True);correction=energy_correction(s,p)/64
    errors=dict(corrected_energy=abs(actual.energy-rows[0,1]/64-correction),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('Wolf primitive source',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors,source_energy_correction=correction)
    print(json.dumps(result),flush=True);return result


def native_runs(args):
    s=system();p=Coulomb(3.2,method='wolf',alpha=.3);records=[];drifts=[]
    for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
            ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),
                dt=.0005,steps=8,pressure=True,**geometry,**control))
            name=f'ensemble-{kind}-{bath}';continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
    for dt in (.004,.002,.001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=dt,steps=round(.08/dt)))
        energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.8<r<4.2 for r in ratios):raise AssertionError(('Wolf refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,refinement_ratios=ratios)


def independent():
    records=[]
    for alpha,r in product((0.,.3,1.),(.7,1.2,2.9)):
        p=Coulomb(3.,method='wolf',alpha=alpha);q=-.28
        s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,charges=(.7,-.4))
        edge=erfc(alpha*3)/3;fc=(edge+2*alpha/sqrt(pi)*exp(-(alpha*3)**2))/3
        self_energy=-(alpha/sqrt(pi)+edge/2)*(.7**2+.4**2)
        count=4000;h=(3-r)/count
        force=lambda x:q*((erfc(alpha*x)/x+2*alpha/sqrt(pi)*exp(-(alpha*x)**2))/x-fc)
        integral=h/3*sum((1 if i in (0,count) else 4 if i%2 else 2)*force(r+i*h) for i in range(count+1))
        result=evaluate(s,(p,));error=abs(result.energy-self_energy-integral)
        if error>2e-13:raise AssertionError(('Wolf independent force quadrature',alpha,r,error))
        records.append(dict(alpha=alpha,radius=r,self_energy=self_energy,pair_integral=integral,error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,alpha,dielectric,weighted,bath) for alpha,dielectric,weighted,bath in
        product((0.,.2,.7),(1.,2.),(False,True),('nve','nvt','npt'))]
    probes,energy_audit=audit(args);rows.extend(probes);rows.append(images(args));ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,source_energy_audit=energy_audit,independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=len(rows)-4+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

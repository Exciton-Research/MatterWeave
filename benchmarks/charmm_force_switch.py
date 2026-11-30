"""CHARMMFSW source forces, independently integrated energies and full restarts."""

import argparse
from dataclasses import replace
from itertools import combinations,product
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (CharmmForceSwitch,CharmmForceSwitchDihedrals,CoulombShiftedForce,SpecialBonds,
    State,Cell,Ewald,NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_charmm import PAIRS,state
from tests.test_charmm_force_switch import integrated_reference


NODES,WEIGHTS=np.polynomial.legendre.leggauss(64)


def quadrature(r,inner,cutoff,epsilon,sigma_squared):
    lower=max(r,inner)
    if lower>=cutoff:return 0.
    radius=lower+(NODES+1.)*(cutoff-lower)/2.
    q=(sigma_squared/radius**2)**3
    y=(cutoff**2-radius**2)/(cutoff**2-inner**2)
    force=24.*epsilon*q*(2*q-1)/radius*y*y*(3-2*y)
    energy=float(WEIGHTS@force)*(cutoff-lower)/2.
    if r<inner:
        a,b=(sigma_squared/r**2)**3,(sigma_squared/inner**2)**3
        energy+=4.*epsilon*(a*(a-1)-b*(b-1))
    return energy


def raw_energy(r,inner,cutoff,epsilon,sigma_squared):
    if r>=cutoff:return 0.
    if r<=inner:
        q=(sigma_squared/r**2)**3;s=sigma_squared/(inner*cutoff)
        return 4.*epsilon*(q*(q-1)+s**3-s**6)
    return 4.*epsilon*(sigma_squared**6*cutoff**6/(cutoff**6-inner**6)*(r**-6-cutoff**-6)**2-
        sigma_squared**3*cutoff**3/(cutoff**3-inner**3)*(r**-3-cutoff**-3)**2)


def correction(s,m):
    delta=0.
    for i,j in combinations(range(len(s.ids)),2):
        weight=m.special_bonds._weights.get(tuple(sorted((s.ids[i],s.ids[j]))),1.) if m.special_bonds else 1.
        epsilon,sigma_squared,_,_=m._ordinary._parameters[s.types[i],s.types[j]]
        if not weight or not epsilon:continue
        r=sqrt(sum(v*v for v in s.displacement(i,j)))
        if r<m.cutoff:
            delta+=weight*(quadrature(r,m.inner,m.cutoff,epsilon,sigma_squared)-raw_energy(r,m.inner,m.cutoff,epsilon,sigma_squared))
    return delta


def erfc_difference(s):
    """Independent real-space error of the source's five-coefficient erfc."""
    energy=0.;forces=np.zeros((len(s.ids),3))
    for i,j in combinations(range(len(s.ids)),2):
        delta=np.asarray(s.displacement(i,j));r=float(np.linalg.norm(delta))
        if r>=3.:continue
        x=.35*r;t=1./(1.+.3275911*x)
        approximate=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
        difference=approximate-erfc(x);q=s.charges[i]*s.charges[j]
        energy+=q*difference/r
        radial=q*(difference+(1.12837917-2./sqrt(pi))*x*exp(-x*x))/r**2
        addition=radial*delta/r;forces[i]+=addition;forces[j]-=addition
    return energy,forces


def molecule():
    s=state()
    return State(range(6),(*s.masses,1.,2.),(*s.positions,(5.,5.,5.),(7.3,5.,5.)),
        (*s.velocities,(.02,.03,-.01),(-.03,.01,.02)),Cell((16.,)*3),
        types=(*s.types,1,2),charges=(*s.charges,.4,-.4))


def terms(s,*,mix='arithmetic',long=False,weights=((0.,0.,0.),(0.,0.,0.))):
    edges=((0,1),(1,2),(2,3)) if len(s.ids)>2 else ()
    special=SpecialBonds(edges,lj=weights[0],coul=weights[1]) if edges else None
    pair=CharmmForceSwitch(PAIRS,inner=1.1,cutoff=2.5,mix=mix,special_bonds=special)
    coul=Ewald(cutoff=3.,alpha=.35,kmax=10,special_bonds=special) if long else CoulombShiftedForce(cutoff=3.,special_bonds=special)
    torsion=CharmmForceSwitchDihedrals(((0,1,2,3,1),(0,1,2,3,2)),
        ((1,.3,2,0.,.5),(2,.1,3,pi,.5)),PAIRS,mix=mix,inner=1.1,cutoff=2.5,coulomb_cutoff=None if long else 3.) if edges else None
    return (pair,coul)+(tuple((torsion,)) if torsion else ())


def compare(args,name,s,*,mix='arithmetic',long=False,bath='nve',weights=((0.,0.,0.),(0.,0.,0.))):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    models=terms(s,mix=mix,long=long,weights=weights);pair=models[0]
    commands=['pair_style '+('lj/charmmfsw/coul/long' if long else 'lj/charmmfsw/coul/charmmfsh')+' 1.1 2.5 3',
        *['pair_coeff '+' '.join(format(v,'.17g') for v in row) for row in PAIRS],f'pair_modify mix {mix}']
    if long:commands+=['pair_modify table 0','kspace_style ewald 1e-12','kspace_modify gewald .35 kmax/ewald 10 10 10']
    topology={}
    if len(models)>2:
        topology=dict(bonds=((0,1,1),(1,2,1),(2,3,1)),dihedrals=models[2].dihedrals)
        commands+=['bond_style harmonic','bond_coeff 1 0 1','dihedral_style charmmfsw',
            'dihedral_coeff 1 .3 2 0 .5','dihedral_coeff 2 .1 3 180 .5']
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    special='special_bonds lj '+' '.join(map(str,weights[0]))+' coul '+' '.join(map(str,weights[1]))
    dt,steps=.0005,20
    rows,atoms,cells=reference(root,args.lmp,s,topology,commands,dt,steps,fixes=fixes,special=special,
        record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=models,dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);raw=0.;corrections=[];corrected_force=0.
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        source=replace(s,positions=a[:,1:4],cell=cell)
        lj_adjustment=correction(source,pair)
        erfc_energy,erfc_force=erfc_difference(source) if long else (0.,np.zeros_like(f.forces))
        adjustment=lj_adjustment-erfc_energy
        corrections.append(dict(lj_integral=lj_adjustment,source_erfc_energy=erfc_energy))
        corrected_force=max(corrected_force,float(np.max(abs(f.forces-(a[:,7:10]-erfc_force)))))
        raw=max(raw,abs(f.potential_energy-t[1]))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-(t[1]+adjustment)),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>(3e-7 if long else 3e-10) or corrected_force>3e-9 or errors[3]>5e-10:
        raise AssertionError((name,errors,corrected_force))
    (root/'energy-correction.json').write_text(json.dumps(corrections)+'\n')
    continuation(root/'restart.npz',frames)
    result=dict(case=name,long_range=long,bath=bath,frames=len(frames),exact_restart=True,max_raw_energy_difference=raw,
        max_erfc_corrected_force_difference=corrected_force,
        max_errors=dict(zip(('position','velocity','force','corrected_energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def audit(args):
    data=[];r,h=2.3,1e-5
    for name,x in (('minus',r-h),('center',r),('plus',r+h)):
        root=args.out/'source-energy-audit'/name;root.mkdir(parents=True,exist_ok=True)
        s=State((0,1),(1.,)*2,((5.,5.,5.),(5.+x,5.,5.)),((0.,)*3,)*2,Cell((20.,)*3))
        t,a=reference(root,args.lmp,s,{},['pair_style lj/charmmfsw/coul/charmmfsh 2 3','pair_coeff * * .4 1.2'],.001,0)
        data.append(dict(r=x,source_energy=float(t[0,1]),source_force=float(a[0][1,7])))
    derivative=-(data[2]['source_energy']-data[0]['source_energy'])/(2*h)
    return dict(source_rows=data,force_from_source_energy=derivative,source_force=data[1]['source_force'],
        discrepancy=abs(derivative-data[1]['source_force']))


def native_controls(args):
    s=molecule();ensembles=[];refinements=[]
    for long in (False,True):
        models=terms(s,long=long);drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                potentials=models,dt=dt,steps=round(.08/dt)))
            energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-energy[0]) for v in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.5<v<4.5 for v in ratios):raise AssertionError(('CHARMMFSW conservative refinement',long,drifts,ratios))
        refinements.append(dict(long_range=long,max_energy_drifts=drifts,refinement_ratios=ratios))
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*6)),
                ('body',dict(semiaxes=((.2,.3,.4),)*6,angular_momenta=((.01,.02,.03),)*6))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=models,dt=.0005,steps=8,pressure=True,**geometry,**control))
                continuation(args.out/f'ensemble-{long}-{kind}-{bath}.npz',frames)
                ensembles.append(dict(long_range=long,kind=kind,bath=bath,exact_restart=True))
    integrals=[]
    for inner,outer in ((2.,3.),(2.9999,3.)):
        m=CharmmForceSwitch(((1,1,.4,1.2,.2,1.1),),inner=inner,cutoff=outer)
        for r in (.9*inner,inner,inner+.2*(outer-inner),inner+.7*(outer-inner),outer-1e-8):
            value=m._radial(r*r,.4,1.2**2)[0];expected=integrated_reference(r,inner,outer,.4,1.2**2)
            integrals.append(dict(r=r,inner=inner,outer=outer,energy=value,reference_energy=expected,absolute_error=abs(value-expected)))
    return refinements,ensembles,integrals


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for r,charged in product((.9,1.1,1.3,1.6,2.3,2.4999,2.5001,2.7),(False,True)):
        s=State((0,1),(1.,2.),((5.,5.,5.),(5.+r,5.,5.)),((.02,0.,0.),(-.01,0.,0.)),Cell((16.,)*3),
            types=(1,2),charges=(.4,-.3) if charged else (0.,0.))
        results.append(compare(args,f'pair-{r}-{charged}',s))
    for long,mix,bath in product((False,True),('arithmetic','geometric','sixthpower'),('nve','nvt','npt')):
        results.append(compare(args,f'molecule-{long}-{mix}-{bath}',molecule(),mix=mix,long=long,bath=bath))
    s=molecule();x=list(s.positions);x[3]=tuple(b+4.*(a-b) for a,b in zip(x[3],x[2]))
    results.append(compare(args,'long-one-four',replace(s,positions=x)))
    results.append(compare(args,'independent-exclusions',s,weights=((.2,.4,0.),(.1,.3,0.))))
    refinement,ensembles,integrals=native_controls(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=results,source_energy_audit=audit(args),refinement=refinement,native_ensembles=ensembles,
        independent_integrals=integrals,exact_continuations=len(results)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(results),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

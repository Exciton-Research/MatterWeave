"""Shifted FENE polymers versus source, independent radial sums and continuation."""

import argparse
from dataclasses import replace
import json
from math import log1p,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,IsotropicNPT,LennardJones,NoseHoover,SpecialBonds,evaluate
from matterweave.array_md import periodic_md
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import reference
from tests.test_expanded_fene import model,system


def analytic(state,p):
    parameters={row[0]:row[1:] for row in p.coefficients}
    energy=0.;forces=np.zeros((len(state.ids),3))
    for i,j,label in p.bonds:
        k,maximum,epsilon,sigma,shift=parameters[label]
        delta=np.asarray(state.displacement(i,j));r=float(np.linalg.norm(delta));q=r-shift
        ratio=q*q/(maximum*maximum)
        energy-=.5*k*maximum*maximum*log1p(-ratio)
        radial=-k*q/(1-ratio)
        if abs(q)<2**(1/6)*sigma:
            t=(sigma/q)**6;energy+=4*epsilon*t*(t-1)+epsilon
            radial+=24*epsilon*t*(2*t-1)/q
        force=radial*delta/r;forces[i]+=force;forces[j]-=force
    # Only the unbonded 1-3 pair survives the explicitly supplied exclusions.
    delta=np.asarray(state.displacement(0,2));r=float(np.linalg.norm(delta))
    if r<2.5:
        t=(.4/r)**6;edge=(.4/2.5)**6
        energy+=.4*(t*(t-1)-edge*(edge-1))
        force=2.4*t*(2*t-1)*delta/(r*r)
        forces[0]+=force;forces[2]-=force
    return energy,forces


def potentials(p):
    special=SpecialBonds(tuple(row[:2] for row in p.bonds),(0.,1.,1.),(0.,1.,1.))
    return (p,LennardJones(epsilon=.1,sigma=.4,cutoff=2.5,special_bonds=special))


def compare(args,name,s,p):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    commands=['pair_style lj/cut 2.5','pair_coeff * * .1 .4','pair_modify shift yes','bond_style fene/expand']
    commands += ['bond_coeff '+str(row[0])+' '+' '.join(format(x,'.17g') for x in row[1:]) for row in p.coefficients]
    dt,steps=.00005,10
    rows,atoms=reference(root,args.lmp,s,dict(bonds=p.bonds),commands,dt,steps,special='special_bonds lj/coul 0 1 1')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=potentials(p),dt=dt,steps=steps,pressure=True))
    raw=np.zeros(5);same=np.zeros(3);independent=np.zeros(2)
    for f,row,a in zip(frames,rows,atoms):
        raw=np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
        snapshot=replace(s,positions=a[:,1:4],velocities=a[:,4:7])
        actual=evaluate(snapshot,potentials(p),virial=True)
        energy,forces=analytic(snapshot,p)
        independent=np.maximum(independent,[abs(actual.energy-energy),np.max(abs(np.asarray(actual.forces)-forces))])
        kinetic=[sum(m*v[i]*v[j] for m,v in zip(s.masses,snapshot.velocities))
            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
        same=np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/s.cell.volume-row[5:11]))])
    if max(raw)>3e-10 or max(same)>2e-11 or max(independent)>2e-11:
        raise AssertionError(('expanded FENE source',name,raw,same,independent))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,frames=len(frames),exact_restart=True,shift=p.coefficients[0][-1],
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_energy','raw_pressure'),map(float,raw))),
        **dict(zip(('same_energy','same_force','same_pressure'),map(float,same))),
        analytic_energy_error=float(independent[0]),analytic_force_error=float(independent[1]))
    print(json.dumps(record),flush=True);return record


def refinement(args,index,p):
    s=system();drifts=[]
    for dt in (.0001,.00005,.000025):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=potentials(p),
            dt=dt,steps=round(.002/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('expanded FENE refinement',index,drifts,ratios))
    for name,extra in (('nvt',dict(nvt=NoseHoover(.1,.3))),
            ('npt',dict(npt=IsotropicNPT(temperature=.1,pressure=.001,tdamp=.3,pdamp=.7)))):
        cell=Cell(s.cell.lengths) if name=='npt' else s.cell
        frames=list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,potentials=potentials(p),
            dt=.00005,steps=10,pressure=True,**extra))
        continuation(args.out/('model'+str(index)+'-'+name+'.npz'),frames)
    row=dict(model=index,dt=[.0001,.00005,.000025],duration=.002,max_energy_drifts=drifts,
        refinement_ratios=ratios,nvt_exact_restart=True,npt_exact_restart=True)
    print(json.dumps(row),flush=True);return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[];refinements=[]
    for index,shift in enumerate((0.,.25,-.2,1.6),1):
        p=model(shift)
        for name,cell in (('orthogonal',Cell((8.,9.,10.))),('triclinic',system().cell),
            ('partial',Cell((8.,9.,10.),(.4,-.3,.2),(True,False,True))),
            ('open',Cell((8.,9.,10.),periodic=(False,)*3))):
            records.append(compare(args,'model'+str(index)+'-'+name,replace(system(),cell=cell),p))
        refinements.append(refinement(args,index,p))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MOLECULE',
        comparisons=records,energy_refinement=refinements,conventions='Two typed expanded FENE bonds and '
        'a shifted LJ nonbonded model use explicit special_bonds 0 1 1. Positive, negative, zero radial '
        'shifts and the formal r-shift<0 branch are compared in orthogonal/triclinic, partial and open '
        'cells. An independent signed radial FENE/WCA sum plus the surviving 1-3 LJ pair checks energies '
        'and forces. Native evaluation rejects abs(r-shift)>=R0 and differentiates the unclamped energy; '
        'source controls stay inside its rlogarg>=.1 conservative domain. Four energy refinements and '
        '24 exact NVE/NVT/NPT continuations exercise the finished model.'),indent=2)+'\n')


if __name__=='__main__':
    main()

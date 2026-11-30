"""Variational Ewald/PPPM charges versus independent LAMMPS energy Hessians."""

import argparse
from dataclasses import replace
import json
from math import fsum,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (AxisNPT,Cell,Ewald,LongRangeQEq,NoseHoover,PPPM,PeriodicImages,
                         SpecialBonds,State,evaluate,pressure_tensor)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.native_physics import reference


def system(slab=False):
    return State(range(4),(1.,2.,1.,2.),
        ((1.,1.3,.5),(2.1,1.8,1.2),(1.7,3.4,1.6),(4.,2.7,2.5)),
        ((.01,0.,0.),(-.01,.003,.002),(0.,-.01,.003),(.004,0.,-.01)),
        Cell((8.,9.,3. if slab else 10.),(.4,0.,0.) if slab else (.4,-.2,.3),
             (True,True,not slab)),types=(1,2,1,2))


def source(args,s,inner):
    commands = [f'pair_style coul/long {inner.cutoff}','pair_coeff * *','pair_modify table 0',
        f'dielectric {inner.dielectric}','kspace_style ewald 1e-13',
        f'kspace_modify gewald {inner.alpha} kmax/ewald 16 16 16']
    if inner.slab_factor is not None:
        commands.append(f'kspace_modify slab {inner.slab_factor}')
    topology,extra = {},{}
    if inner.special_bonds is not None:
        topology = dict(bonds=[(*row,1) for row in inner.special_bonds.bonds])
        commands += ['bond_style harmonic','bond_coeff * 0 1']
        extra = dict(special='special_bonds lj/coul '+' '.join(map(str,inner.special_bonds.coul)))
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),args.lmp,s,topology,commands,.0001,0,**extra)
    return thermo[0],atoms[0]


def reference_solution(args,s,p):
    # Build the source's exact quadratic charge Hessian from basis energies.
    # Its short-range QEq fix is deliberately not used as a long-range solver.
    n = len(s.ids)
    kernel = p._kernel()
    diagonal,hessian = [],np.zeros((n,n))
    for i in range(n):
        q = np.zeros(n)
        q[i] = 1.
        e = source(args,replace(s,charges=q),kernel)[0][1]
        diagonal.append(e)
        hessian[i,i] = 2*e
    for i in range(n):
        for j in range(i):
            q = np.zeros(n)
            q[i] = q[j] = 1.
            e = source(args,replace(s,charges=q),kernel)[0][1]
            hessian[i,j] = hessian[j,i] = e-diagonal[i]-diagonal[j]
    lookup = {row[0]:row[1:] for row in p.coefficients}
    chi = np.array([lookup[t][0] for t in s.types])
    eta = np.array([lookup[t][1] for t in s.types])
    hessian += np.diag(eta)
    active = [i for i,pid in enumerate(s.ids) if p.particles is None or pid in p.particles]
    fixed = [i for i in range(n) if i not in active]
    q = np.array(s.charges)
    m = len(active)
    kkt = np.zeros((m+1,m+1))
    kkt[:m,:m] = hessian[np.ix_(active,active)]
    kkt[:m,m] = kkt[m,:m] = 1.
    rhs = np.append(-chi[active]-hessian[np.ix_(active,fixed)]@q[fixed],p.total_charge)
    q[active] = np.linalg.solve(kkt,rhs)[:m]
    return q


def compare(args,label,s,p):
    reference_charges = reference_solution(args,s,p)
    result = evaluate(s,[p],virial=True)
    charged = replace(s,charges=result.charges)
    thermo,atoms = source(args,charged,p._kernel())
    atomic = fsum(chi*q+.5*eta*q*q for t,q in zip(s.types,result.charges)
                  for label,chi,eta in p.coefficients if label == t)
    errors = [np.max(abs(np.asarray(result.charges)-reference_charges)),
        abs(result.energy-thermo[1]-atomic),np.max(abs(np.asarray(result.forces)-atoms[:,7:10])),
        np.max(abs(np.asarray(pressure_tensor(charged,result))-thermo[5:11]))]
    if errors[0] > 3e-9 or max(errors[1:3]) > 3e-8:
        raise AssertionError((label,errors))
    row = dict(case=label,solver=type(p.electrostatics).__name__,slab_factor=p.electrostatics.slab_factor,
        max_charge=float(errors[0]),raw_energy=float(errors[1]),raw_force=float(errors[2]),
        raw_pressure=float(errors[3]),residual=p.solve(charged).residual,
        native_charges=result.charges,reference_charges=reference_charges.tolist())
    print(json.dumps(row),flush=True)
    return row


def continuation(args,label,frames):
    mid = (len(frames)-1)//2
    path = args.out/(label+'.npz')
    save_checkpoint(path,frames[mid])
    continued = list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(continued) != len(frames)-mid:
        raise AssertionError('restart count')
    for a,b in zip(continued,frames[mid:]):
        for name in ('positions','velocities','forces','charges','npt_rates'):
            if getattr(a,name) is not None:
                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if (a.potential_energy,a.pressure_tensor,a.extended_energy) != (b.potential_energy,b.pressure_tensor,b.extended_energy):
            raise AssertionError('restart observables')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases,dynamics = [],[]
    coefficients = ((1,1.,10.),(2,2.,12.))
    for slab in (False,True):
        s = system(slab)
        for name,settings in (('neutral',{}),('background',dict(total_charge=.2)),
                              ('selected',dict(particles=(0,1),total_charge=-.1)),
                              ('molecular',dict(special_bonds=SpecialBonds(((0,1),(1,2)),(1.,)*3,(0.,.5,1.))))):
            if name == 'selected':
                s = replace(system(slab),charges=(0.,0.,.2,-.1))
            else:
                s = system(slab)
            for solver in (Ewald,PPPM):
                options = dict(kmax=16) if solver is Ewald else dict(mesh=(32,32,48),order=8)
                kernel = solver(cutoff=3.5,alpha=.7,dielectric=2.,neutralizing_background=True,
                                slab_factor=3. if slab else None,**options)
                p = LongRangeQEq(coefficients,kernel,tolerance=1e-12,**settings)
                label = ('slab-' if slab else 'periodic-')+name+'-'+solver.__name__
                cases.append(compare(args,label,s,p))
        s = system(slab)
        s = replace(s,cell=Cell(s.cell.lengths,periodic=s.cell.periodic))
        for solver in (Ewald,PPPM):
            options = dict(kmax=6) if solver is Ewald else dict(mesh=(16,16,24),order=8)
            p = LongRangeQEq(coefficients,solver(cutoff=3.5,alpha=.7,slab_factor=3. if slab else None,**options),tolerance=1e-12)
            for ensemble,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.02,.2))),
                                   ('xy-pressure',dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy')))):
                drift = []
                for dt,steps in ((.002,5),(.001,10)):
                    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        charges=s.charges,potentials=[p],dt=dt,steps=steps,pressure=True,**bath))
                    values = [f.extended_energy if bath else f.potential_energy+f.kinetic_energy for f in frames]
                    drift.append(max(abs(v-values[0]) for v in values))
                if drift[1] > drift[0]/3.4:
                    raise AssertionError((solver.__name__,slab,ensemble,drift))
                label = ('slab-' if slab else 'periodic-')+solver.__name__+'-'+ensemble
                dynamics.append(dict(case=label,energy_drifts=drift,exact_restart=continuation(args,label,frames)))
    crystal = State((0,1),(1.,1.),((0.,0.,0.),(1.,1.,1.)),((0.,0.,0.),)*2,Cell((2.,)*3),types=(1,2))
    p = LongRangeQEq(coefficients,PeriodicImages(Ewald(cutoff=4.53,alpha=1.3,kmax=8)),tolerance=1e-12)
    exact = 1/(22-2*1.76267477307099/sqrt(3))
    analytic_error = abs(p.solve(crystal).charges[0]-exact)
    if analytic_error > 3e-16:
        raise AssertionError('charge-crystal analytic minimum')
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=cases,
        dynamics=dynamics,analytic_crystal_charge_error=analytic_error,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE',
        conventions='The reference charge minimum is obtained by an independent dense constrained solve '
            'of the unchanged LAMMPS electrostatic energy Hessian, reconstructed by charge-basis evaluations. '
            'The source short-range QEq fix is not represented as an Ewald/PPPM charge solver. '
            'Raw same-native-charge force, energy and pressure differences retain the source real erfc '
            'polynomial, rounded Gaussian prefactor, omitted background/slab cell work and mesh approximation. '
            'Atomic chi*q+eta*q*q/2 is added explicitly to source energy. No fitted energy offsets are used.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

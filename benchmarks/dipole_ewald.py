"""Periodic charged/dipolar materials, rigid-body trajectories and exact restarts."""

import argparse
from dataclasses import replace
import json
from math import fsum,pi
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import DipoleEwald,Ewald,Cell,State,NoseHoover,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.npt import IsotropicNPT
from matterweave.pressure import pressure_tensor
from benchmarks.dipoles import system as dipolar_system,reference,aligned_state,snapshot


def system():
    state,pair = dipolar_system()
    charges = list(state.charges)
    charges[-1] = -fsum(charges[:-1])
    return replace(state,charges=charges),DipoleEwald(pair.cutoff,pair.dipoles,alpha=.6,kmax=11)


def compare(name,state,term,lmp,out,*,steps=0,dt=.002,nvt=None,npt=None,compose=False):
    terms = ([replace(term,include_charge_charge=False),Ewald(term.cutoff,term.alpha,term.kmax,term.dielectric,
              term.neutralizing_background)] if compose else [term])
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),lmp,state,term,dt,steps,nvt=nvt,npt=npt,ewald=True)
    start = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        charges=state.charges,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
        potentials=terms,dt=dt,steps=steps,pressure=True,nvt=nvt,npt=npt))
    elapsed = perf_counter()-start
    errors,same = np.zeros(9),np.zeros(4)
    raw_pressure = 0.
    for frame,row,points,cell in zip(frames,thermo,atoms,cells):
        current = snapshot(frame,state)
        pressure = row[5:11].copy()
        raw_pressure = max(raw_pressure,float(np.max(abs(np.array(frame.pressure_tensor)-pressure))))
        if term.neutralizing_background:
            # The source ewald/disp subtracts a negative virial_self for the
            # uniform background. Its energy has the negative term, whose
            # correct -dE/dstrain has that same sign. Retain the raw mismatch
            # and compare the tensor after correcting only this known term.
            background = -pi*fsum(state.charges)**2/(2.*term.alpha**2*cell.volume*term.dielectric)
            pressure[:3] += 2.*background/cell.volume
        errors = np.maximum(errors,[np.max(abs(frame.positions-points[:,1:4])),np.max(abs(frame.velocities-points[:,4:7])),
            np.max(abs(frame.forces-points[:,7:10])),np.max(abs(np.array(term.space_dipoles(current))-points[:,10:13])),
            np.max(abs(frame.torques-points[:,16:19])),abs(frame.potential_energy-row[1]),
            np.max(abs(np.array(frame.pressure_tensor)-pressure)),
            np.max(abs(np.array(current.cell.vectors)-cell.vectors)),abs(frame.kinetic_energy-row[2]-row[3])])
        matched = aligned_state(state,term,points,cell)
        actual = evaluate(matched,terms,virial=True)
        same = np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.array(actual.forces)-points[:,7:10])),
            np.max(abs(np.array(actual.torques)-points[:,16:19])),np.max(abs(np.array(pressure_tensor(matched,actual))-pressure))])
    if max(same[:3]) > 3e-8 or same[3] > 2e-10 or max(errors) > 2e-6:
        raise AssertionError(f'{name}: trajectory {errors}; same-state {same}')
    result = dict(case=name,particles=len(state.ids),frames=len(frames),dt=dt,
        **{'max_'+key:float(x) for key,x in zip(('position','velocity','force','dipole','torque','energy','pressure_tensor','cell','kinetic_energy'),errors)},
        **{'same_state_'+key:float(x) for key,x in zip(('energy','force','torque','pressure_tensor'),same)},
        native_trajectory_seconds=elapsed,raw_reference_pressure_tensor_max=raw_pressure)
    if steps:
        path = out/(name+'.npz')
        middle = steps//2
        save_checkpoint(path,frames[middle])
        for a,b in zip(restart(path,steps=steps-middle,pressure=True),frames[middle:]):
            for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            assert a.potential_energy == b.potential_energy and a.pressure_tensor == b.pressure_tensor
            assert a.extended_energy == b.extended_energy and a.chain_state == b.chain_state
        result['exact_restart'] = True
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    state,term = system()
    for label,initial,model in (
        ('mixed-triclinic',state,term),
        ('pure-dipoles',replace(state,charges=[0.]*len(state.ids)),term),
        ('charges-only',state,replace(term,dipoles=((1,0.,0.,0.),(2,0.,0.,0.)))),
        ('dielectric',state,replace(term,dielectric=2.3)),
        ('background',replace(state,charges=[.1]*len(state.ids)),replace(term,neutralizing_background=True)),
        ('triaxial-static',replace(state,semiaxes=[(.4,.6,.8)]*len(state.ids),angular_momenta=np.zeros((len(state.ids),3))),term)):
        results.append(compare(label,initial,model,args.lmp,args.out))
    results.append(compare('composed-charge-solver',state,term,args.lmp,args.out,compose=True))
    for mode in ('nve','nvt','npt'):
        current = replace(state,cell=Cell(state.cell.lengths)) if mode == 'npt' else state
        options = dict(nvt=NoseHoover(.1,.3)) if mode == 'nvt' else dict(npt=IsotropicNPT(.1,.0001,.3,2.)) if mode == 'npt' else {}
        for dt,steps in ((.002,4),(.001,8)):
            results.append(compare(mode+'-'+str(dt),current,term,args.lmp,args.out,steps=steps,dt=dt,**options))
    # Single-site cubic conducting Ewald lattice: Lorentz energy.
    initial = State([71],[1.],[(1.2,2.3,3.4)],[(0.,0.,0.)],Cell([12.]*3),semiaxes=[(.5,.5,.5)])
    single = DipoleEwald(5.8,[(1,.2,-.3,.4)],alpha=.6,kmax=15)
    expected = -2.*pi*(.2**2+.3**2+.4**2)/(3.*12.**3)
    actual = evaluate(initial,[single]).energy
    if abs(actual-expected) > 3e-16:
        raise AssertionError('independent cubic dipole lattice')
    result = dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='13 Nov 2026, revision 06428256f980b63d014d81b9ad973a6141976a1b, serial DIPOLE/KSPACE',
        comparisons=results,analytic_cubic_lattice=dict(native=actual,expected=expected),
        conventions='Native math.erfc and explicit reciprocal integer cube; reference approximate erfc, ewald/disp/dipole accuracy 1e-13 and matched gewald. Quaternion principal-axis versus dipole DLM rotation; same-state comparisons separate force accuracy from integration differences. Native rigid NPT MTK correction uses translational kinetic energy; reference isotropic fix nh uses full translational/rotational temperature, causing a persistent small cell offset. For net charge, correct the reference background diagonal pressure by 2*E_background/V; retain its raw discrepancy. Native pressure follows the analytic energy derivative.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

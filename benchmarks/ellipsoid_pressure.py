"""Rigid-body NPT controls, shear work and exact pressure restart."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.asphere_npt import _EllipsoidNPT
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.npt import AnisotropicNPT,IsotropicNPT,StressNPT,TriclinicNPT
from benchmarks.ellipsoids import reference,system


def native(state,term,settings,dt,steps):
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
        potentials=[term],npt=settings,dt=dt,steps=steps,pressure=True))


def continuation(path,frames):
    midpoint = len(frames)//2
    save_checkpoint(path,frames[midpoint])
    actual = list(restart(path,steps=len(frames)-midpoint-1,pressure=True))
    assert len(actual) == len(frames[midpoint:])
    for a,b in zip(actual,frames[midpoint:]):
        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        assert a.npt_rates == b.npt_rates and a.chain_state == b.chain_state
        assert a.settings.cell == b.settings.cell and a.extended_energy == b.extended_energy
        assert a.integration_virial_lower == b.integration_virial_lower and a.pressure_tensor == b.pressure_tensor


def compare(args,name,state,term,settings,dt,steps):
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,state,term,dt,steps,npt=settings,return_cells=True)
    frames = native(state,term,settings,dt,steps)
    errors = np.zeros(8)
    same = np.zeros(3)
    for frame,row,snapshot,cell in zip(frames,thermo,atoms,cells):
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.quaternions-snapshot[:,10:14])),
            np.max(abs(frame.angular_momenta-snapshot[:,14:17])),
            np.max(abs(np.array(frame.settings.cell.vectors)-cell.vectors)),abs(frame.potential_energy-row[1]),
            abs(frame.rotational_kinetic_energy-row[3]),np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))])
    for index in (0,steps):
        snapshot = atoms[index]
        result = evaluate(replace(state,cell=cells[index],positions=snapshot[:,1:4],velocities=snapshot[:,4:7],
            quaternions=snapshot[:,10:14],angular_momenta=snapshot[:,14:17]),[term],virial=True)
        same = np.maximum(same,[np.max(abs(np.array(result.forces)-snapshot[:,7:10])),
            np.max(abs(np.array(result.torques)-snapshot[:,17:20])),abs(result.energy-thermo[index,1])])
    if np.max(same) > 1e-10 or np.max(errors) > 2e-5:
        raise AssertionError(f'{name}: trajectories={errors}, same-state={same}')
    continuation(args.out/f'{name}.npz',frames)
    row = dict(case=name,frames=len(frames),dt=dt,mtk=settings.mtk,exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_quaternion','max_angular_momentum','max_cell',
                    'max_potential_energy','max_rotational_energy','max_pressure'),map(float,errors))),
        same_state_force=float(same[0]),same_state_torque=float(same[1]),same_state_energy=float(same[2]))
    if frames[0].extended_energy is not None:
        row['max_extended_energy_drift_per_particle'] = max(abs(f.extended_energy-frames[0].extended_energy)
                                                            for f in frames)/len(state.ids)
    print(json.dumps(row),flush=True)
    return row


def mechanics_checks(args,state,term):
    errors = []
    # Fully spinning, noncentral ellipsoids exercise the complete shear work.
    # No reference trajectory is substituted for this independent energy gate.
    for mode in (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT):
        initial = state if issubclass(mode,TriclinicNPT) else replace(state,cell=Cell(state.cell.lengths))
        for chain in (1,3):
            settings = mode(.06,.0005,.2,1.,tchain=chain,pchain=chain,
                **dict(deviatoric=(.0001,-.0001,0.,.00005,-.00003,.00004)) if mode is StressNPT else {})
            drift = []
            for dt in (.004,.002):
                frames = native(initial,term,settings,dt,round(.2/dt))
                drift.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames)/len(state.ids))
            if drift[1] > .3*drift[0]:
                raise AssertionError(f'{mode.__name__}, chain={chain}: {drift}')
            continuation(args.out/f'mechanics-{mode.__name__}-{chain}.npz',frames)
            errors.append(dict(mode=mode.__name__,chain=chain,mtk=True,energy_errors=drift,
                               refined_ratio=drift[1]/drift[0],exact_restart=True))
    # One infinitesimal step from rest: thermostat torque/spin does not enter
    # center pressure or its MTK correction. This is an independent closed form.
    dt = 1e-6
    settings = IsotropicNPT(.06,.0005,.2,1.)
    initial = replace(state,cell=Cell(state.cell.lengths))
    rotor = _EllipsoidNPT(settings,initial,dt)
    kinetic = 2*initial.translational_kinetic_energy
    expected = dt/2*((kinetic+kinetic/len(initial.ids))/3-settings.pressure*initial.cell.volume)/rotor.mechanics.piston_mass
    actual = rotor._kick(0.,np.array(initial.velocities),np.array(initial.masses)[:,None],
                         evaluate(initial,[],virial=True),initial.cell.lengths)
    analytic_error = abs(actual-expected)
    if analytic_error > 1e-20:
        raise AssertionError(f'ideal spinning gas piston acceleration: {analytic_error}')
    return dict(convergence=errors,ideal_spin_piston_error=analytic_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,term = system()
    state = replace(state,semiaxes=[(.6,.7,.9) if t == 3 else a for t,a in zip(state.types,state.semiaxes)])
    term = replace(term,well_depths=[(1,1.,.8,.4),(2,.7,1.2,.5),(3,.8,1.1,.6)])
    orthogonal = replace(state,cell=Cell(state.cell.lengths))
    rows = []
    for mode,name in ((IsotropicNPT,'iso'),(AnisotropicNPT,'aniso')):
        for dt in (.002,.001):
            rows.append(compare(args,f'{name}-spin-{dt}',orthogonal,term,
                mode(.06,.0005,.2,1.,mtk=False,tchain=3,pchain=3,tloop=2,ploop=2),dt,round(.1/dt)))
    ramp = IsotropicNPT(.04,.0004,.2,1.,mtk=False,tchain=3,pchain=3,
        final_temperature=.08,final_pressure=.0006,ramp_steps=50)
    rows.append(compare(args,'iso-spin-ramp',orthogonal,term,ramp,.002,50))
    # Central spherical forces and zero initial spin remove the reference's
    # rotational MTK and nonsymmetric shear differences. Retain six thermostat
    # degrees of freedom, as required for the ellipsoid representation.
    spheres = replace(state,semiaxes=[(.5,.5,.5)]*len(state.ids),angular_momenta=np.zeros((len(state.ids),3)))
    spherical = replace(term,well_depths=[(1,1.,1.,1.),(2,1.,1.,1.),(3,1.,1.,1.)])
    for mode,name in ((TriclinicNPT,'tri'),(StressNPT,'stress')):
        extra = dict(deviatoric=(.0001,-.0001,0.,.00005,-.00003,.00004)) if mode is StressNPT else {}
        for dt in (.002,.001):
            rows.append(compare(args,f'{name}-central-{dt}',spheres,spherical,
                mode(.06,.0005,.2,1.,tchain=3,pchain=3,**extra),dt,round(.1/dt)))
    for a,b in ((0,1),(2,3),(5,6),(7,8)):
        if rows[b]['max_cell'] > .6*rows[a]['max_cell']+1e-13:
            raise AssertionError(f'reference cell differences must converge: {rows[a]}, {rows[b]}')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=rows,mechanics=mechanics_checks(args,state,term),
        conventions='6N full-body thermostat; center translation pressure and MTK kinetic correction; nonsymmetric lower virial for shear work; fixed origin; no flips; native symmetric rotor/shear. Spinning reference controls explicitly disable MTK, whose LAMMPS implementation uses rotational kinetic energy; central zero-spin controls retain MTK.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

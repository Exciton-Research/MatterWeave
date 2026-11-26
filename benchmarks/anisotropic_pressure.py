"""Native independent-axis NPT versus LAMMPS, including ADP metal dynamics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import ADP, AnisotropicNPT, Cell, LennardJones, State
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.native_physics import reference
from benchmarks.angular_metals import crystal, EV_PER_A3_TO_BAR


def fluid():
    rng = np.random.default_rng(871)
    sites = np.array([(i,j,k) for i in range(4) for j in range(4) for k in range(4)])
    cell = Cell([6.,6.8,7.5])
    x = (sites+.3)*np.array(cell.lengths)/4+rng.uniform(-.08,.08,sites.shape)
    v = rng.normal(0.,[.3,.6,1.],sites.shape)
    v -= v.mean(axis=0)
    types = 1+sites.sum(axis=1)%2
    return State(range(len(x)),np.where(types == 1,1.,2.),x,v,cell,types=types)


def compare(args,name,state,term,settings,commands,*,units='lj',temperature_scale=1.,pressure_scale=1.,dt=.002,steps=80):
    tf = settings.final_temperature if settings.final_temperature is not None else settings.temperature
    pf = settings.final_pressure if settings.final_pressure is not None else settings.pressure
    fix = (f'fix bath all npt temp {settings.temperature*temperature_scale:.17g} {tf*temperature_scale:.17g} {settings.tdamp:.17g} '
           f'aniso {settings.pressure*pressure_scale:.17g} {pf*pressure_scale:.17g} {settings.pdamp:.17g} '
           f'tchain {settings.tchain} pchain {settings.pchain} tloop {settings.tloop} ploop {settings.ploop} fixedpoint 0 0 0')
    with TemporaryDirectory() as tmp:
        thermo,snapshots,boxes = reference(Path(tmp),args.lmp,state,{},commands,dt,steps,
            fixes=['unfix integrate',fix,'compute bath_temperature all temp',
                   'compute_modify bath_temperature extra/dof 0',
                   'compute bath_pressure all pressure bath_temperature',
                   'fix_modify bath temp bath_temperature press bath_pressure'],units=units,record_boxes=True)
    kwargs = dict(potentials=[term]) if isinstance(term,ADP) else dict(model=term)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        npt=settings,steps=steps,dt=dt,pressure=True,**kwargs))
    errors = np.zeros(7)
    for frame,row,atoms,box in zip(frames,thermo,snapshots,boxes):
        errors = np.maximum(errors,[np.max(abs(frame.positions-atoms[:,1:4])),
            np.max(abs(frame.velocities-atoms[:,4:7])),np.max(abs(frame.forces-atoms[:,7:10])),
            np.max(abs(frame.settings.box-box)),abs(frame.potential_energy-row[1]),
            abs(frame.kinetic_energy-row[2]),np.max(abs(np.array(frame.pressure_tensor)-row[5:11]/pressure_scale))])
    if np.max(errors) > 2e-8:
        raise AssertionError(f'{name}: {errors}')
    checkpoint = args.out/f'{name}-restart.npz'
    midpoint = steps//2
    save_checkpoint(checkpoint,frames[midpoint])
    for actual,expected in zip(restart(checkpoint,steps=steps-midpoint,pressure=True),frames[midpoint:]):
        for key in ('positions','velocities','forces'):
            np.testing.assert_array_equal(getattr(actual,key),getattr(expected,key))
        np.testing.assert_array_equal(actual.settings.box,expected.settings.box)
        assert actual.npt_rates == expected.npt_rates
        assert actual.extended_energy == expected.extended_energy
    row = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(errors[0]),
        max_velocity=float(errors[1]),max_force=float(errors[2]),max_box_length=float(errors[3]),
        max_potential_energy=float(errors[4]),max_kinetic_energy=float(errors[5]),max_pressure_tensor=float(errors[6]),
        box_length_ratios=(frames[-1].settings.box/frames[0].settings.box).tolist(),exact_restart=True)
    if frames[0].extended_energy is not None:
        row['max_extended_energy_drift_per_particle'] = max(abs(f.extended_energy-frames[0].extended_energy)
                                                          for f in frames)/len(state.ids)
    print(json.dumps(row),flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,term = fluid(),LennardJones(epsilon=.3,cutoff_mode='force_shift')
    settings = AnisotropicNPT(.8,.05,.3,1.)
    commands = ['pair_style lj/smooth/linear 2.5','pair_coeff * * .3 1']
    results = [compare(args,'lj',state,term,settings,commands)]
    results.append(compare(args,'lj-chains',state,term,replace(settings,tchain=3,pchain=3,tloop=2,ploop=2),commands))
    ramp = replace(settings,final_temperature=1.1,final_pressure=.03,ramp_steps=80,tchain=3,pchain=3)
    results.append(compare(args,'lj-ramp',state,term,ramp,commands))
    path = (args.potentials/'Ni.adp').resolve()
    metal = ADP.from_file(path)
    nickel = crystal(metal,3.52)
    settings = AnisotropicNPT(300*8.617343e-5,100/EV_PER_A3_TO_BAR,.1,1.)
    results.append(compare(args,'nickel-adp',nickel,metal,settings,
        ['pair_style adp',f'pair_coeff * * "{path}" Ni',f'mass 1 {metal.masses[0]}'],
        units='metal',temperature_scale=1/8.617343e-5,pressure_scale=EV_PER_A3_TO_BAR,dt=.0002,steps=30))
    # Independent initial ideal-gas piston acceleration: V*Paa=2*Kaa.
    state = State([0,1],[1.,2.],[[.3,.4,.1],[2.,1.,1.]],[[.1,1.,.7],[-.4,.1,-1.]],Cell([6.,7.,8.]))
    settings = AnisotropicNPT(1.,.001,.3,1.)
    diagonal = np.sum(np.array(state.masses)[:,None]*np.array(state.velocities)**2,axis=0)
    expected = (diagonal+diagonal.sum()/6-settings.pressure*state.cell.volume)/(3*settings.pdamp**2)
    errors = []
    for dt in (.001,.0005):
        frame = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,npt=settings,dt=dt,steps=1))[-1]
        measured = 2*np.log(frame.settings.box/np.array(state.cell.lengths))/dt**2
        errors.append(float(np.max(abs(measured-expected))))
    if errors[1] > errors[0]/3 or errors[1] > 2e-6:
        raise AssertionError(f'ideal gas acceleration: {errors}')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,analytic_ideal_gas=dict(timesteps=[.001,.0005],max_acceleration_errors=errors),
        conventions='LAMMPS fix npt aniso; full 3N temperature; fixedpoint 0 0 0; LJ reduced units or explicit metal conversion.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

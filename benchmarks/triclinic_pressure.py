"""Six-component native NPT against LAMMPS and ideal-gas shear acceleration."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import ADP, Cell, LennardJones, State, StressNPT, TriclinicNPT, evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.anisotropic_pressure import fluid
from benchmarks.angular_metals import crystal,EV_PER_A3_TO_BAR
from benchmarks.native_physics import reference


def tilted(state,tilts):
    cell = Cell(state.cell.lengths,tilts)
    positions = np.array([cell.cartesian(state.cell.fractional(x)) for x in state.positions])
    return replace(state,positions=positions,cell=cell)


def compare(args,name,state,term,settings,commands,*,units='lj',temperature_scale=1.,pressure_scale=1.,dt=.002,steps=80):
    tf = settings.final_temperature if settings.final_temperature is not None else settings.temperature
    pf = settings.final_pressure if settings.final_pressure is not None else settings.pressure
    if isinstance(settings,StressNPT) or settings.shear_axes != ('xy','xz','yz'):
        deviations = settings.deviatoric if isinstance(settings,StressNPT) else (0.,)*6
        target = ' '.join(f'{name} {(settings.pressure+dev if a < 3 else dev)*pressure_scale:.17g} '
                         f'{(pf+dev if a < 3 else dev)*pressure_scale:.17g} {settings.pdamp:.17g}'
                         for a,(name,dev) in enumerate(zip(('x','y','z','xy','xz','yz'),deviations))
                         if a < 3 or name in settings.shear_axes)
        target += ' scalexy no scalexz no scaleyz no'
    else:
        target = f'tri {settings.pressure*pressure_scale:.17g} {pf*pressure_scale:.17g} {settings.pdamp:.17g}'
    fix = (f'fix bath all npt temp {settings.temperature*temperature_scale:.17g} {tf*temperature_scale:.17g} {settings.tdamp:.17g} '
           f'{target} '
           f'tchain {settings.tchain} pchain {settings.pchain} tloop {settings.tloop} ploop {settings.ploop} '
           'fixedpoint 0 0 0 flip no'+
           (f' nreset {settings.reference_reset_steps}' if isinstance(settings,StressNPT) else ''))
    with TemporaryDirectory() as tmp:
        thermo,snapshots,cells = reference(Path(tmp),args.lmp,state,{},commands,dt,steps,
            fixes=['unfix integrate',fix,'compute bath_temperature all temp',
                   'compute_modify bath_temperature extra/dof 0',
                   'compute bath_pressure all pressure bath_temperature',
                   'fix_modify bath temp bath_temperature press bath_pressure'],units=units,record_cells=True)
    kwargs = dict(potentials=[term]) if isinstance(term,ADP) else dict(model=term)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        npt=settings,steps=steps,dt=dt,pressure=True,**kwargs))
    errors = np.zeros(8)
    for frame,row,atoms,cell in zip(frames,thermo,snapshots,cells):
        errors = np.maximum(errors,[np.max(abs(frame.positions-atoms[:,1:4])),
            np.max(abs(frame.velocities-atoms[:,4:7])),np.max(abs(frame.forces-atoms[:,7:10])),
            np.max(abs(frame.settings.box-cell.lengths)),
            np.max(abs(np.array(frame.settings.cell.tilts)-cell.tilts)),
            abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11]/pressure_scale))])
    if np.max(errors) > 5e-6:
        raise AssertionError(f'{name}: {errors}')
    # Distinguish force errors from the intentionally different time splitting.
    same_state = np.zeros(3)
    for index in (0,steps):
        atoms = snapshots[index]
        snapshot = replace(state,positions=atoms[:,1:4],velocities=atoms[:,4:7],cell=cells[index])
        result = evaluate(snapshot,[term],virial=True)
        kinetic = np.array([(np.array(state.masses)*atoms[:,4+a]*atoms[:,4+b]).sum()
                            for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
        same_state = np.maximum(same_state,[np.max(abs(np.array(result.forces)-atoms[:,7:10])),
            abs(result.energy-thermo[index,1]),
            np.max(abs((np.array(result.virial)+kinetic)/cells[index].volume-thermo[index,5:11]/pressure_scale))])
    if np.max(same_state) > 2e-8:
        raise AssertionError(f'{name} same-state force/energy/pressure: {same_state}')
    checkpoint = args.out/f'{name}-restart.npz'
    midpoint = steps//2
    save_checkpoint(checkpoint,frames[midpoint])
    for actual,expected in zip(restart(checkpoint,steps=steps-midpoint,pressure=True),frames[midpoint:]):
        for key in ('positions','velocities','forces'):
            np.testing.assert_array_equal(getattr(actual,key),getattr(expected,key))
        assert actual.settings.cell == expected.settings.cell
        assert actual.npt_rates == expected.npt_rates
        assert actual.extended_energy == expected.extended_energy
    row = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(errors[0]),
        max_velocity=float(errors[1]),max_force=float(errors[2]),max_box_length=float(errors[3]),
        max_box_tilt=float(errors[4]),max_potential_energy=float(errors[5]),max_kinetic_energy=float(errors[6]),
        max_pressure_tensor=float(errors[7]),initial_tilts=state.cell.tilts,
        final_tilts=frames[-1].settings.cell.tilts,exact_restart=True,
        same_state_max_force=float(same_state[0]),same_state_max_potential_energy=float(same_state[1]),
        same_state_max_pressure=float(same_state[2]),dt=dt)
    if frames[0].extended_energy is not None:
        row['max_extended_energy_drift_per_particle'] = max(abs(f.extended_energy-frames[0].extended_energy)
                                                          for f in frames)/len(state.ids)
    print(json.dumps(row),flush=True)
    return row


def ideal_gas():
    x = np.array([[.3,.4,.1],[2.,1.,1.]])
    v = np.array([[.1,1.,.7],[-.4,.1,-1.]])
    mass,box = np.array([1.,2.]),np.array([6.,7.,8.])
    settings = TriclinicNPT(1.,.001,.3,1.)
    moments = np.array([(mass*v[:,a]*v[:,b]).sum() for a,b in ((0,1),(0,2),(1,2))])
    expected = moments/(3*settings.pdamp**2)
    errors = []
    for dt in (.001,.0005):
        frame = list(periodic_md(x,v,box,masses=mass,npt=settings,dt=dt,steps=1))[-1]
        measured = 2*np.array(frame.settings.cell.tilts)/(box[[1,2,2]]*dt**2)
        errors.append(float(np.max(abs(measured-expected))))
    if errors[1] > errors[0]/3 or errors[1] > 2e-6:
        raise AssertionError(f'ideal-gas shear acceleration: {errors}')
    return dict(timesteps=[.001,.0005],expected_shear_acceleration=expected.tolist(),max_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,term = tilted(fluid(),(.6,-.4,.3)),LennardJones(epsilon=.3,cutoff_mode='force_shift')
    settings = TriclinicNPT(.8,.05,.3,1.)
    commands = ['pair_style lj/smooth/linear 2.5','pair_coeff * * .3 1']
    results = [compare(args,'lj',state,term,settings,commands)]
    refined = compare(args,'lj-refined',state,term,settings,commands,dt=.001,steps=160)
    if refined['max_box_tilt'] > results[0]['max_box_tilt']*.6:
        raise AssertionError('shear integration differences must shrink with timestep')
    results.append(refined)
    results.append(compare(args,'lj-chains',state,term,replace(settings,tchain=3,pchain=3,tloop=2,ploop=2),commands))
    ramp = replace(settings,final_temperature=1.1,final_pressure=.03,ramp_steps=80,tchain=3,pchain=3)
    results.append(compare(args,'lj-ramp',state,term,ramp,commands))
    path = (args.potentials/'Ni.adp').resolve()
    metal = ADP.from_file(path)
    nickel = tilted(crystal(metal,3.52),(.2,-.1,.15))
    settings = TriclinicNPT(300*8.617343e-5,100/EV_PER_A3_TO_BAR,.1,1.)
    results.append(compare(args,'nickel-adp',nickel,metal,settings,
        ['pair_style adp',f'pair_coeff * * "{path}" Ni',f'mass 1 {metal.masses[0]}'],
        units='metal',temperature_scale=1/8.617343e-5,pressure_scale=EV_PER_A3_TO_BAR,dt=.0002,steps=30))
    analytic = ideal_gas()
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,analytic_ideal_gas=analytic,
        conventions='LAMMPS fix npt tri; full 3N temperature; fixedpoint 0 0 0; flip no; zero target shear.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

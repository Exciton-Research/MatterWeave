"""Selected/coupled NPT: reference trajectories, MTK work and exact restart."""

import argparse
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,Cell,LennardJones,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference


def combinations_of_axes():
    for count in (1,2,3):
        for axes in combinations('xyz',count):
            for couple in ('none','xy','xz','yz','xyz'):
                if couple == 'none' or set(couple).issubset(axes):
                    yield axes,couple


def system(periodic=(True,True,True)):
    x = np.array([(3.+1.4*i,3.+1.4*j,3.+1.4*k) for i in range(2) for j in range(2) for k in range(2)])
    v = np.random.default_rng(741).normal(0.,.15,x.shape)
    return State(range(len(x)),[1.]*len(x),x,v,Cell((8.,9.,10.),periodic=periodic))


def compare(name,state,control,lmp,out,steps=12):
    model = LennardJones(cutoff=2.5)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,model=model,npt=control,
                             dt=.0002,steps=steps,pressure=True))
    commands = ['pair_style lj/cut 2.5','pair_coeff * * 1 1','pair_modify shift yes']
    tf = control.final_temperature if control.final_temperature is not None else control.temperature
    settings = f'fix integrate all npt temp {control.temperature} {tf} {control.tdamp}'
    for axis in control.axes:
        if control.axis_controls:
            start,stop,damp = control._axis_values['xyz'.index(axis)]
        else:
            start,stop,damp = control.pressure,control.pressure,control.pdamp
        settings += f' {axis} {start} {stop} {damp}'
    settings += (f' couple {control.couple} tchain {control.tchain} pchain {control.pchain}'
                 f' tloop {control.tloop} ploop {control.ploop} mtk '+('yes' if control.mtk else 'no')+' fixedpoint 0 0 0')
    fixes = ['unfix integrate',settings,'fix_modify integrate temp full press tensor']
    with TemporaryDirectory() as tmp:
        thermo,atoms,boxes = reference(Path(tmp),lmp,state,{},commands,.0002,steps,fixes=fixes,
                                      record_boxes=True,independent_thermo=True)
    maximum = np.zeros(7)
    same_force = 0.
    for frame,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        maximum = np.maximum(maximum,[np.max(abs(frame.positions-snapshot[:,1:4])),np.max(abs(frame.velocities-snapshot[:,4:7])),
            np.max(abs(frame.forces-snapshot[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11])),np.max(abs(frame.settings.box-box))])
        current = replace(state,positions=snapshot[:,1:4],velocities=snapshot[:,4:7],cell=Cell(box,periodic=state.cell.periodic))
        actual = evaluate(current,[model])
        same_force = max(same_force,float(np.max(abs(np.array(actual.forces)-snapshot[:,7:10]))))
    matched = not control.mtk or len(control.axes) == 3
    if same_force > 1e-10 or (matched and max(maximum) > 2e-10):
        raise AssertionError((name,maximum,same_force))
    middle = steps//2
    checkpoint = out/(name+'.npz')
    save_checkpoint(checkpoint,frames[middle])
    for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
        for attr in ('positions','velocities','forces','npt_rates'):
            np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
        np.testing.assert_array_equal(a.settings.box,b.settings.box)
        if a.extended_energy != b.extended_energy or a.pressure_tensor != b.pressure_tensor:
            raise AssertionError('inexact continuation')
    first,last = frames[0],frames[-1]
    for i,axis in enumerate('xyz'):
        if axis not in control.axes and first.settings.box[i] != last.settings.box[i]:
            raise AssertionError('inactive length changed')
    result = dict(case=name,axes=control.axes,couple=control.couple,mtk=control.mtk,frames=len(frames),
        matched_equations=matched,**{key:float(v) for key,v in zip(('raw_position','raw_velocity','raw_force','raw_energy',
           'raw_kinetic_energy','raw_pressure','raw_cell'),maximum)},same_state_force_error=same_force,exact_restart=True)
    if control.axis_controls:
        result.update(axis_controls=control.axis_controls,ramp_steps=control.ramp_steps)
    print(json.dumps(result),flush=True)
    return result


def conservation():
    x = np.array([(3.+i,3.+j,3.+k) for i in range(2) for j in range(2) for k in range(2)])
    v = np.random.default_rng(918).normal(0.,1.,x.shape)*np.array([.2,.5,1.])
    result = []
    for axes,couple in ((('x',),'none'),(('x','y'),'xy'),(('x','y','z'),'xy')):
        errors = []
        control = AxisNPT(.5,.01,.2,1.,axes=axes,couple=couple)
        for dt in (.004,.002,.001):
            frames = list(periodic_md(x,v,(8.,9.,10.),npt=control,dt=dt,steps=round(.1/dt)))
            errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
        ratios = [errors[i]/errors[i+1] for i in range(2)]
        if min(ratios) < 3.8:
            raise AssertionError('extended-energy convergence '+str((axes,errors)))
        result.append(dict(axes=axes,couple=couple,timesteps=[.004,.002,.001],max_energy_error=errors,refinement_ratios=ratios))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for axes,couple in combinations_of_axes():
        for mtk in (False,True):
            control = AxisNPT(.5,.01,.2,1.,axes=axes,couple=couple,mtk=mtk)
            records.append(compare(''.join(axes)+'-'+couple+'-mtk-'+str(int(mtk)),system(),control,args.lmp,args.out))
    for axes,couple,periodic in ((('x',),'none',(True,False,False)),(('x','y'),'xy',(True,True,False))):
        control = AxisNPT(.5,.01,.2,1.,axes=axes,couple=couple,mtk=False,tchain=3,pchain=2,tloop=2,ploop=2)
        records.append(compare('partial-periodic-'+''.join(axes),system(periodic),control,args.lmp,args.out))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        energy_convergence=conservation(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial base NPT',
        conventions='Unmodified reference. Controlled axes and pressure coupling use a shared target/damping, origin fixedpoint and all 3*N translational degrees of freedom. Match trajectories with MTK disabled or all three axes selected. For partial-axis MTK, native uses total translational kinetic work/(3*N) and rate trace/(3*N), preserving continuous extended-energy balance. Source fix nh uses selected diagonal kinetic work/(active_axis_count*N) and rate trace/(active_axis_count*N), so raw trajectory differences are retained. Same-state force checks distinguish this integration convention from force-law differences. Piston thermostat counts follow the reference: one for couple xyz, otherwise the number of active lengths. Exact continuation is checked on all 30 trajectories.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

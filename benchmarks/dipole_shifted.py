"""Full shifted-force polar-fluid model and typed quadratic-shift LJ validation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import DipoleShiftedForce,LennardJones,LennardJonesMixture,Cell,NoseHoover,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.npt import IsotropicNPT
from matterweave.pressure import pressure_tensor
from benchmarks.dipoles import system,reference,snapshot,aligned_state


def compare(name,state,term,lj,lmp,out,*,steps=0,nvt=None,npt=None):
    terms = [term]+([lj] if lj is not None else [])
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),lmp,state,term,.002,steps,nvt=nvt,npt=npt,shifted=True,lj=lj)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        charges=state.charges,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
        potentials=terms,dt=.002,steps=steps,pressure=True,nvt=nvt,npt=npt))
    errors,same = np.zeros(7),np.zeros(4)
    for frame,row,points,cell in zip(frames,thermo,atoms,cells):
        current = snapshot(frame,state)
        errors = np.maximum(errors,[np.max(abs(frame.positions-points[:,1:4])),np.max(abs(frame.forces-points[:,7:10])),
            np.max(abs(frame.torques-points[:,16:19])),abs(frame.potential_energy-row[1]),
            np.max(abs(np.array(term.space_dipoles(current))-points[:,10:13])),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11])),np.max(abs(np.array(current.cell.vectors)-cell.vectors))])
        matched = aligned_state(state,term,points,cell)
        actual = evaluate(matched,terms,virial=True)
        same = np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.array(actual.forces)-points[:,7:10])),
            np.max(abs(np.array(actual.torques)-points[:,16:19])),np.max(abs(np.array(pressure_tensor(matched,actual))-row[5:11]))])
    if max(same) > 2e-13 or max(errors) > 2e-6:
        raise AssertionError(f'{name}: trajectory {errors}; same-state {same}')
    result = dict(case=name,particles=len(state.ids),frames=len(frames),
        **{'max_'+key:float(x) for key,x in zip(('position','force','torque','energy','dipole','pressure_tensor','cell'),errors)},
        **{'same_state_'+key:float(x) for key,x in zip(('energy','force','torque','pressure_tensor'),same)})
    if steps:
        path = out/(name+'.npz')
        middle = steps//2
        save_checkpoint(path,frames[middle])
        for a,b in zip(restart(path,steps=steps-middle,pressure=True),frames[middle:]):
            for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            assert a.potential_energy == b.potential_energy and a.extended_energy == b.extended_energy
        result['exact_restart'] = True
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,pair = system()
    term = DipoleShiftedForce(pair.cutoff,pair.dipoles)
    results = []
    cases = [('mixed',state,term,None),('pure-dipoles',replace(state,charges=[0.]*len(state.ids)),term,None),
             ('charges-only',state,replace(term,dipoles=((1,0.,0.,0.),(2,0.,0.,0.))),None),
             ('dielectric',state,replace(term,dielectric=2.3),None)]
    lj = LennardJones(.2,2.2,4.5,cutoff_mode='quadratic_shift')
    cases.append(('full-lj-dipoles',state,term,lj))
    cases.append(('pair-coulomb-cutoffs-and-scales',state,
        replace(term,coefficients=((1,1,4.1,.8),(2,2,4.5,1.2),(1,2,4.2,.6))),lj))
    for mode in ('geometric','arithmetic','sixthpower'):
        mixed = LennardJonesMixture([(1,1,.15,2.1,4.1),(2,2,.25,2.3,4.5)],mix=mode,cutoff_mode='quadratic_shift')
        cases.append(('lj-mixture-'+mode,state,term,mixed))
    for name,initial,model,lj_model in cases:
        results.append(compare(name,initial,model,lj_model,args.lmp,args.out))
    for mode in ('nve','nvt','npt'):
        initial = replace(state,cell=Cell(state.cell.lengths)) if mode == 'npt' else state
        options = dict(nvt=NoseHoover(.1,.3)) if mode == 'nvt' else dict(npt=IsotropicNPT(.1,.0001,.3,2.)) if mode == 'npt' else {}
        results.append(compare('full-'+mode,initial,term,lj,args.lmp,args.out,steps=4,**options))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='13 Nov 2026, revision 06428256f980b63d014d81b9ad973a6141976a1b, serial DIPOLE',
        comparisons=results,conventions='Native DipoleShiftedForce plus quadratic-shift Lennard-Jones matches lj/sf/dipole/sf. Unit tests provide high-precision independent radial formulas and cutoff limits. Reference dipole DLM versus quaternion rotation and full-temperature versus translational rigid MTK corrections are retained in trajectory differences.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

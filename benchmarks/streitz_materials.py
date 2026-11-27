"""Slater charge fixes, Streitz energies/forces and imported oxide systems."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import (StreitzMintmire,SlaterQEq,EAM,State,Cell,evaluate,read_lammps_data,
                         NoseHoover,TriclinicNPT)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.neighbors import neighbor_pairs
from benchmarks.native_physics import reference
from benchmarks.reaxff_materials import derivative_error


PRESSURE = 1602176.5
MASS = 1.0364269e-4


def cluster():
    return State(range(4),np.array([26.981539,15.9994]*2)*MASS,
        [(5.,5.,5.),(6.9,5.2,5.1),(5.3,7.2,5.7),(7.6,7.3,5.4)],
        [(0.,.01,0.),(.01,0.,0.),(0.,0.,.01),(-.01,0.,0.)],Cell([26.]*3,[.3,-.2,.1]),types=[1,2,1,2])


def commands(term,path,eam_path=None):
    pair = f'coul/streitz {term.cutoff} {term.summation} {term.alpha} {term.taper_width}'
    if eam_path is None:
        return ['pair_style '+pair,f'pair_coeff * * "{path}" Al O']
    return ['pair_style hybrid/overlay '+pair+' eam/alloy',f'pair_coeff * * coul/streitz "{path}" Al O',
            f'pair_coeff * * eam/alloy "{eam_path}" Al O']


def fixed_reference(state,term,path,lmp,eam_path=None):
    with TemporaryDirectory() as tmp:
        return reference(Path(tmp),lmp,state,{},commands(term,path,eam_path),1e-5,0,units='metal',charges=True)


def slater_fix(name,state,term,lmp):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/'charge.params'
        path.write_text('\n'.join(f'{label} {chi} {eta} 0 {zeta} {core}' for label,chi,eta,zeta,core in term.coefficients)+'\n')
        extra = '' if term.summation == 'cut' else f' {term.summation} {term.taper_width}'
        lines = [f'pair_style zero {term.cutoff}','pair_coeff * *',
            f'fix charge all qeq/slater 1 {term.cutoff} 1e-14 2000 "{path}" alpha {term.alpha}{extra}']
        _,atoms = reference(root,lmp,state,{},lines,1e-5,0,units='metal',charges=True)
    result = evaluate(state,[term])
    charge = float(np.max(abs(np.array(result.charges)-atoms[0][:,10])))
    derivative = derivative_error(state,term)
    if charge > 2e-10 or derivative > 1e-7:
        raise AssertionError((name,charge,derivative))
    return dict(case=name,particles=len(state.ids),charge_error=charge,energy_derivative_error=derivative)


def reference_energy_minimum(state,term,path,lmp):
    n = len(state.ids)
    matrix,rhs = np.zeros((n+1,n+1)),np.zeros(n+1)
    positive = []
    for i in range(n):
        q = np.zeros(n)
        q[i] = 1.
        plus = fixed_reference(replace(state,charges=q),term,path,lmp)[0][0,1]
        minus = fixed_reference(replace(state,charges=-q),term,path,lmp)[0][0,1]
        positive.append(plus)
        matrix[i,i] = plus+minus
        rhs[i] = -.5*(plus-minus)
        matrix[i,n] = matrix[n,i] = 1.
    for i in range(n):
        for j in range(i):
            q = np.zeros(n)
            q[i] = q[j] = 1.
            energy = fixed_reference(replace(state,charges=q),term,path,lmp)[0][0,1]
            matrix[i,j] = matrix[j,i] = energy-positive[i]-positive[j]
    expected = np.linalg.solve(matrix,rhs)[:n]
    actual = term.equilibrate(state)
    error = float(np.max(abs(expected-actual)))
    if error > 2e-12:
        raise AssertionError('reference-energy charge minimum '+str(error))
    return dict(particles=n,charge_error=error,expected_charges=expected.tolist(),native_charges=list(actual))


def compare(name,state,term,path,lmp,out,steps=0,eam_path=None,check_derivative=True,**bath):
    potentials = [term]+([EAM.from_setfl(eam_path,type_elements=((1,'Al'),(2,'O')))] if eam_path else [])
    started = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        charges=state.charges,potentials=potentials,dt=1e-5,steps=steps,pressure=True,**bath))
    elapsed = perf_counter()-started
    maximum,raw = np.zeros(3),np.zeros(2)
    for frame in frames:
        cell = frame.settings.cell or Cell(frame.settings.box)
        current = State(state.ids,state.masses,frame.positions,np.zeros_like(frame.velocities),cell,
                        types=state.types,charges=frame.charges)
        thermo,atoms = fixed_reference(current,term,path,lmp,eam_path)
        actual = evaluate(current,[replace(term,equilibrate_charges=False)]+potentials[1:],virial=True)
        offset = np.zeros_like(frame.positions)
        work = np.zeros((3,3))
        slope = -erfc(term.alpha*term.cutoff)/term.cutoff**2-2*term.alpha/sqrt(pi)*exp(-(term.alpha*term.cutoff)**2)/term.cutoff
        for i,j,delta,squared in neighbor_pairs(current,term.cutoff):
            force = term.coupling*current.charges[i]*current.charges[j]*slope/sqrt(squared)*np.array(delta)
            offset[i] += force
            offset[j] -= force
            work += np.outer(delta,force)
        upper = work[(0,1,2,0,0,1),(0,1,2,1,2,2)]/cell.volume
        energy = abs(actual.energy-thermo[0,1])
        force = np.max(abs(np.array(actual.forces)-(atoms[0][:,7:10]-offset)))
        pressure = np.max(abs(np.array(actual.virial)/cell.volume-(thermo[0,5:11]/PRESSURE-upper)))
        maximum = np.maximum(maximum,[energy,force,pressure])
        raw = np.maximum(raw,[np.max(abs(np.array(actual.forces)-atoms[0][:,7:10])),np.max(abs(np.array(actual.virial)/cell.volume-thermo[0,5:11]/PRESSURE))])
    derivative = derivative_error(state,term) if check_derivative else None
    if maximum[0] > 2e-7 or maximum[1] > 2e-8 or maximum[2] > 1e-9 or (derivative is not None and derivative > 1e-7):
        raise AssertionError((name,maximum,raw,derivative))
    exact = None
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for attr in ('positions','velocities','forces','charges','npt_rates'):
                np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
            if a.potential_energy != b.potential_energy or a.pressure_tensor != b.pressure_tensor or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact continuation')
        exact = True
    result = dict(case=name,particles=len(state.ids),frames=len(frames),max_energy=float(maximum[0]),
        corrected_force_error=float(maximum[1]),corrected_pressure_error=float(maximum[2]),
        raw_reference_force_difference=float(raw[0]),raw_reference_pressure_difference=float(raw[1]),
        energy_derivative_error=derivative,native_trajectory_seconds=elapsed,exact_restart=exact)
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True,help='unmodified serial KSPACE/QEQ/MANYBODY reference')
    parser.add_argument('--lammps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--skip-full-system',action='store_true')
    args = parser.parse_args()
    root,out = args.lammps.resolve(),args.out
    out.mkdir(parents=True,exist_ok=True)
    path = root/'potentials/AlO.streitz'
    eam = root/'potentials/AlO.eam.alloy'
    data = root/'examples/streitz/data.streitz'
    term = StreitzMintmire.from_file(path,cutoff=8.)
    state = cluster()
    fixes,comparisons,minima = [],[],[]
    for mode in SlaterQEq.summations:
        for width in ((0.,) if mode == 'cut' else (0.,2.,7.)):
            p = SlaterQEq.from_file(path,cutoff=8.,alpha=.3,summation=mode,taper_width=width)
            fixes.append(slater_fix('qeq-slater-'+mode+'-'+str(width),state,p,args.lmp))
    for mode in ('wolf','dsf'):
        for width in (0.,2.,7.):
            p = replace(term,summation=mode,taper_width=width)
            minima.append(reference_energy_minimum(state,p,path,args.lmp))
            comparisons.append(compare(mode+'-taper-'+str(width),state,p,path,args.lmp,out))
    term = replace(term,taper_width=2.)
    for ensemble,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.025,.001))),('npt',dict(npt=TriclinicNPT(.025,0.,.001,.01)))):
        comparisons.append(compare('al-o-'+ensemble,state,term,path,args.lmp,out,6,eam_path=eam,**bath))
    imported = read_lammps_data(data,atom_style='charge',mass_by_type=((1,26.981539),(2,15.9994))).state
    imported = replace(imported,masses=np.array(imported.masses)*MASS)
    if not args.skip_full_system:
        full_term = replace(term,cutoff=12.)
        comparisons.append(compare('full-alumina-2160',imported,full_term,path,args.lmp,out,eam_path=eam,check_derivative=False))
    ga_path = root/'potentials/GaN.streitz'
    ga = StreitzMintmire.from_file(ga_path,cutoff=8.,type_elements=((1,'Ga'),(2,'N')))
    for mode in ga.summations:
        fixes.append(slater_fix('gan-qeq-slater-'+mode,state,SlaterQEq(ga.coefficients,cutoff=8.,alpha=.3,summation=mode,taper_width=2.),args.lmp))
    result = dict(python=platform.python_version(),numpy=np.__version__,slater_charge_fixes=fixes,
        reference_energy_minima=minima,comparisons=comparisons,
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,eam,data,ga_path)},
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial QEQ/KSPACE/MANYBODY',
        conventions='Unmodified reference. SlaterQEq reproduces fix qeq/slater charge equations; StreitzMintmire minimizes the actual coul/streitz pair energy, whose cutoff corrections differ from that fix. Independent reference-energy sampling recovers the complete quadratic minimum. Source wolf_sum and fennell_sum subtract dwoself from their point-Coulomb derivative beyond the derivative of reported energy. Record raw differences and correct the known extra pair force k*q_i*q_j*point_derivative(cutoff)*delta/r for conservative force comparisons. EAM composition uses the supplied AlO.eam.alloy. Full supplied 2160-atom alumina is a static energy/force/pressure check, not a long trajectory.')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

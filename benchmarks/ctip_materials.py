"""CTIP soft-bound minima, source erfc conventions and Ni/O material runs."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import erfc,exp,fsum,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import CTIP,EAM,State,Cell,evaluate,read_lammps_data,NoseHoover,TriclinicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.neighbors import neighbor_pairs
from benchmarks.native_physics import reference
from benchmarks.reaxff_materials import derivative_error
from benchmarks.streitz_materials import PRESSURE,MASS


def cluster():
    return State(range(4),np.array([58.6934,15.9994]*2)*MASS,
        [(5.,5.,5.),(6.9,5.2,5.1),(5.3,7.2,5.7),(7.6,7.3,5.4)],
        [(0.,.01,0.),(.01,0.,0.),(0.,0.,.01),(-.01,0.,0.)],Cell([26.]*3,[.3,-.2,.1]),types=[1,2,1,2])


def erfc_difference(x):
    t = 1./(1.+.3275911*x)
    approximation = t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
    return approximation-erfc(x)


def source_offset(state,term):
    # Source energies use the polynomial erfc, while source force shifts
    # use the exact-erfc derivative formula evaluated with that approximation.
    c,k = term.cutoff,term.coupling
    dc = erfc_difference(term.alpha*c)
    energy = [-1.5*k*dc/c*fsum(q*q for q in state.charges)]
    forces = np.zeros((len(state.ids),3))
    tensor = np.zeros((3,3))
    for i,j,delta,squared in neighbor_pairs(state,c):
        r = sqrt(squared)
        dr = r-c
        error = erfc_difference(term.alpha*r)
        product = k*state.charges[i]*state.charges[j]
        energy.append(product*(error/r-dc/c+dr*dc/c**2-dr*dr*dc/c**3))
        derivative = product*(-error/r**2+dc/c**2-2*dr*dc/c**3)
        force = -derivative/r*np.array(delta)
        forces[i] += force
        forces[j] -= force
        tensor += np.outer(delta,force)
    return fsum(energy),forces,tensor[(0,1,2,0,0,1),(0,1,2,1,2,2)]


def reference_at(state,term,path,lmp,eam_path=None,charge_fix=False):
    pair = f'coul/ctip {term.alpha:.17g} {term.cutoff:.17g}'
    commands = ['pair_style '+pair,f'pair_coeff * * "{path}" Ni O']
    if eam_path:
        commands = ['pair_style hybrid/overlay '+pair+' eam/fs',f'pair_coeff * * coul/ctip "{path}" Ni O',
                    f'pair_coeff * * eam/fs "{eam_path}" Ni O']
    if charge_fix:
        commands += [f'fix charge all qeq/ctip 1 {term.cutoff} 1e-14 2000 coul/ctip cdamp {term.alpha} maxrepeat 100']
    with TemporaryDirectory() as tmp:
        return reference(Path(tmp),lmp,state,{},commands,1e-5,0,units='metal',charges=True)


def compare(name,state,term,path,lmp,out,steps=0,eam_path=None,check_derivative=True,**bath):
    potentials = [term]+([EAM.from_fs(eam_path,type_elements=((1,'Ni'),(2,'O')))] if eam_path else [])
    started = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        charges=state.charges,potentials=potentials,dt=1e-5,steps=steps,pressure=True,**bath))
    elapsed = perf_counter()-started
    maximum,raw = np.zeros(3),np.zeros(3)
    for frame in frames:
        cell = frame.settings.cell or Cell(frame.settings.box)
        current = State(state.ids,state.masses,frame.positions,np.zeros_like(frame.velocities),cell,
                        types=state.types,charges=frame.charges)
        thermo,atoms = reference_at(current,term,path,lmp,eam_path)
        actual = evaluate(current,[replace(term,equilibrate_charges=False)]+potentials[1:],virial=True)
        offset,force,tensor = source_offset(current,term)
        maximum = np.maximum(maximum,[abs(actual.energy-(thermo[0,1]-offset)),
            np.max(abs(np.array(actual.forces)-(atoms[0][:,7:10]-force))),
            np.max(abs(np.array(actual.virial)/cell.volume-(thermo[0,5:11]/PRESSURE-tensor/cell.volume)))])
        raw = np.maximum(raw,[abs(actual.energy-thermo[0,1]),np.max(abs(np.array(actual.forces)-atoms[0][:,7:10])),
                              np.max(abs(np.array(actual.virial)/cell.volume-thermo[0,5:11]/PRESSURE))])
    derivative = derivative_error(state,term) if check_derivative else None
    if maximum[0] > 2e-7 or maximum[1] > 2e-8 or maximum[2] > 1e-9 or (derivative is not None and derivative > 1e-7):
        raise AssertionError((name,maximum,raw,derivative))
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for attr in ('positions','velocities','charges','forces','npt_rates'):
                np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
            if a.potential_energy != b.potential_energy or a.pressure_tensor != b.pressure_tensor or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact checkpoint continuation')
    result = dict(case=name,particles=len(state.ids),frames=len(frames),corrected_energy_error=float(maximum[0]),
        corrected_force_error=float(maximum[1]),corrected_pressure_error=float(maximum[2]),
        raw_reference_energy_difference=float(raw[0]),raw_reference_force_difference=float(raw[1]),
        raw_reference_pressure_difference=float(raw[2]),energy_derivative_error=derivative,
        native_trajectory_seconds=elapsed,exact_restart=True if steps else None)
    print(json.dumps(result),flush=True)
    return result


def reference_minimum(state,term,path,lmp):
    # Original Ni/O charges at these small configurations are within the
    # stock bounds. Sampling within the bounds recovers the base Hessian
    # without accidentally fitting the outside-bound penalty branches.
    n = len(state.ids)
    center = np.array([.4 if t == 1 else -.4 for t in state.types])
    h = .01
    matrix,rhs = np.zeros((n+1,n+1)),np.zeros(n+1)
    def energy(q):
        fixed = replace(state,charges=q)
        value = reference_at(fixed,term,path,lmp)[0][0,1]
        return value-source_offset(fixed,term)[0]
    baseline = energy(center)
    gradient = np.zeros(n)
    forward = []
    for i in range(n):
        delta = np.zeros(n)
        delta[i] = h
        plus,minus = energy(center+delta),energy(center-delta)
        gradient[i] = (plus-minus)/(2*h)
        matrix[i,i] = (plus+minus-2*baseline)/h**2
        forward.append(plus)
    for i in range(n):
        for j in range(i):
            delta = np.zeros(n)
            delta[i] = delta[j] = h
            matrix[i,j] = matrix[j,i] = (energy(center+delta)-forward[i]-forward[j]+baseline)/h**2
    rhs[:n] = -gradient+matrix[:n,:n]@center
    matrix[:n,n],matrix[n,:n] = 1.,1.
    expected = np.linalg.solve(matrix,rhs)[:n]
    solution = term.solve(state)
    error = float(np.max(abs(expected-solution.charges)))
    if error > 2e-9:
        raise AssertionError('source-energy minimum '+str(error))
    return dict(particles=n,charge_error=error,expected_charges=expected.tolist(),native_charges=list(solution.charges))


def charge_fix_diagnostic(state,term,path,lmp):
    # Start inside the unpenalized intervals, away from branch boundaries.
    initial = replace(state,charges=[.4 if t == 1 else -.4 for t in state.types])
    _,atoms = reference_at(initial,term,path,lmp,charge_fix=True)
    actual = term.solve(initial)
    original = replace(initial,charges=atoms[0][:,10])
    native = replace(initial,charges=actual.charges)
    return dict(particles=len(state.ids),raw_charge_difference=float(np.max(abs(atoms[0][:,10]-actual.charges))),
        native_residual=actual.residual,native_cycles=actual.cycles,
        source_charges_in_native_energy=evaluate(original,[replace(term,equilibrate_charges=False)]).energy,
        native_minimum_energy=evaluate(native,[replace(term,equilibrate_charges=False)]).energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True,help='unmodified serial EXTRA-PAIR/QEQ/MANYBODY reference')
    parser.add_argument('--lammps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--skip-full-system',action='store_true')
    args = parser.parse_args()
    root,out = args.lammps.resolve(),args.out
    out.mkdir(parents=True,exist_ok=True)
    path,eam,data = [root/'potentials'/name for name in ('NiO.ctip','NiO.eam.fs')]+[root/'examples/streitz/data.ctip']
    term,state = CTIP.from_file(path,cutoff=8.),cluster()
    comparisons = []
    for name,charges in (('fixed-interior',(.5,-.5,.7,-.7)),('fixed-outside-bounds',(2.5,-2.5,-.3,.3)),('fixed-boundaries',(0.,0.,2.,-2.))):
        comparisons.append(compare(name,replace(state,charges=charges),replace(term,equilibrate_charges=False),path,args.lmp,out))
    for alpha in (0.,.1,.3,.8):
        comparisons.append(compare('damping-'+str(alpha),state,replace(term,alpha=alpha),path,args.lmp,out))
    minimum = reference_minimum(state,term,path,args.lmp)
    diagnostic = [charge_fix_diagnostic(state,replace(term,alpha=a),path,args.lmp) for a in (.1,.3)]
    for ensemble,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.025,.001))),('npt',dict(npt=TriclinicNPT(.025,0.,.001,.01)))):
        comparisons.append(compare('ni-o-'+ensemble,state,term,path,args.lmp,out,6,eam_path=eam,**bath))
    # Synthetic narrow bounds exercise the nonlinear solver across penalty
    # branches; these modified parameters are a numerical test, not a fit.
    narrow = replace(term,coefficients=tuple(row[:4]+((0.,.1,30.) if row[0] == 1 else (-.05,0.,40.)) for row in term.coefficients))
    narrow_path = out/'synthetic-narrow.ctip'
    narrow_path.write_text('\n'.join(f'{element} {chi} {eta} {gamma} 0 0 {low} {high} {omega}' for element,(_,chi,eta,gamma,low,high,omega)
        in zip(('Ni','O'),narrow.coefficients))+'\n')
    comparisons.append(compare('synthetic-active-penalties',state,narrow,narrow_path,args.lmp,out,4))
    if not args.skip_full_system:
        full = read_lammps_data(data,atom_style='charge').state
        full = replace(full,masses=np.array(full.masses)*MASS)
        comparisons.append(compare('full-nio-1728',full,replace(term,cutoff=12.),path,args.lmp,out,eam_path=eam,check_derivative=False))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        reference_energy_minimum=minimum,source_charge_fix_diagnostic=diagnostic,
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,eam,data)},
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial EXTRA-PAIR/QEQ/MANYBODY',
        conventions='Unmodified reference. Native CTIP uses math.erf/erfc and the exact second-derivative shifted reported pair energy. Source energies use the five-coefficient Ewald erfc approximation and source forces use the exact-erfc derivative formula with that approximation substituted. Record raw errors and the separately computed polynomial-erfc energy/force/work offsets. Reconstruct the native charge minimum independently from offset-corrected reference energies sampled within unpenalized charge intervals. Source qeq/ctip divides its cutoff erfc by cutoff once before assembling pair shifts, unlike pair coul/ctip: preserve raw source charge-fix differences and native energy decrease as diagnostics. The full supplied 1728-atom NiO crystal uses native variable charges plus EAM/FS in a static comparison. Synthetic narrow bounds are numerical solver tests, not a material fit.')
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

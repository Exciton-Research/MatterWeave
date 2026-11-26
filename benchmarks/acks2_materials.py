"""Native ACKS2, dissociation, reactive water and original/matched references."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import ACKS2,Cell,ReaxFF,State,evaluate,read_lammps_data,NoseHoover,TriclinicNPT
from benchmarks.native_physics import reference,write_data
from benchmarks.reaxff_materials import compare,MASS
from benchmarks.reaxff_materials import derivative_error


def molecule(term,*,dimer=False,stretch=.96):
    x = [(6.,6.,6.),(6.+stretch,6.,6.),(5.76,6.93,6.)]
    types,masses = [1,2,2],[15.9994,1.008,1.008]
    if dimer:
        x += [(8.8,6.15,6.05),(9.1,7.,6.1),(9.5,5.5,6.1)]
        types += [1,2,2]
        masses += [15.9994,1.008,1.008]
    return State(range(len(x)),np.array(masses)*MASS,x,np.zeros((len(x),3)),Cell([26.]*3,[.3,-.2,.1]),types=types)


def original_reference(state,term,path,lmp):
    commands = ['pair_style reaxff NULL',f'pair_coeff * * "{path}" O H',
                'fix charge all acks2/reaxff 1 0.0 10.0 1e-28 reaxff maxiter 2000']
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),lmp,state,{},commands,.02,0,units='real',charges=True)
    rows = []
    for label,element in term.type_elements:
        a = term._parameters.atoms[term.elements.index(element)]
        rows.append((label,*(a[key] for key in ('chi','eta','gamma','bcut_acks2'))))
    source_convention = ACKS2(tuple(rows),term.parameters[34],cutoff=term.cutoff,tolerance=1e-13)
    source_charges = source_convention.equilibrate(state)
    fixed = replace(term,equilibrate_charges=False)
    actual = evaluate(replace(state,charges=source_charges),[fixed],virial=True)
    errors = [np.max(abs(np.array(source_charges)-atoms[0][:,10])),abs(actual.energy-thermo[0,1]),
              np.max(abs(np.array(actual.forces)-atoms[0][:,7:10])),
              np.max(abs(np.array(actual.virial)/state.cell.volume-thermo[0,5:11]/68568.415))]
    if errors[0] > 2e-10 or max(errors[1:]) > 2e-7:
        raise AssertionError('unmodified reference '+str(errors))
    return dict(particles=len(state.ids),source_convention_charge_error=float(errors[0]),
        fixed_charge_energy_error=float(errors[1]),fixed_charge_force_error=float(errors[2]),
        fixed_charge_pressure_error=float(errors[3]),
        variational_vs_source_charge_difference=float(np.max(abs(np.array(term.equilibrate(state))-atoms[0][:,10]))))


def weak_bond_diagnostic(state,term,path,lmp):
    n = len(state.ids)
    matrix,rhs = np.zeros((2*n+2,2*n+2)),np.zeros(2*n+2)
    rows = [term._parameters.atoms[term._labels[label]] for label in state.types]
    for i,a in enumerate(rows):
        matrix[i,i],rhs[i] = a['eta'],-a['chi']
        matrix[i,n+i] = matrix[n+i,i] = 1.
        matrix[i,2*n+1] = matrix[2*n+1,i] = 1.
        matrix[n+i,2*n] = matrix[2*n,n+i] = 1.
    for i in range(n):
        for j in range(i):
            a,b = rows[i],rows[j]
            r = np.linalg.norm(state.displacement(i,j))
            t = r/term.cutoff
            taper = 1.-35.*t**4+84.*t**5-70.*t**6+20.*t**7
            matrix[i,j] = matrix[j,i] = 332.06371/23.02*taper/(r**3+(a['gamma']*b['gamma'])**-1.5)**(1./3.)
            t = r/(.5*(a['bcut_acks2']+b['bcut_acks2']))
            weight = term.parameters[34]*t**3*(1.-t)**6 if t < 1. else 0.
            matrix[n+i,n+j] = matrix[n+j,n+i] = weight
            matrix[n+i,n+i] -= weight
            matrix[n+j,n+j] -= weight
    dense = np.linalg.solve(matrix,rhs)
    commands = ['pair_style reaxff NULL',f'pair_coeff * * "{path}" O H',
                'fix charge all acks2/reaxff 1 0.0 10.0 1e-14 reaxff maxiter 2000']
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),lmp,state,{},commands,.02,0,units='real',charges=True)
    solution = term.solve(state)
    actual = evaluate(state,[term])
    native = np.max(abs(np.array(solution.charges)-dense[:n]))
    derivative = derivative_error(state,term)
    if native > 2e-13 or derivative > 1e-5:
        raise AssertionError('independent weak-bond solution '+str((native,derivative)))
    return dict(oh_distance=float(np.linalg.norm(state.displacement(0,1))),native_vs_dense_charge=float(native),
        reference_vs_dense_charge=float(np.max(abs(atoms[0][:,10]-dense[:n]))),
        native_residual=solution.residual,energy_derivative_error=derivative,
        raw_reference_energy_error=abs(actual.energy-thermo[0,1]),
        raw_reference_force_error=float(np.max(abs(np.array(actual.forces)-atoms[0][:,7:10]))))


def full_energy_components(state,term,path,lmp):
    from math import fsum
    native = term.energy_components(state)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root/'system.data',state,{})
        lines = ['units real','atom_style full','read_data system.data','pair_style reaxff NULL',
            f'pair_coeff * * "{path}" O H','fix charge all acks2/reaxff 1 0 10 1e-28 reaxff maxiter 2000',
            'compute terms all pair reaxff','compute potential all pe','thermo_style custom step pe',
            'thermo_modify norm no format float %.17g','run 0',
            'print "$(c_potential:%.17g)" file potential',
            'print "'+' '.join('$(c_terms['+str(k)+']:%.17g)' for k in range(1,15))+'" file components']
        (root/'in.run').write_text('\n'.join(lines)+'\n')
        result = subprocess.run([lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=60)
        if result.returncode:
            raise RuntimeError(result.stdout[-5000:]+result.stderr)
        values = list(map(float,(root/'components').read_text().split()))
        reported = float((root/'potential').read_text())
    matched = [native['bond'],native['overcoordination']+native['undercoordination'],native['lone_pair'],0.,
        native['valence'],native['penalty'],native['conjugation3'],native['hydrogen_bond'],native['torsion'],
        native['conjugation4'],native['vdw'],native['coulomb']+native['acks2_kinetic'],0.,
        native['polarization']+native['acks2_coupling']]
    error = max(abs(a-b) for a,b in zip(matched,values))
    if error > 5e-8:
        raise AssertionError('full-system component energy '+str(error))
    return dict(native_components=native,reference_components=values,native_total=fsum(native.values()),
        reference_component_total=fsum(values),reference_reported_total=reported,
        max_component_error=error,reference_reduction_difference=reported-fsum(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True,help='unmodified serial REAXFF reference')
    parser.add_argument('--matched-lmp',required=True,help='isolated reference with documented solver constant patch')
    parser.add_argument('--lammps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--skip-full-system',action='store_true',help='omit the 3000-atom static case')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root = args.lammps.resolve()
    path = root/'examples/reaxff/water/acks2_ff.water'
    data = root/'examples/reaxff/water/data.water'
    term = ReaxFF.from_file(path,type_elements=((1,'O'),(2,'H')),charge_method='acks2',tolerance=1e-12,max_iterations=1000)
    results = []
    for distance in (.96,1.5,2.5,3.,3.5,4.5,5.5):
        state = molecule(term,stretch=distance)
        results.append(compare('oh-distance-'+str(distance),state,term,path,args.matched_lmp,args.out))
    state = molecule(term,dimer=True)
    results.append(compare('water-dimer-nve',state,term,path,args.matched_lmp,args.out,6))
    results.append(compare('water-dimer-nvt',state,term,path,args.matched_lmp,args.out,6,nvt=NoseHoover(.5,10.)))
    results.append(compare('water-dimer-npt',state,term,path,args.matched_lmp,args.out,6,npt=TriclinicNPT(.5,.0001,10.,100.)))
    imported = read_lammps_data(data,atom_style='charge').state
    count = 96
    # The supplied file orders O,H,H per molecule. Keep its first 32 whole
    # molecules in the original periodic cell and report the subset explicitly.
    if tuple(imported.types[:count]) != (1,2,2)*(count//3):
        raise AssertionError('expected complete water molecules in input order')
    fields = {key:getattr(imported,key)[:count] for key in ('ids','positions','velocities','masses','types','charges')}
    fields['masses'] = np.array(fields['masses'])*MASS
    state = replace(imported,**fields)
    results.append(compare('imported-32-water-molecules',state,term,path,args.matched_lmp,args.out,4))
    unmodified = [original_reference(molecule(term),term,path,args.lmp),original_reference(state,term,path,args.lmp)]
    weak = [weak_bond_diagnostic(molecule(term,stretch=r),term,path,args.matched_lmp) for r in (3.,3.5,4.5,5.5)]
    peak_memory = None
    component_diagnostic = None
    if not args.skip_full_system:
        full = replace(imported,masses=np.array(imported.masses)*MASS)
        result = compare('full-1000-water-molecules-static',full,replace(term,tolerance=1e-11),path,
                         args.matched_lmp,args.out,check_derivative=False,energy_relative_tolerance=2e-12)
        result['native_charge_tolerance'] = 1e-11
        results.append(result)
        component_diagnostic = full_energy_components(full,replace(term,tolerance=1e-11),path,args.matched_lmp)
        try:
            import resource
            peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except ImportError:
            pass
    # Independent two-site quadratic minimum, including vanishing charge on
    # dissociation. These values use only standalone native ACKS2, without
    # any reactive force-field contributions or reference executable.
    standalone = ACKS2(((1,3.,25.,1.,4.),(2,7.,28.,1.2,4.)),500.,cutoff=8.)
    analytic = []
    for r in (2.,3.,3.9,3.99,3.999,3.999999,4.,5.):
        t = r/8.
        taper = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
        j = 14.4*taper/(r**3+1.2**-1.5)**(1./3.)
        t = min(1.,r/4.)
        weight = 500.*t**3*(1.-t)**6
        q = 4.*weight/(1.+(53.-2.*j)*weight)
        state = State([7,19],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
        actual = evaluate(state,[standalone])
        if abs(actual.charges[0]-q) > max(2e-15,abs(q)*2e-14):
            raise AssertionError('analytic dissociation charge')
        analytic.append(dict(distance=r,expected_charge=q,native_charge=actual.charges[0],energy=actual.energy))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,
        unmodified_reference=unmodified,analytic_dissociation=analytic,weak_bond_reference_diagnostic=weak,
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,data)},
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial REAXFF/MOLECULE',
        matched_reference_patch='acks2_reference.patch: change only the charge-solver coupling 14.4 to 332.06371/23.02; pair energy, forces and force field unchanged.',
        reference_tolerance=1e-28,nominal_reference_diagnostic_tolerance=1e-14,
        peak_process_rss_platform_units=peak_memory,
        full_system_energy_components=component_diagnostic,
        conventions='Original reference charges match standalone coupling 14.4; evaluate the native reactive model at those independently solved fixed charges to validate its complete energy/force. Fully variational trajectories use the separately built documented constant-matched reference. Reference ACKS2 early exit compares squared absolute residual directly with tolerance: request 1e-28 for matched cases and retain 1e-14 diagnostics against an independent dense solution. First 32 O,H,H water molecules retain the supplied cell for dynamics; the full 3000-atom liquid is a static energy/force/charge/stress comparison without repeated finite differences. Peak RSS uses the platform resource convention (KiB on Linux).')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

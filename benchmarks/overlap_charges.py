"""Native QTPIE/QEqR reference charges, conservative work and reactive runs."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import exp,fsum,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import QTPIE,RelativeQEq,ReaxFF,Cell,State,evaluate,read_lammps_data,NoseHoover,TriclinicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference
from benchmarks.reaxff_materials import derivative_error,MASS


QE2F = 23.060549


def molecular(dimer=False,distance=.96):
    x = [(6.,6.,6.),(6.+distance,6.,6.),(5.76,6.93,6.)]
    types,masses = [1,2,2],[15.9994,1.008,1.008]
    if dimer:
        x += [(8.8,6.15,6.05),(9.1,7.,6.1),(9.5,5.5,6.1)]
        types += [1,2,2]
        masses += [15.9994,1.008,1.008]
    return State(range(len(x)),np.array(masses)*MASS,x,np.zeros((len(x),3)),Cell([26.]*3,[.3,-.2,.1]),types=types)


def dense(state,rows,cutoff,coupling,relative,field,scale):
    n = len(rows)
    chi,hardness,gamma,alpha = np.array(rows).T
    delta = np.array([[state.displacement(i,j) for j in range(n)] for i in range(n)])
    squared = np.sum(delta*delta,axis=2)
    a = alpha*3.571064831
    overlaps = (2.*np.sqrt(a[:,None]*a)/(a[:,None]+a))**1.5*np.exp(-a[:,None]*a/(a[:,None]+a)*squared)
    overlaps[squared >= 20.*np.log(10.)/a.min()] = 0.
    difference = -scale*(delta@np.array(field))
    if not relative:
        difference += chi[:,None]-chi
    effective = np.sum(difference*overlaps,axis=1)/overlaps.sum(axis=1)+(chi if relative else 0.)
    matrix = np.zeros((n+1,n+1))
    matrix[:n,:n] = np.diag(hardness)
    for i in range(n):
        for j in range(i):
            r = sqrt(squared[i,j])
            if r < cutoff:
                t = r/cutoff
                matrix[i,j] = matrix[j,i] = coupling*(1.-35.*t**4+84.*t**5-70.*t**6+20.*t**7)/(r**3+(gamma[i]*gamma[j])**-1.5)**(1./3.)
    matrix[:n,n],matrix[n,:n] = 1.,1.
    return effective,np.linalg.solve(matrix,np.append(-effective,0.))[:n]


def standalone(name,state,term,lmp):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        params,gauss = root/'params',root/'gauss'
        params.write_text('\n'.join(' '.join(map(str,row[:4])) for row in term.coefficients)+'\n')
        gauss.write_text('\n'.join(f'{row[0]} {row[4]:.17g}' for row in term.coefficients)+'\n')
        mode = 'qeq/rel/reaxff' if term.relative else 'qtpie/reaxff'
        commands = [f'pair_style zero {max(term.cutoff,term.overlap_cutoff):.17g}','pair_coeff * *',
            f'fix charge all {mode} 1 0 {term.cutoff:.17g} 1e-14 "{params}" "{gauss}" scale {term.field_scale} maxiter 2000']
        if any(term.field):
            commands += ['fix field all efield '+' '.join(map(str,term.field))]
        _,atoms = reference(root,lmp,state,{},commands,.02,0,units='real',charges=True)
    lookup = {row[0]:row[1:] for row in term.coefficients}
    expected,charges = dense(state,[lookup[t] for t in state.types],term.cutoff,term.coupling,
                            term.relative,term.field,term.field_scale)
    result = evaluate(state,[term])
    errors = [np.max(abs(np.array(result.charges)-atoms[0][:,10])),np.max(abs(np.array(result.charges)-charges)),
              np.max(abs(np.array(term.effective_electronegativities(state))-expected)),derivative_error(state,term)]
    if max(errors[:3]) > 2e-10 or errors[3] > 1e-7:
        raise AssertionError((name,errors))
    return dict(case=name,particles=len(state.ids),reference_charge_error=float(errors[0]),dense_charge_error=float(errors[1]),
                dense_effective_chi_error=float(errors[2]),energy_derivative_error=errors[3])


def reactive_case(name,state,term,path,gauss,lmp,out,steps=0,**bath):
    started = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        charges=state.charges,potentials=[term],dt=.02,steps=steps,pressure=True,**bath))
    elapsed = perf_counter()-started
    mode = 'qtpie/reaxff' if term.charge_method == 'qtpie' else 'qeq/rel/reaxff'
    commands = ['pair_style reaxff NULL',f'pair_coeff * * "{path}" O H',
                f'fix charge all {mode} 1 0 10 1e-14 reaxff "{gauss}" scale {term.field_scale} maxiter 2000']
    if any(term.field):
        commands += ['fix field all efield '+' '.join(map(str,term.field))]
    maximum = np.zeros(7)
    raw = np.zeros(2)
    for frame in frames:
        cell = frame.settings.cell or Cell(frame.settings.box)
        current = State(state.ids,state.masses,frame.positions,np.zeros_like(frame.velocities),cell,
                        types=state.types,charges=frame.charges)
        with TemporaryDirectory() as tmp:
            thermo,atoms = reference(Path(tmp),lmp,current,{},commands,.02,0,units='real',charges=True)
        base = replace(term,charge_method='qeq',gaussian_exponents=(),field=(0.,0.,0.),field_scale=1.,equilibrate_charges=False)
        fixed = evaluate(replace(current,charges=atoms[0][:,10]),[base],virial=True)
        reference_force = atoms[0][:,7:10]-QE2F*atoms[0][:,10,None]*np.array(term.field)
        full = evaluate(current,[term],virial=True)
        overlap = term._overlap(current).contribution(full.charges,correction=True,virial=True,energy_scale=23.02)
        maximum = np.maximum(maximum,[np.max(abs(np.array(full.charges)-atoms[0][:,10])),
            abs(fixed.energy-thermo[0,1]),np.max(abs(np.array(fixed.forces)-reference_force)),
            abs(full.energy-fixed.energy-overlap.energy),np.max(abs(np.array(full.forces)-fixed.forces-np.array(overlap.forces))),
            np.max(abs(np.array(fixed.virial)/cell.volume-thermo[0,5:11]/68568.415)),
            np.max(abs(np.array(full.virial)-fixed.virial-np.array(overlap.virial)))])
        raw = np.maximum(raw,[abs(full.energy-thermo[0,1]),np.max(abs(np.array(full.forces)-atoms[0][:,7:10]))])
    derivative = derivative_error(state,term)
    if maximum[0] > 2e-10 or max(maximum[1:]) > 2e-7 or derivative > 1e-5:
        raise AssertionError((name,maximum,derivative))
    exact = None
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for attr in ('positions','velocities','charges','forces','npt_rates'):
                np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
            if a.potential_energy != b.potential_energy or a.pressure_tensor != b.pressure_tensor or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact continuation')
        exact = True
    result = dict(case=name,particles=len(state.ids),frames=len(frames),charge_error=float(maximum[0]),
        reference_base_energy_error=float(maximum[1]),reference_base_force_error=float(maximum[2]),
        corrected_energy_error=float(maximum[3]),corrected_force_error=float(maximum[4]),
        reference_base_pressure_error=float(maximum[5]),corrected_virial_error=float(maximum[6]),
        raw_reference_energy_difference=float(raw[0]),raw_reference_force_difference=float(raw[1]),
        energy_derivative_error=derivative,native_trajectory_seconds=elapsed,exact_restart=exact)
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True,help='unmodified REAXFF reference')
    parser.add_argument('--matched-lmp',required=True,help='reference with the documented ACKS2 solver-constant patch')
    parser.add_argument('--lammps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root = args.lammps.resolve()
    path,gauss,data = [root/'examples/reaxff/water'/name for name in ('qeq_ff.water','gauss_exp.txt','data.water')]
    cluster = State(range(4),np.array([1.,2.,1.,2.])*MASS,[(5.,5.,5.),(6.2,5.2,5.1),(5.3,6.5,5.7),(6.8,6.7,5.4)],
                    [(0.,0.,0.)]*4,Cell([26.]*3,[.3,-.2,.1]),types=[1,2,1,2])
    standalone_results,reactive_results = [],[]
    for cls in (QTPIE,RelativeQEq):
        for field in ((0.,0.,0.),(.2,-.1,.05)):
            p = cls(((1,3.,25.,1.,.224),(2,7.,28.,1.2,.5434)),cutoff=8.,field=field,field_scale=1.3)
            standalone_results.append(standalone(cls.__name__+('-field' if any(field) else '-zero-field'),cluster,p,args.lmp))
    for mode in ('qtpie','qeq_relative'):
        term = ReaxFF.from_file(path,type_elements=((1,'O'),(2,'H')),charge_method=mode,gaussian_file=gauss,tolerance=1e-12)
        if mode == 'qtpie':
            for distance in (.96,2.,3.,4.5,5.5):
                reactive_results.append(reactive_case(mode+'-oh-'+str(distance),molecular(distance=distance),term,path,gauss,args.matched_lmp,args.out))
        term = replace(term,field=(.03,-.02,.01),field_scale=1.2)
        s = molecular(dimer=True)
        for ensemble,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.5,10.))),('npt',dict(npt=TriclinicNPT(.5,.0001,10.,100.)))):
            reactive_results.append(reactive_case(mode+'-'+ensemble,s,term,path,gauss,args.matched_lmp,args.out,4,**bath))
        imported = read_lammps_data(data,atom_style='charge').state
        fields = {key:getattr(imported,key)[:96] for key in ('ids','positions','velocities','masses','types','charges')}
        fields['masses'] = np.array(fields['masses'])*MASS
        if tuple(fields['types']) != (1,2,2)*32:
            raise AssertionError('expected complete molecules')
        reactive_results.append(reactive_case(mode+'-32-water-molecules',replace(imported,**fields),term,path,gauss,args.matched_lmp,args.out,2))
    result = dict(python=platform.python_version(),numpy=np.__version__,standalone=standalone_results,reactive=reactive_results,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial REAXFF/MOLECULE',
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,gauss,data)},
        conventions='Standalone charges match unmodified source coupling 14.4. Reactive charges use the published acks2_reference.patch constant alignment 332.06371/23.02 in the common QEq solver. Native reported energy uses effective electronegativity and its complete geometry derivatives; the source pair model instead retains absolute chi and qE external forces. Compare its base energy/forces at the source charges, then add the native overlap energy/force correction. Record raw differences rather than claiming source trajectories match. Native force-energy derivatives and independent dense solutions validate the conservative model. Source external qE is removed using qe2f=23.060549 for base-force comparisons. Imported dynamics use exactly the first 32 complete water molecules in the supplied cell.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

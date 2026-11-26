"""Native ReaxFF molecules, supplied material systems and equilibrated dynamics."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import ReaxFF,State,Cell,evaluate,read_lammps_data,NoseHoover,TriclinicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference


MASS = 48.88821291**2
PRESSURE = 68568.415
KB = .0019872067
# The reference QEq uses 14.4, whereas its reported energy uses the two
# independently rounded constants 332.06371 and 23.02. Scale only the QEq
# input (not the force field) to minimize that same reported energy.
QEQ_SCALE = 14.4*23.02/332.06371


def molecule(name,term):
    if name == 'water':
        x,elements = [(0,0,0),(.96,0,0),(-.24,.93,0)],['O','H','H']
    elif name == 'hydrogen-bond':
        x,elements = [(0,0,0),(.96,0,0),(-.24,.93,0),(2.8,.15,.05),(3.1,1.,.1),(3.5,-.5,.1)],['O','H','H','O','H','H']
    elif name == 'ethylene':
        x = [(-.67,0,0),(.67,0,0),(-1.23,.94,0),(-1.23,-.94,0),(1.23,.94,.1),(1.23,-.94,0)]
        elements = ['C','C','H','H','H','H']
    elif name == 'carbon-dioxide':
        x,elements = [(0,0,0),(-1.16,.12,.02),(1.16,.06,-.04)],['C','O','O']
    else:
        x,elements = [(0,0,0),(1.15,0,0)],['C','O']
    selected = tuple(e for e in term.elements if e in elements)
    term = replace(term,type_elements=tuple(enumerate(selected,1)))
    types = [selected.index(e)+1 for e in elements]
    mass = [term.masses[term.elements.index(e)]*MASS for e in elements]
    x = np.array(x,dtype=float)+6.
    v = np.random.default_rng(732).normal(0.,.0003,x.shape)
    return State(range(len(x)),mass,x,v,Cell([26.]*3,[.4,-.2,.3]),types=types),term


def derivative_error(state,term):
    actual = evaluate(state,[term],virial=True)
    error = 0.
    for i,axis in ((0,0),(len(state.ids)//2,1),(len(state.ids)-1,2)):
        energies = []
        for sign in (-2,-1,1,2):
            x = np.array(state.positions)
            x[i,axis] += sign*1e-5
            energies.append(evaluate(replace(state,positions=x),[term]).energy)
        derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/12e-5
        error = max(error,abs(actual.forces[i][axis]+derivative))
    return error


def compare(name,state,term,path,lmp,out,steps=0,*,control=None,nvt=None,npt=None,check_derivative=True,energy_relative_tolerance=0.):
    dt = .02
    options = dict(potentials=[term],steps=steps,dt=dt,pressure=True,nvt=nvt,npt=npt)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        commands = [f'pair_style reaxff "{control}" tabulate 0' if control else 'pair_style reaxff NULL',
                    f'pair_coeff * * "{path}" '+' '.join(e for _,e in term.type_elements)]
        if term.lgvdw:
            commands[0] += ' lgvdw yes'
        if not term.enobonds:
            commands[0] += ' enobonds no'
        if term.equilibrate_charges and getattr(term,'charge_method','qeq') == 'acks2':
            # The reference's early BiCGStab exit compares a squared
            # absolute residual directly with tolerance. Request 1e-28
            # to obtain roughly 1e-14 absolute accuracy at that exit.
            commands += [f'fix charge all acks2/reaxff 1 {term.parameters[11]:.17g} {term.cutoff:.17g} 1e-28 reaxff maxiter 2000']
        elif term.equilibrate_charges:
            rows = []
            for label,element in term.type_elements:
                atom = term._parameters.atoms[term.elements.index(element)]
                rows.append(f'{label} {atom["chi"]*QEQ_SCALE:.17g} {atom["eta"]*QEQ_SCALE:.17g} {atom["gamma"]:.17g}')
            (directory/'qeq.params').write_text('\n'.join(rows)+'\n')
            commands += [f'fix charge all qeq/reaxff 1 {term.parameters[11]:.17g} {term.cutoff:.17g} 1e-14 qeq.params maxiter 1000']
        else:
            commands[0] += ' checkqeq no'
        for label,element in term.type_elements:
            mass = next(m for m,t in zip(state.masses,state.types) if t == label)/MASS
            commands.append(f'mass {label} {mass:.17g}')
        fixes = []
        settings = nvt or npt
        if settings is not None:
            command = f'fix bath all {"nvt" if nvt else "npt"} temp {settings.temperature/KB:.17g} {settings.temperature/KB:.17g} {settings.tdamp} tchain {settings.tchain}'
            if npt:
                command += f' tri {settings.pressure*PRESSURE:.17g} {settings.pressure*PRESSURE:.17g} {settings.pdamp} pchain {settings.pchain} fixedpoint 0 0 0 flip no'
            fixes = ['unfix integrate',command,'compute bath_temperature all temp',
                     'compute_modify bath_temperature extra/dof 0','fix_modify bath temp bath_temperature']
            if npt:
                fixes += ['compute bath_pressure all pressure bath_temperature','fix_modify bath press bath_pressure']
        thermo,snapshots,cells = reference(directory,lmp,state,{},commands,dt,steps,fixes=fixes,
                                           units='real',charges=True,record_cells=True)
    start = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                              charges=state.charges,**options))
    elapsed = perf_counter()-start
    errors = np.zeros(8)
    for frame,row,snapshot,cell in zip(frames,thermo,snapshots,cells):
        native_cell = frame.settings.cell or Cell(frame.settings.box)
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11]/PRESSURE)),
            np.max(abs(np.array(native_cell.vectors)-cell.vectors)),np.max(abs(frame.charges-snapshot[:,10]))])
    derivative = derivative_error(state,term) if check_derivative else None
    energy_limit = max(2e-7,energy_relative_tolerance*float(np.max(abs(thermo[:,1]))))
    if max(errors[:3]) > 2e-7 or errors[3] > energy_limit or errors[5] > 1e-8 or errors[6] > 1e-8 or errors[7] > 2e-10 or (derivative is not None and derivative > 1e-5):
        raise AssertionError(f'{name}: errors {errors}; energy derivative {derivative}')
    names = ('position','velocity','force','energy','kinetic_energy','pressure_tensor','cell','charge')
    result = dict(case=name,particles=len(state.ids),frames=len(frames),
                  **{'max_'+key:float(x) for key,x in zip(names,errors)},
                  energy_derivative_error=derivative,native_trajectory_seconds=elapsed)
    if energy_relative_tolerance:
        result['energy_relative_tolerance'] = energy_relative_tolerance
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for key in ('positions','velocities','forces','charges'):
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            assert a.potential_energy == b.potential_energy and a.pressure_tensor == b.pressure_tensor
        result['exact_restart'] = True
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--lammps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root = args.lammps.resolve()
    files,results = set(),[]
    for path in sorted((root/'potentials').glob('ffield.reax.*')):
        ReaxFF.from_file(path,lgvdw=path.suffix == '.lg')
        files.add(path)
    path = root/'potentials/ffield.reax.cho'
    base = ReaxFF.from_file(path,tolerance=1e-13)
    for name in ('water','co','carbon-dioxide','ethylene','hydrogen-bond'):
        state,term = molecule(name,base)
        results.append(compare(name+'-nve',state,term,path,args.lmp,args.out,6))
        state = replace(state,charges=term.equilibrate(state))
        results.append(compare(name+'-fixed-charges',state,replace(term,equilibrate_charges=False),path,args.lmp,args.out))
    state,term = molecule('hydrogen-bond',base)
    results.append(compare('hydrogen-bond-nvt',state,term,path,args.lmp,args.out,6,nvt=NoseHoover(.5,10.)))
    results.append(compare('hydrogen-bond-npt',state,term,path,args.lmp,args.out,6,npt=TriclinicNPT(.5,.0001,10.,100.)))
    for folder,filename,elements in (('CHO','cho',('H','C','O')),('RDX','rdx',('H','C','O','N')),
        ('FeOH3','Fe_O_C_H',('H','O','Fe')),('ZnOH2','ZnOH',('H','O','Zn')),('AuO','AuO',('O','Au')),
        ('AB','AB',('H','B','N'))):
        data = root/'examples/reaxff'/folder/('data.'+folder)
        path = root/'potentials'/('ffield.reax.'+filename)
        control = root/'examples/reaxff'/folder/'lmp_control'
        term = ReaxFF.from_file(path,control_file=control,type_elements=tuple(enumerate(elements,1)),tolerance=1e-13)
        state = read_lammps_data(data,atom_style='charge').state
        state = replace(state,masses=np.array(state.masses)*MASS)
        results.append(compare('imported-'+folder,state,term,path,args.lmp,args.out,2,control=control))
        files.update((data,control))
    path = root/'potentials/ffield.reax.lg'
    state,term = molecule('hydrogen-bond',ReaxFF.from_file(path,lgvdw=True,tolerance=1e-13))
    results.append(compare('low-gradient-vdw',state,term,path,args.lmp,args.out,4))
    # An independent heteronuclear two-site constrained quadratic minimum.
    term = base
    state = State([7,19],[1.,1.],[(0.,0.,0.),(6.,0.,0.)],[(0.,0.,0.)]*2,types=[1,3])
    c,o = term.atom_parameters[0],term.atom_parameters[2]
    t = 6./term.cutoff
    tap = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
    coupling = 332.06371/23.02*tap/(6.**3+(c[6]*o[6])**-1.5)**(1./3.)
    q = -(c[14]-o[14])/(2.*c[15]+2.*o[15]-2.*coupling)
    actual = term.equilibrate(state)[0]
    if abs(q-actual) > 1e-13:
        raise AssertionError('analytic heteronuclear charge')
    result = dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='13 Nov 2026, revision 06428256f980b63d014d81b9ad973a6141976a1b, serial REAXFF',
        comparisons=results,analytic_charge=dict(expected=q,native=actual),
        qeq_reference_chi_eta_scale=QEQ_SCALE,
        conventions='Native exact radial functions; reference tabulate 0. Reference QEq chi/eta scaled by 14.4*23.02/332.06371 to minimize its reported energy; force field unchanged.',
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

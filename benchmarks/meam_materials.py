"""Conventional MEAM real materials, reference structures and native trajectories."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import (Cell,MEAM,State,evaluate,NoseHoover,IsotropicNPT,
                        AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2,EV_PER_A3_TO_BAR
from benchmarks.native_physics import reference


FCC = ((0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0))
DIAMOND = FCC+((.25,.25,.25),(.25,.75,.75),(.75,.25,.75),(.75,.75,.25))


def crystal(term,alat,basis=FCC,repeats=3,skew=False,sic=False):
    rng = np.random.default_rng(941)
    x = np.array([(np.array([i,j,k])+b+.1)*alat for i in range(repeats)
        for j in range(repeats) for k in range(repeats) for b in basis])
    x += rng.uniform(-.025,.025,x.shape)
    cell = Cell([repeats*alat]*3,[.4,-.2,.3] if skew else [0.]*3)
    if skew:
        x = np.array([cell.cartesian(row/(repeats*alat)) for row in x])
    labels = np.array([1 if i%8 < 4 else 2 for i in range(len(x))]) if sic else np.arange(len(x))%len(term.elements)+1
    mass = np.array([term.masses[t-1] for t in labels])*AMU_TO_EV_PS2_PER_A2
    v = rng.normal(0.,.2,x.shape)
    v -= (mass[:,None]*v).sum(axis=0)/mass.sum()
    return State(range(len(x)),mass,x,v,cell,types=labels)


def gradient_error(state,term):
    actual = evaluate(state,[term],virial=True)
    error = 0.
    for i,axis in ((0,0),(len(state.ids)//2,1),(len(state.ids)-1,2)):
        energies = []
        for sign in (-1,1):
            x = np.array(state.positions)
            x[i,axis] += sign*1e-5
            energies.append(evaluate(replace(state,positions=x),[term]).energy)
        error = max(error,abs(actual.forces[i][axis]+(energies[1]-energies[0])/2e-5))
    return error


def compare(name,state,term,commands,lmp,out,steps=0,*,nvt=None,npt=None):
    dt = .0001
    fixes = []
    if nvt is not None or npt is not None:
        settings = nvt if nvt is not None else npt
        bath = 'nvt' if nvt is not None else 'npt'
        command = f'fix bath all {bath} temp {settings.temperature/8.617343e-5:.17g} {settings.temperature/8.617343e-5:.17g} {settings.tdamp} tchain {settings.tchain}'
        if npt is not None:
            mode = 'tri' if isinstance(npt,TriclinicNPT) else 'aniso' if isinstance(npt,AnisotropicNPT) else 'iso'
            target = f'{mode} {npt.pressure*EV_PER_A3_TO_BAR} {npt.pressure*EV_PER_A3_TO_BAR} {npt.pdamp}'
            if isinstance(npt,StressNPT):
                target = ' '.join(f'{axis} {((npt.pressure if k < 3 else 0.)+dev)*EV_PER_A3_TO_BAR:.17g} '
                    f'{((npt.pressure if k < 3 else 0.)+dev)*EV_PER_A3_TO_BAR:.17g} {npt.pdamp}'
                    for k,(axis,dev) in enumerate(zip(('x','y','z','xy','xz','yz'),npt.deviatoric)))
            command += f' {target} pchain {npt.pchain} fixedpoint 0 0 0 flip no'
        fixes = ['unfix integrate',command,'compute bath_temperature all temp',
            'compute_modify bath_temperature extra/dof 0','fix_modify bath temp bath_temperature']
        if npt is not None:
            fixes += ['compute bath_pressure all pressure bath_temperature','fix_modify bath press bath_pressure']
    with TemporaryDirectory() as tmp:
        thermo,snapshots,cells = reference(Path(tmp),lmp,state,{},commands,dt,steps,
            fixes=fixes,units='metal',record_cells=True)
    start = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        potentials=[term],steps=steps,dt=dt,pressure=True,nvt=nvt,npt=npt))
    elapsed = perf_counter()-start
    errors = np.zeros(7)
    for frame,row,snapshot,cell in zip(frames,thermo,snapshots,cells):
        native_cell = frame.settings.cell or Cell(frame.settings.box)
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11]/EV_PER_A3_TO_BAR)),
            np.max(abs(np.array(native_cell.vectors)-cell.vectors))])
    derivative = gradient_error(state,term)
    if max(errors[:3]) > 1e-7 or errors[3] > 2e-8 or errors[5] > 1e-8 or errors[6] > 1e-8 or derivative > 2e-6:
        raise AssertionError(f'{name}: errors {errors}; energy derivative {derivative}')
    result = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(errors[0]),
        max_velocity=float(errors[1]),max_force=float(errors[2]),max_energy=float(errors[3]),
        max_kinetic_energy=float(errors[4]),max_pressure_tensor=float(errors[5]),max_cell=float(errors[6]),
        energy_derivative_error=derivative,native_trajectory_seconds=elapsed)
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            np.testing.assert_array_equal(a.positions,b.positions)
            np.testing.assert_array_equal(a.forces,b.forces)
            assert a.potential_energy == b.potential_energy and a.pressure_tensor == b.pressure_tensor
        result['exact_restart'] = True
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root = args.potentials.resolve()
    results,files = [],set()
    for name,library,parameters,elements,alat,basis,repeats,skew,steps in (
        ('cu','library.meam','Cu.meam',('Cu',),3.62,FCC,3,False,8),
        ('ni','library.meam','Ni.meam',('Ni',),3.52,FCC,3,False,4),
        ('ni-triclinic','library.meam','Ni.meam',('Ni',),3.52,FCC,3,True,4),
        ('sic','library.meam','SiC.meam',('Si','C'),4.36,DIAMOND,3,False,4),
        ('five-element-2nn','library.meam','AlSiMgCuFe.meam',('AlS','SiS','MgS','CuS','FeS'),3.8,FCC,3,False,4),
        ('seven-element-2nn','library_2nn.meam','MoCoNiVFeAlCr_2nn.meam',('Mo','Co','Ni','V','Fe','Al','Cr'),
            3.6,((0,0,0),(.5,.5,.5)),4,True,4)):
        term = MEAM.from_files(root/library,root/parameters,elements=elements)
        state = crystal(term,alat,basis,repeats,skew,sic=name == 'sic')
        commands = ['pair_style meam',f'pair_coeff * * "{root/library}" '+ ' '.join(elements)+
                    f' "{root/parameters}" '+' '.join(elements)]
        commands += [f'mass {i} {m:.17g}' for i,m in enumerate(term.masses,1)]
        results.append(compare(name,state,term,commands,args.lmp,args.out,steps))
        files.update((library,parameters))

    term = MEAM.from_files(root/'library.meam',root/'Cu.meam',elements=('Cu',))
    commands = ['pair_style meam',f'pair_coeff * * "{root}/library.meam" Cu "{root}/Cu.meam" Cu','mass 1 63.54']
    state = crystal(term,3.62)
    results.append(compare('cu-nvt',state,term,commands,args.lmp,args.out,4,nvt=NoseHoover(.005,.1)))
    for mode,label in ((IsotropicNPT,'iso'),(AnisotropicNPT,'aniso'),(TriclinicNPT,'tri'),(StressNPT,'stress')):
        skew = issubclass(mode,TriclinicNPT)
        state = crystal(term,3.62,skew=skew)
        extra = dict(deviatoric=(.0001,-.0001,0.,.00002,-.00003,.00001)) if mode is StressNPT else {}
        settings = mode(.005,.0001,.1,1.,tchain=3,pchain=3,**extra)
        results.append(compare('cu-npt-'+label,state,term,commands,args.lmp,args.out,4,npt=settings))

    # Exercise every binary reference lattice, all mixing modes, and optional
    # density conventions independently of the supplied alloy-file defaults.
    library = root/'library.meam'
    rows = MEAM.from_files(library,elements=('Cu','Ni')).library
    state = State(range(4),np.array([63.54,58.71,63.54,58.71])*AMU_TO_EV_PS2_PER_A2,
        [(1.,1.,1.),(3.6,1.,1.),(2.3,2.94,1.1),(4.8,3.1,1.8)],np.zeros((4,3)),Cell([20.]*3),types=[1,2,1,2])
    variants = [('reference-'+lattice,[('lattce',(1,2),lattice)])
                for lattice in ('fcc','bcc','hcp','dia','dia3','dim','b1','b2','c11','l12','ch4','lin','zig','tri','sc')]
    variants += [('mixing-'+str(mode),[('ialloy',(),mode)]) for mode in (0,1,2)]
    variants += [('mixed-reference',[('mixture_ref_t',(),1)]),('dynamic-background',[('bkgd_dyn',(),1)]),
        ('rose-1',[('erose_form',(),1),('augt1',(),0),('repuls',(1,2),.1),('attrac',(1,2),.03)]),
        ('rose-2',[('erose_form',(),2),('repuls',(1,2),.1),('attrac',(1,2),.03)]),
        ('zig-theta',[('lattce',(1,2),'zig'),('theta',(1,2),110.)]),
        ('tri-theta',[('lattce',(1,2),'tri'),('theta',(1,2),110.)]),
        ('l12-2nn',[('lattce',(1,2),'l12'),('nn2',(1,2),1),('Cmin',(1,1,1),.4),
                    ('Cmin',(1,1,2),.5),('Cmin',(2,2,1),.4)])]
    with TemporaryDirectory() as tmp:
        parameters = Path(tmp)/'parameters.meam'
        for name,records in variants:
            parameters.write_text('\n'.join(key+('('+','.join(map(str,indices))+')' if indices else '')+
                ' = '+(repr(value) if isinstance(value,str) else str(value)) for key,indices,value in records)+'\n')
            term = MEAM(rows,records)
            commands = ['pair_style meam',f'pair_coeff * * "{library}" Cu Ni "{parameters}" Cu Ni',
                        'mass 1 63.54','mass 2 58.71']
            results.append(compare(name,state,term,commands,args.lmp,args.out))
    # Independent analytic cohesive energy at the Cu FCC reference spacing.
    term = MEAM.from_files(library,root/'Cu.meam',elements=('Cu',))
    perfect = crystal(term,3.62)
    x = [(np.array([i,j,k])+b+.1)*3.62 for i in range(3) for j in range(3) for k in range(3) for b in FCC]
    energy = evaluate(replace(perfect,positions=x),[term]).energy/108.
    if abs(energy+3.54) > 3e-10:
        raise AssertionError('Cu reference cohesive energy')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='22 Jul 2025 Update 4',comparisons=results,
        analytic_cu_cohesive_energy_per_atom=energy,expected_cu_cohesive_energy_per_atom=-3.54,
        potential_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sorted(files)},
        conventions='Native analytic screened forces and virials; 1000-point Rose pair tables; explicit metal-unit conversions; complete geometric screening ellipses.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

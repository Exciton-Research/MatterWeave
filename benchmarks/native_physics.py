"""Matched native/LAMMPS force, pressure and trajectory comparisons."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from math import acos, degrees, sqrt
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (Buckingham, Cell, CosineAngles, Coulomb, Ewald, FENEBonds,
    HarmonicImpropers, Morse, MorseBonds, OPLSDihedrals, Rattle, SoftPair, State, EAM,
    TypedAngles, TypedBonds, TypedDihedrals, Yukawa, evaluate, StillingerWeber, Tersoff,
    StillingerWeberMixture,TersoffMixture)
from matterweave.array_md import periodic_md
from matterweave.native import split_potentials


def write_data(path,state,topology):
    labels = sorted(set(state.types))
    with path.open('w') as stream:
        print('MatterWeave native comparison\n',file=stream)
        print(f'{len(state.ids)} atoms\n{max(labels)} atom types',file=stream)
        for kind,rows in topology.items():
            print(f'{len(rows)} {kind}\n{max(row[-1] for row in rows)} {kind[:-1]} types',file=stream)
        for axis,length in zip('xyz',state.cell.lengths):
            print(f'0 {length:.17g} {axis}lo {axis}hi',file=stream)
        if any(state.cell.tilts):
            print(*state.cell.tilts,'xy xz yz',file=stream)
        print('\nMasses\n',file=stream)
        for label in labels:
            masses = {m for m,t in zip(state.masses,state.types) if t == label}
            if len(masses) != 1:
                raise ValueError('benchmark requires a single mass per atom type')
            print(label,*masses,file=stream)
        print('\nAtoms # full\n',file=stream)
        for i,(label,q,x) in enumerate(zip(state.types,state.charges,state.positions),1):
            print(i,1,label,q,*(f'{v:.17g}' for v in x),file=stream)
        print('\nVelocities\n',file=stream)
        for i,v in enumerate(state.velocities,1):
            print(i,*(f'{a:.17g}' for a in v),file=stream)
        for kind,rows in topology.items():
            print('\n'+kind.title()+'\n',file=stream)
            for i,row in enumerate(rows,1):
                print(i,row[-1],*(atom+1 for atom in row[:-1]),file=stream)


def configuration(term):
    pair = ['pair_style zero 3.5','pair_coeff * *']
    topology,commands = {},[]
    if isinstance(term,Morse):
        pair = [f'pair_style morse {term.cutoff}', f'pair_coeff * * {term.depth} {term.alpha} {term.length}']
    elif isinstance(term,Buckingham):
        pair = [f'pair_style buck {term.cutoff}', f'pair_coeff * * {term.amplitude} {term.rho} {term.dispersion}']
    elif isinstance(term,Yukawa):
        pair = [f'pair_style yukawa {term.kappa} {term.cutoff}',f'pair_coeff * * {term.amplitude}']
    elif isinstance(term,SoftPair):
        pair = [f'pair_style soft {term.cutoff}',f'pair_coeff * * {term.amplitude}']
    elif isinstance(term,Coulomb):
        params = {'cut':f'{term.cutoff}', 'debye':f'{term.kappa} {term.cutoff}',
                  'dsf':f'{term.alpha} {term.cutoff}', 'wolf':f'{term.alpha} {term.cutoff}'}
        pair = [f'pair_style coul/{term.method} {params[term.method]}','pair_coeff * *',f'dielectric {term.dielectric}']
    elif isinstance(term,Ewald):
        pair = [f'pair_style coul/long {term.cutoff}','pair_coeff * *',
                'kspace_style ewald 1e-12',f'kspace_modify gewald {term.alpha} kmax/ewald {term.kmax} {term.kmax} {term.kmax}',
                f'dielectric {term.dielectric}']
    elif isinstance(term,FENEBonds):
        topology['bonds'] = [(*row,1) for row in term.bonds]
        commands = ['bond_style fene',f'bond_coeff 1 {term.stiffness} {term.maximum} {term.epsilon} {term.sigma}']
    elif isinstance(term,MorseBonds):
        topology['bonds'] = [(*row,1) for row in term.bonds]
        commands = ['bond_style morse',f'bond_coeff 1 {term.depth} {term.alpha} {term.length}']
    elif isinstance(term,CosineAngles):
        topology['angles'] = [(*row,1) for row in term.angles]
        commands = ['angle_style cosine',f'angle_coeff 1 {term.stiffness}']
    elif isinstance(term,OPLSDihedrals):
        topology['dihedrals'] = [(*row,1) for row in term.dihedrals]
        commands = ['dihedral_style opls','dihedral_coeff 1 '+' '.join(map(str,term.coefficients))]
    elif isinstance(term,HarmonicImpropers):
        topology['impropers'] = [(*row,1) for row in term.impropers]
        commands = ['improper_style harmonic',f'improper_coeff 1 {term.stiffness/2} {degrees(term.chi0)}']
    elif isinstance(term,TypedBonds):
        topology['bonds'] = term.bonds
        commands = ['bond_style harmonic']+[f'bond_coeff {label} {k/2} {r0}' for label,k,r0 in term.coefficients]
    elif isinstance(term,TypedAngles):
        topology['angles'] = term.angles
        commands = ['angle_style harmonic']+[f'angle_coeff {label} {k/2} {degrees(theta)}' for label,k,theta in term.coefficients]
    elif isinstance(term,TypedDihedrals):
        topology['dihedrals'] = term.dihedrals
        commands = ['dihedral_style fourier']
        for label,terms in term.coefficients:
            commands.append(f'dihedral_coeff {label} {len(terms)} '+' '.join(f'{k} {n} {degrees(phase)}' for k,n,phase in terms))
    else:
        raise ValueError('unsupported benchmark interaction')
    return topology,pair+commands


def reference(directory,lmp,state,topology,commands,dt,steps,fixes=(),units='lj',
              data_file=None,special='special_bonds lj/coul 1 1 1',pre_commands=(),charges=False,record_boxes=False,
              record_cells=False,independent_thermo=False,atom_style='full',read_data_options=(),post_commands=(),neighbor_check=True,extra_dof=0):
    if type(extra_dof) is not int or extra_dof < 0:
        raise ValueError('extra_dof must be a nonnegative integer')
    if data_file is None:
        write_data(directory/'system.data',state,topology)
    else:
        shutil.copyfile(data_file,directory/'system.data')
    boundary = ' '.join('p' if p else 'f' for p in state.cell.periodic)
    read_data = 'read_data system.data'+(' '+' '.join(read_data_options) if read_data_options else '')
    lines = [f'units {units}',f'atom_style {atom_style}',f'boundary {boundary}',*pre_commands,read_data]+commands
    lines += [special,'neighbor .3 bin','neigh_modify every 1 delay 0 check '+('yes' if neighbor_check else 'no'),
              'compute full all temp',f'compute_modify full extra/dof {extra_dof}','compute tensor all pressure full',
              'fix integrate all nve',*fixes]
    if independent_thermo:
        # A pressure compute also used by the piston can cache a kinetic
        # tensor before the final thermostat half-step. Measure completed
        # thermo with separate computes rather than comparing that cache.
        lines += ['compute completed_temp all temp',f'compute_modify completed_temp extra/dof {extra_dof}',
                  'compute completed_pressure all pressure completed_temp']
    temp,press = ('completed_temp','completed_pressure') if independent_thermo else ('full','tensor')
    lines += [f'timestep {dt}',
              'thermo_style custom step pe ke etotal press pxx pyy pzz pxy pxz pyz',
              f'thermo_modify temp {temp} press {press} norm no format float %.17g','thermo 1',
              'dump frames all custom 1 dump id xu yu zu vx vy vz fx fy fz'+(' q' if charges else ''),
              'dump_modify frames sort id format float %.17g',f'run {steps}',*post_commands]
    (directory/'in.run').write_text('\n'.join(lines)+'\n')
    result = subprocess.run([lmp,'-in','in.run','-log','none'],cwd=directory,capture_output=True,text=True,timeout=45)
    (directory/'screen.txt').write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:]+result.stderr)
    thermo,reading_thermo = [],False
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields[:4] == ['Step','PotEng','KinEng','TotEng']:
            reading_thermo = True
        elif fields[:2] == ['Loop','time']:
            reading_thermo = False
        elif reading_thermo and len(fields) == 11 and fields[0].isdigit():
            thermo.append(list(map(float,fields)))
    np.testing.assert_array_equal(np.array(thermo)[:,0],np.arange(steps+1))
    lines = iter((directory/'dump').read_text().splitlines())
    frames,boxes,cells = [],[],[]
    for step in range(steps+1):
        assert next(lines) == 'ITEM: TIMESTEP' and int(next(lines)) == step
        assert next(lines) == 'ITEM: NUMBER OF ATOMS' and int(next(lines)) == len(state.ids)
        header = next(lines)
        bounds = [list(map(float,next(lines).split())) for _ in range(3)]
        lengths = [row[1]-row[0] for row in bounds]
        xy,xz,yz = 0.,0.,0.
        if 'xy xz yz' in header:
            xy,xz,yz = (row[2] for row in bounds)
            lengths[0] -= max(0.,xy,xz,xy+xz)-min(0.,xy,xz,xy+xz)
            lengths[1] -= max(0.,yz)-min(0.,yz)
        boxes.append(lengths)
        if record_cells:
            cells.append(Cell(lengths,(xy,xz,yz),state.cell.periodic))
        assert next(lines) == 'ITEM: ATOMS id xu yu zu vx vy vz fx fy fz'+(' q' if charges else '')
        frames.append(np.array([list(map(float,next(lines).split())) for _ in state.ids]))
    if record_cells:
        return np.array(thermo),frames,cells
    if record_boxes:
        return np.array(thermo),frames,np.array(boxes)
    return np.array(thermo),frames


def check_constraints(lmp,out):
    x = np.array([[0.,0.,0.],[1.,0.,0.],[-.25,sqrt(1-.25**2),0.]])+2.
    mass = np.array([16.,1.,1.])
    center = (mass[:,None]*x).sum(axis=0)/mass.sum()
    v = np.cross(np.array([0.,0.,.2]),x-center)+np.array([.1,.2,0.])
    bonds = [(i,j,float(np.linalg.norm(x[i]-x[j]))) for i,j in ((0,1),(0,2),(1,2))]
    constraints = Rattle(bonds)
    state = State(range(3),mass,x,v,Cell([8.]*3),types=[1,2,2])
    topology = dict(bonds=[(0,1,1),(0,2,1)],angles=[(1,0,2,1)])
    commands = ['pair_style zero 3.5','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1',
                'angle_style harmonic',f'angle_coeff 1 0 {degrees(acos(-.25))}']
    with TemporaryDirectory() as tmp:
        thermo,snapshots = reference(Path(tmp),lmp,state,topology,commands,.002,100,
                                     fixes=['fix constraints all rattle 1e-12 200 0 b 1 a 1'])
    errors = np.zeros(4)
    for frame,row,atoms in zip(periodic_md(x,v,state.cell,masses=mass,constraints=constraints,
                               dt=.002,steps=100,pressure=True),thermo,snapshots):
        errors = np.maximum(errors,[np.max(abs(frame.positions-atoms[:,1:4])),
            np.max(abs(frame.velocities-atoms[:,4:7])),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))])
    if np.max(errors[:3]) > 1e-8:
        raise AssertionError(f'RATTLE trajectory error {errors}')
    (out/'rattle.json').write_text(json.dumps(dict(frames=101,max_position=float(errors[0]),
        max_velocity=float(errors[1]),max_kinetic=float(errors[2]),max_pressure_difference=float(errors[3]),
        notes='Native pressure uses instantaneous continuous holonomic forces; LAMMPS reports constraint impulse virial. These differ by finite-step terms.'),indent=2)+'\n')


def check_eam(lmp,out,potentials):
    with (out/'eam.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['format','particles','max_energy_eV','max_force_eV_per_A','max_pressure_eV_per_A3'])
        for filename,kind in (('Cu_u3.eam','funcfl'),('CuNi.eam.alloy','setfl'),('FeP_mm.eam.fs','fs')):
            path = (potentials/filename).resolve()
            model = EAM.from_funcfl(path,element='Cu') if kind == 'funcfl' else EAM.from_setfl(path,fs=kind == 'fs')
            x = []
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        for b in ((0,0,0),(.5,.5,0),(.5,0,.5),(0,.5,.5)):
                            x.append(tuple(3.615*(a+c) for a,c in zip((i,j,k),b)))
            x = np.array(x)+np.random.default_rng(42).uniform(-.015,.015,(256,3))
            types = np.arange(256)%len(model.elements)+1
            state = State(range(256),[model.masses[t-1] for t in types],x,np.zeros_like(x),
                          Cell([4*3.615]*3),types=types)
            style = {'funcfl':'eam','setfl':'eam/alloy','fs':'eam/fs'}[kind]
            commands = [f'pair_style {style}',f'pair_coeff * * "{path}"'+
                        (' '+' '.join(model.elements) if kind != 'funcfl' else '')]
            with TemporaryDirectory() as tmp:
                thermo,snapshots = reference(Path(tmp),lmp,state,{},commands,.001,0,units='metal')
            native = next(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                          types=state.types,potentials=[model],steps=0,pressure=True))
            errors = [abs(native.potential_energy-thermo[0,1]),np.max(abs(native.forces-snapshots[0][:,7:10])),
                      np.max(abs(np.array(native.pressure_tensor)-thermo[0,5:11]/1.6021765e6))]
            if np.max(errors) > 1e-7:
                raise AssertionError(f'EAM {kind}: {errors}')
            writer.writerow([kind,256,*errors])


def check_covalent(lmp,out,potentials):
    basis = [(0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0),
             (.25,.25,.25),(.25,.75,.75),(.75,.25,.75),(.75,.75,.25)]
    x = np.array([tuple(5.43*(a+c) for a,c in zip((i,j,k),b))
                  for i in range(3) for j in range(3) for k in range(3) for b in basis])
    x += np.random.default_rng(42).uniform(-.015,.015,x.shape)
    state = State(range(len(x)),[28.0855]*len(x),x,np.zeros_like(x),Cell([3*5.43]*3))
    with (out/'covalent.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['model','particles','max_energy_eV','max_force_eV_per_A','max_pressure_eV_per_A3'])
        for style,constructor,filename in (('sw',StillingerWeber,'Si.sw'),('tersoff',Tersoff,'Si.tersoff')):
            path = (potentials/filename).resolve()
            model = constructor.from_file(path,element='Si')
            with TemporaryDirectory() as tmp:
                thermo,atoms = reference(Path(tmp),lmp,state,{},
                    [f'pair_style {style}',f'pair_coeff * * "{path}" Si'],.001,0,units='metal')
            frame = next(periodic_md(x,np.zeros_like(x),state.cell,masses=state.masses,potentials=[model],steps=0,pressure=True))
            errors = [abs(frame.potential_energy-thermo[0,1]),np.max(abs(frame.forces-atoms[0][:,7:10])),
                      np.max(abs(np.array(frame.pressure_tensor)-thermo[0,5:11]/1.6021765e6))]
            if max(errors) > 1e-7:
                raise AssertionError(f'{style}: {errors}')
            writer.writerow([style,len(x),*errors])
        for style,constructor,filename,elements,lattice in (
            ('sw',StillingerWeberMixture,'GaN.sw',('Ga','N'),4.5),
            ('tersoff',TersoffMixture,'SiCGe.tersoff',('Si(D)','C'),4.36)):
            path = (potentials/filename).resolve()
            model = constructor.from_file(path,type_elements=tuple(enumerate(elements,1)))
            mixed_x = x/5.43*lattice
            types = np.array([1 if i%8 < 4 else 2 for i in range(len(x))])
            mixed = State(range(len(x)),[1.]*len(x),mixed_x,np.zeros_like(x),Cell([3*lattice]*3),types=types)
            with TemporaryDirectory() as tmp:
                thermo,atoms = reference(Path(tmp),lmp,mixed,{},
                    [f'pair_style {style}',f'pair_coeff * * "{path}" '+ ' '.join(elements)],.001,0,units='metal')
            frame = next(periodic_md(mixed_x,np.zeros_like(x),mixed.cell,types=types,
                          potentials=[model],steps=0,pressure=True))
            errors = [abs(frame.potential_energy-thermo[0,1]),np.max(abs(frame.forces-atoms[0][:,7:10])),
                      np.max(abs(np.array(frame.pressure_tensor)-thermo[0,5:11]/1.6021765e6))]
            if max(errors) > 1e-7:
                raise AssertionError(f'{style} mixture: {errors}')
            writer.writerow([style+'_mixture',len(x),*errors])


def check_case(lmp,state,term,writer):
    topology,commands = configuration(term)
    steps,dt = (5,.0002) if isinstance(term,Ewald) else (20,.0002)
    if isinstance(term,FENEBonds):
        dt = .00005
    with TemporaryDirectory() as tmp:
        thermo,reference_frames = reference(Path(tmp),lmp,state,topology,commands,dt,steps)
    errors = np.zeros(5)
    for frame,row,atoms in zip(periodic_md(state.positions,state.velocities,state.cell,
        masses=state.masses,charges=state.charges,types=state.types,dt=dt,steps=steps,
        pressure=True,**split_potentials([term])),thermo,reference_frames):
        differences = [np.max(abs(frame.positions-atoms[:,1:4])),np.max(abs(frame.velocities-atoms[:,4:7])),
                       np.max(abs(frame.forces-atoms[:,7:10])),abs(frame.potential_energy-row[1]),
                       np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))]
        errors = np.maximum(errors,differences)
    # math.erfc is exact to library accuracy; LAMMPS uses an approximation.
    tolerance = 2e-6 if isinstance(term,(Coulomb,Ewald)) else 1e-8
    if np.max(errors) > tolerance:
        raise AssertionError(f'{type(term).__name__}: {errors}')
    writer.writerow([type(term).__name__,getattr(term,'method',''),state.cell.tilts,steps,*errors,tolerance])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--potentials',type=Path,help='LAMMPS potential directory for native EAM file checks')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state = State([0,1,2,3],[1.,2.,1.,1.5],
        [[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
        [[.1,0.,0.],[0.,.1,0.],[0.,0.,.1],[-.1,0.,0.]],Cell([8.]*3),
        types=[1,2,3,4],charges=[1.,-1.,.5,-.5])
    terms = [Morse(),Buckingham(),Yukawa(),SoftPair(),Coulomb(),Coulomb(method='debye',kappa=.7),
             Coulomb(method='dsf'),Ewald(cutoff=3.5,kmax=12),FENEBonds([(0,1),(1,2)],maximum=2.),
             MorseBonds([(0,1),(1,2)]),CosineAngles([(0,1,2)]),
             OPLSDihedrals([(0,1,2,3)],[1.,-.2,.3,.4]),HarmonicImpropers([(0,1,2,3)],2.,.3),
             TypedBonds([(0,1,1),(1,2,2)],[(1,2.,.9),(2,5.,1.2)]),
             TypedAngles([(0,1,2,1),(1,2,3,2)],[(1,3.,1.2),(2,5.,2.)]),
             TypedDihedrals([(0,1,2,3,1)],[(1,[(1.,2,.3)])])]
    with (args.out/'lammps.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['model','method','tilts','steps','max_position','max_velocity','max_force','max_energy','max_pressure_tensor','tolerance'])
        for term in terms:
            check_case(args.lmp,state,term,writer)
            stream.flush()
        skew = replace(state,cell=Cell([8.]*3,[1.,-.5,.6]))
        for term in (Morse(),Coulomb(),Ewald(cutoff=3.5,kmax=12)):
            check_case(args.lmp,skew,term,writer)
    crystal = State([0,1],[1.,1.],[[0.,0.,0.],[1.,1.,1.]],[[0.,0.,0.]]*2,Cell([2.]*3),charges=[1.,-1.])
    value = evaluate(crystal,[Ewald(cutoff=1.,alpha=3.,kmax=12)]).energy
    error = abs(value+1.76267477307099/sqrt(3))
    assert error < 2e-11
    (args.out/'analytic.json').write_text(json.dumps(dict(cscl_energy=value,madelung_error=error),indent=2)+'\n')
    check_constraints(args.lmp,args.out)
    if args.potentials is not None:
        check_eam(args.lmp,args.out,args.potentials)
        check_covalent(args.lmp,args.out,args.potentials)
    files = ('Cu_u3.eam','CuNi.eam.alloy','FeP_mm.eam.fs','Si.sw','Si.tersoff','GaN.sw','SiCGe.tersoff')
    hashes = {name:hashlib.sha256((args.potentials/name).read_bytes()).hexdigest() for name in files} if args.potentials else {}
    version = subprocess.run([args.lmp,'-h'],capture_output=True,text=True,check=True,timeout=30).stdout
    version = next(line.strip() for line in version.splitlines() if 'Simulator -' in line)
    (args.out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        platform=platform.platform(),lammps=args.lmp,lammps_version=version,potential_sha256=hashes,
        notes='Reduced units for molecular trajectories; metal units for static EAM/covalent checks. Independent native kernels; full per-atom masses represented by distinct LAMMPS types.'),indent=2)+'\n')
    print(f'Native interaction comparisons passed: {args.out}')


if __name__ == '__main__':
    main()

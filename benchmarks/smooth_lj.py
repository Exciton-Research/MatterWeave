"""Smoothed LJ source controls, independent Hermite integrals and continuation."""

import argparse
from dataclasses import replace
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import (SmoothLennardJones, SmoothLennardJonesMixture, PeriodicImages,
    SpecialBonds, State, Cell, evaluate, NoseHoover, IsotropicNPT, Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_smooth_lj import model, write_data, decimal_reference
from tests.test_mie import system
from tests.test_rebo_images import repeated


PROFILES = (('attractive', SmoothLennardJones(.4,.9,1.4,2.8)),
            ('repulsive', SmoothLennardJones(.7,1.1,1.,1.8)),
            ('sharp', SmoothLennardJones(.4,.9,2.8,2.8)),
            ('narrow', SmoothLennardJones(.4,.9,1.4,1.400001)),
            ('zero-join', SmoothLennardJones(.4,.9,.9,1.8)))


def compare(args, label, p, bath, weighted=False, crossing=None):
    name = label+'-'+p.cutoff_mode+'-'+bath+('-weighted' if weighted else '')+('-crossing-'+crossing if crossing else '')
    root = args.out/name; root.mkdir(parents=True, exist_ok=True)
    s, data = system(), None
    if isinstance(p, SmoothLennardJonesMixture):
        data = root/'coefficients.data'; write_data(data, p, diagonal=len(p.coefficients)==2)
        commands = []
        if weighted:
            p = replace(p, special_bonds=SpecialBonds(((0,1),(1,2),(2,3)), lj=(.2,.4,.6)))
            data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
                '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
            commands += ['bond_style harmonic', 'bond_coeff 1 0 1']
        commands += [f'pair_modify mix {p.mix}']
    else:
        commands = [f'pair_style lj/smooth {p.inner:.17g} {p.cutoff:.17g}',
                    f'pair_coeff * * {p.epsilon:.17g} {p.sigma:.17g}']
    commands += ['pair_modify shift '+('no' if p.cutoff_mode == 'none' else 'yes')]
    if crossing:
        sign = 1 if crossing == 'out' else -1
        s = State((0,1), (1.,)*2, ((2.,3.,3.),(2.+p.cutoff-sign*.001,3.,3.)),
                  ((-sign*.2,0.,0.),(sign*.2,0.,0.)), Cell((10.,)*3))
    controls, fixes = {}, []
    if bath == 'nvt':
        controls['nvt'] = NoseHoover(.1,.3,tchain=3)
        fixes = ['unfix integrate', 'fix bath all nvt temp .1 .1 .3 tchain 3', 'fix_modify bath temp full']
    elif bath == 'npt':
        controls['npt'] = IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate', 'fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
                 'fix_modify bath temp full press tensor']
    rows, atoms, cells = reference(root,args.lmp,s,{},commands,.0005,12,data_file=data,
        pre_commands=('pair_style lj/smooth 1.4 3.2',) if data else (), fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6 coul 1 1 1' if weighted else 'special_bonds lj/coul 1 1 1')
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
        dt=.0005,steps=12,pressure=True,**controls))
    errors = np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current = f.settings.cell or Cell(f.settings.box)
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(current.vectors)-cell.vectors))])
    if max(errors)>5e-11:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    result = dict(case=name,frames=len(frames),exact_restart=True,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True)
    return result


def static_controls(args):
    records = []
    for label, base in PROFILES:
        for mode in ('none', 'energy_shift'):
            p = replace(base,cutoff_mode=mode)
            radii = (.8*p.sigma,p.inner-1e-8,p.inner,p.inner+1e-8,(p.inner+p.cutoff)/2,
                     p.cutoff-1e-8,nextafter(p.cutoff,0.),p.cutoff)
            for index,r in enumerate(radii):
                name = f'{label}-{mode}-edge-{index}'
                root = args.out/name;root.mkdir(parents=True,exist_ok=True)
                s = State((0,1),(1.,)*2,((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3))
                rows,atoms = reference(root,args.lmp,s,{},[f'pair_style lj/smooth {p.inner:.17g} {p.cutoff:.17g}',
                    f'pair_coeff * * {p.epsilon:.17g} {p.sigma:.17g}',
                    'pair_modify shift '+('yes' if mode!='none' else 'no')],.0005,0)
                actual = evaluate(s,(p,),virial=True)
                errors = dict(energy=abs(actual.energy-rows[0,1]),force=float(np.max(abs(np.array(actual.forces)-atoms[0][:,7:10]))))
                if max(errors.values())>5e-11:raise AssertionError((name,errors))
                records.append(dict(case=name,radius=r,frames=1,native_energy=actual.energy,source_energy=float(rows[0,1]),
                    native_force=actual.forces[1][0],source_force=float(atoms[0][1,7]),max_errors=errors))
    for mode in ('none','energy_shift'):
        p = replace(PROFILES[0][1],cutoff_mode=mode)
        root = args.out/('self-images-'+mode);root.mkdir(parents=True,exist_ok=True)
        s = State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.3,)*3));big = repeated(s,(5,)*3)
        rows,atoms = reference(root,args.lmp,big,{},[f'pair_style lj/smooth {p.inner} {p.cutoff}',
            f'pair_coeff * * {p.epsilon} {p.sigma}','pair_modify shift '+('yes' if mode!='none' else 'no')],.0005,0)
        actual = evaluate(s,(PeriodicImages(p),),virial=True)
        errors = dict(energy=abs(actual.energy-rows[0,1]/125),
            force=float(np.max(abs(atoms[0][:,7:10].mean(axis=0)))),
            pressure=max(abs(a/s.cell.volume-b) for a,b in zip(actual.virial,rows[0,5:11])))
        if actual.forces != ((0.,)*3,) or max(errors.values())>5e-11:raise AssertionError((mode,errors))
        records.append(dict(case='self-images-'+mode,frames=1,source_particles=125,max_errors=errors))
    return records


def independent():
    records = []
    for label,base in PROFILES:
        if base.inner == base.cutoff:continue
        for mode in ('none','energy_shift'):
            p = replace(base,cutoff_mode=mode)
            for r in (.8*p.sigma,p.inner-1e-8,p.inner,nextafter(p.inner,float('inf')),
                      (p.inner+p.cutoff)/2,p.cutoff-1e-8,nextafter(p.cutoff,0.)):
                actual,expected = p.radial(r),decimal_reference(p,r)
                error = max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
                if error>5e-14:raise AssertionError(('independent Hermite integral',label,r,error))
                row = dict(case=label,mode=mode,radius=r,max_scaled_error=error,energy=actual[0],force=actual[1])
                if mode!='none' and r==nextafter(p.cutoff,0.):
                    row['max_relative_error'] = max(abs(a/b-1) for a,b in zip(actual,expected))
                    if row['max_relative_error']>3e-13:raise AssertionError(row)
                records.append(row)
    return records


def native_controls(args):
    s,p = system(),model(mode='energy_shift');records = []
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),
            ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                dt=.0005,steps=8,pressure=True,**params,**control))
            name = 'ensemble-'+geometry+'-'+bath
            continuation(args.out/(name+'.npz'),frames)
            records.append(dict(case=name,exact_restart=True))
    drifts = []
    for dt in (.002,.001,.0005):
        frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=(p,),dt=dt,steps=round(.04/dt)))
        energies = [f.potential_energy+f.kinetic_energy for f in frames]
        drifts.append(max(abs(e-energies[0]) for e in energies))
    ratios = [a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('smooth LJ NVE refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records = []
    for mode in ('none','energy_shift'):
        for bath in ('nve','nvt','npt'):
            records.append(compare(args,'uniform',replace(PROFILES[0][1],cutoff_mode=mode),bath))
            for rule in ('geometric','arithmetic','sixthpower'):
                records.append(compare(args,'typed-'+rule,model(rule,mode),bath))
        records.append(compare(args,'typed-override',model('arithmetic',mode,override=True),'nve',weighted=True))
        for direction in ('in','out'):
            records.append(compare(args,'uniform',replace(PROFILES[0][1],cutoff_mode=mode),'nve',crossing=direction))
    records.extend(static_controls(args));native,refinement = native_controls(args)
    report = dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,
        native_ensembles=native,refinement=refinement,independent=independent(),
        exact_continuations=sum(r.get('exact_restart',False) for r in records)+len(native))
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),
        exact_continuations=report['exact_continuations'])),flush=True)


if __name__ == '__main__':main()

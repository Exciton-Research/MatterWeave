"""User wall tables: matched reference modes and conservative interpolation."""

import argparse
from dataclasses import replace
import json
from math import exp
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import TabulatedWall,State,Cell,NoseHoover,AxisNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference


def analytic(r,law):
    if law == 'cubic':
        return 1.+r*(.2+r*(-.4+.3*r)),-(.2+r*(-.8+.9*r)),.8-1.8*r
    a = exp(-1.3*(r-.9))
    return .3*a*(a-2.),.78*a*(a-1.),-1.014*a*(2*a-1.)


def samples(law):
    distances = (.2,.39,.7,1.05,1.5,2.,2.5)
    return distances,tuple(analytic(r,law)[0] for r in distances),tuple(analytic(r,law)[1] for r in distances)


def write_table(path,wall):
    lines = ['# Native wall comparison','WALL','N '+str(len(wall.distances))]
    if wall.force_derivatives is not None:
        lines[-1] += ' FP '+' '.join(f'{v:.17g}' for v in wall.force_derivatives)
    lines += ['']+[f'{i} {r:.17g} {e:.17g} {f:.17g}' for i,(r,e,f) in enumerate(zip(wall.distances,wall.energies,wall.forces),1)]
    path.write_text('\n'.join(lines)+'\n',encoding='ascii')


def compare(name,law,wall,lmp,out,steps=0,bath='nve'):
    axis = 'xyz'.index(wall.face[0])
    sign = 1. if wall.face.endswith('lo') else -1.
    positions = np.random.default_rng(419).uniform(2.,5.,(5,3))
    for row,distance in zip(positions,(.3,.6,.95,1.8,2.6)):
        row[axis] = wall.position+sign*distance
    velocities = np.random.default_rng(821).normal(0.,.1,(5,3)) if steps else np.zeros((5,3))
    periodic = [True]*3
    periodic[axis] = wall.allow_periodic
    state = State(range(5),[1.]*5,positions,velocities,Cell((8.,)*3,periodic=periodic))
    options = dict(nvt=NoseHoover(.2,.2)) if bath == 'nvt' else (
        dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)) if bath == 'npt' else {})
    frames = list(periodic_md(positions,velocities,state.cell,potentials=[wall],dt=.0001,steps=steps,pressure=True,**options))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/'wall.dat'
        write_table(path,wall)
        group = 'all'
        commands = ['pair_style zero 2.5','pair_coeff * *']
        if wall.particles is not None:
            group = 'selected'
            commands += ['group selected id '+' '.join(str(i+1) for i in wall.particles)]
        commands += [f'fix walls {group} wall/table {wall.interpolation} {wall.resolution or len(wall.distances)} '+
            f'{wall.face} {wall.position} {path} WALL {wall.cutoff} units box pbc '+('yes' if wall.allow_periodic else 'no'),
            'fix_modify walls energy yes virial yes']
        fixes = []
        if bath == 'nvt':
            fixes = ['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
        elif bath == 'npt':
            fixes = ['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
                     'fix_modify integrate temp full press tensor']
        thermo,atoms,boxes = reference(root,lmp,state,{},commands,.0001,steps,fixes=fixes,record_boxes=True,independent_thermo=True)
    maximum = np.zeros(7)
    for f,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        maximum = np.maximum(maximum,[np.max(abs(f.positions-snapshot[:,1:4])),np.max(abs(f.velocities-snapshot[:,4:7])),
            np.max(abs(f.forces-snapshot[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(f.settings.box-box))])
    if max(maximum) > 1e-10:
        raise AssertionError((name,maximum))
    exact = None
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for key in ('positions','velocities','forces','npt_rates'):
                if getattr(a,key) is not None:
                    np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            if a.potential_energy != b.potential_energy or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact table continuation')
        exact = True
    result = dict(case=name,law=law,interpolation=wall.interpolation,resolution=wall.resolution,
        cutoff=wall.cutoff,face=wall.face,frames=len(frames),exact_restart=exact,
        **{key:float(v) for key,v in zip(('max_position','max_velocity','max_force','max_energy',
            'max_kinetic_energy','max_pressure','max_cell'),maximum)})
    print(json.dumps(result),flush=True)
    return result


def conservative():
    records = []
    for count in (17,33,65):
        x = tuple(.2+i*(2.3/(count-1)) for i in range(count))
        values = [analytic(r,'morse') for r in x]
        p = TabulatedWall(x,tuple(v[0] for v in values),tuple(v[1] for v in values))
        maximum = np.zeros(2)
        offset = analytic(p.cutoff,'morse')[0]
        for r in np.linspace(.2,2.4999,1001):
            expected = analytic(float(r),'morse')
            maximum = np.maximum(maximum,abs(np.array(p.energy_force(float(r)))-[expected[0]-offset,expected[1]]))
        records.append(dict(samples=count,max_energy_error=float(maximum[0]),max_force_error=float(maximum[1])))
    energy_ratios = [records[i]['max_energy_error']/records[i+1]['max_energy_error'] for i in range(2)]
    force_ratios = [records[i]['max_force_error']/records[i+1]['max_force_error'] for i in range(2)]
    if min(energy_ratios) < 13 or min(force_ratios) < 6:
        raise AssertionError('Hermite approximation convergence')
    # Check forces as derivatives for a genuinely nonlinear table.
    derivative_checks = []
    for interpolation in ('hermite','linear','spline'):
        p = TabulatedWall(*samples('morse'),interpolation=interpolation,resolution=23 if interpolation != 'hermite' else None)
        error = 0.
        for r in (.31,.61,.96,1.81,2.31):
            h = 1e-5
            derivative = (p.energy_force(r-2*h)[0]-8*p.energy_force(r-h)[0]+8*p.energy_force(r+h)[0]-p.energy_force(r+2*h)[0])/(12*h)
            error = max(error,abs(p.energy_force(r)[1]+derivative))
        if interpolation == 'hermite' and error > 1e-9:
            raise AssertionError('nonconservative Hermite wall')
        derivative_checks.append(dict(interpolation=interpolation,max_force_gradient_difference=error))
    return dict(morse_convergence=records,energy_refinement_ratios=energy_ratios,force_refinement_ratios=force_ratios,
                energy_force_consistency=derivative_checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for law in ('cubic','morse'):
        for interpolation in ('linear','spline'):
            for resolution in (9,27):
                for cutoff in (2.13,2.5):
                    for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
                        derivatives = (analytic(.2,law)[2],analytic(2.5,law)[2]) if law == 'cubic' else None
                        p = TabulatedWall(*samples(law),face=face,position=.25 if face.endswith('lo') else 7.75,
                            interpolation=interpolation,resolution=resolution,cutoff=cutoff,force_derivatives=derivatives)
                        name = f'{law}-{interpolation}-{resolution}-{cutoff}-{face}'
                        results.append(compare(name,law,p,args.lmp,args.out))
            p = TabulatedWall(*samples(law),position=.25,interpolation=interpolation,resolution=27)
            for selection in (dict(particles=(0,2,4)),dict(allow_periodic=True)):
                tag = 'selected' if 'particles' in selection else 'periodic'
                results.append(compare(f'{law}-{interpolation}-{tag}',law,replace(p,**selection),args.lmp,args.out))
            for bath in ('nve','nvt','npt'):
                results.append(compare(f'{law}-{interpolation}-{bath}',law,p,args.lmp,args.out,6,bath))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,
        conservative=conservative(),reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='Linear/spline modes independently interpolate energy and force, including the two-stage clamped splines and linear cutoff-energy offset of unmodified LAMMPS. Nonuniform input, explicit and inferred endpoint force derivatives, interior and outer cutoffs, all faces, selection, periodic override and dynamics are compared. Hermite is a conservative native default, validated independently against cubic and Morse energies/derivatives. No external runtime is used by native walls.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

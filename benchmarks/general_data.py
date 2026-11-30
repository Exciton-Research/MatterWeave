"""Native general data versus unchanged source restricted write_data output."""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Morse,RESquared,evaluate,read_lammps_data
from matterweave.array_md import periodic_md
from matterweave.rotation import matrix
from benchmarks.mixed_aspheres import continuation
from tests.test_general_data import data_text,state_for


def compare(args,name,text,style,expected=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    source=root/'general.data';source.write_text(text)
    commands=['units lj','atom_style '+style]
    if style in ('molecular','full','bond','angle'):commands.append('bond_style harmonic')
    commands += ['read_data general.data','pair_style zero .1','pair_coeff * *',
        'neighbor .3 bin','neigh_modify every 1 delay 0 check yes','run 0','write_data restricted.data nocoeff']
    (root/'in.run').write_text('\n'.join(commands)+'\n')
    completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45)
    if completed.returncode:raise RuntimeError(completed.stdout[-5000:]+completed.stderr)
    if ' xlo xhi' not in (root/'restricted.data').read_text():
        raise AssertionError('source reference must use restricted data output')
    native=read_lammps_data(source)
    reference=read_lammps_data(root/'restricted.data')
    a,b=native.state,reference.state
    errors=[float(np.max(abs(np.asarray(a.positions)-b.positions))),
        float(np.max(abs(np.asarray(a.velocities)-b.velocities))),float(np.max(abs(np.asarray(a.cell.vectors)-b.cell.vectors))),
        max(abs(x-y) for x,y in zip(a.masses,b.masses)),abs(a.kinetic_energy-b.kinetic_energy)]
    spin=orientation=0.
    if a.radii is not None:spin=float(np.max(abs(np.asarray(a.angular_velocities)-b.angular_velocities)))
    if a.semiaxes is not None:
        spin=float(np.max(abs(np.asarray(a.angular_momenta)-b.angular_momenta)))
        orientation=max(float(np.max(abs(np.asarray(matrix(q))-matrix(r)))) for q,r in zip(a.quaternions,b.quaternions))
        if a.semiaxes!=b.semiaxes:raise AssertionError('source canonical semiaxes')
    if max(errors+[spin,orientation])>3e-12:
        raise AssertionError(('source general data',name,errors,spin,orientation))
    if a.ids!=b.ids or a.types!=b.types or a.charges!=b.charges or native.topology!=reference.topology or native.molecule_ids!=reference.molecule_ids:
        raise AssertionError(('source general data identity/topology',name))
    analytic_error=0.
    if expected is not None:
        analytic_error=float(np.max(abs(np.asarray(a.positions)-expected.positions)))
        if analytic_error>3e-13:raise AssertionError(('analytic general data coordinates',name,analytic_error))
    p=(RESquared(((1,1,.3,.2,1.8),(1,2,.2,.2,1.8),(2,2,.4,.2,1.8)),((1,.8,1.1,.6),(2,1.2,.7,.9)))
        if a.semiaxes is not None else Morse(depth=.2,alpha=1.,length=1.,cutoff=.4 if len(a.ids)==1 else 1.8))
    first,second=evaluate(a,[p],virial=True),evaluate(b,[p],virial=True)
    physical=[abs(first.energy-second.energy),float(np.max(abs(np.asarray(first.forces)-second.forces))),
        float(np.max(abs(np.asarray(first.virial)-second.virial)))]
    if max(physical)>3e-12:raise AssertionError(('canonical general data function',name,physical))
    extra=(dict(semiaxes=a.semiaxes,quaternions=a.quaternions,angular_momenta=a.angular_momenta) if a.semiaxes is not None else
        dict(radii=a.radii,angular_velocities=a.angular_velocities) if a.radii is not None else {})
    frames=list(periodic_md(a.positions,a.velocities,a.cell,masses=a.masses,types=a.types,charges=a.charges,
        potentials=[p],dt=.0001,steps=6,pressure=True,**extra))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,atom_style=style,exact_restart=True,analytic_position_error=analytic_error,
        **dict(zip(('max_position','max_velocity','max_cell','max_mass','max_kinetic'),errors)),
        max_spin=spin,max_orientation_matrix=orientation,canonical_energy_difference=physical[0],
        canonical_force_difference=physical[1],canonical_work_difference=physical[2])
    print(json.dumps(record),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for index,basis in enumerate(((.72,-.21,.43,.13),(.53,.22,.66,-.31)),1):
        for kind in ('atomic','charge','molecular','full','bond','angle','sphere','ellipsoid','mixed'):
            state=state_for(kind);style='ellipsoid' if kind=='mixed' else kind
            results.append(compare(args,'basis'+str(index)+'-'+kind,data_text(state,style,basis=basis),style,state))
    base='General defaults\n\n1 atoms\n1 atom types\n{header}\n\nMasses\n\n1 1.\n\nAtoms # atomic\n\n1 1 .4 -.5 1.4\n'
    results += [compare(args,'default-origin',base.format(header='.3 -.7 1.1 abc origin'),'atomic'),
                compare(args,'default-bc',base.format(header='2 0 0 avec'),'atomic')]
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial ASPHERE MOLECULE',
        comparisons=results,conventions='General header vectors/origin and explicit integer images are read '
        'directly by native and unchanged source. The source independently writes canonical restricted data '
        'with all scalar, vector, orientation, mass and topology fields; native general input is compared '
        'against the established restricted reader on that source output. Analytic rotated input coordinates '
        'also provide an independent position reference. All eight atom styles, mixed point/ellipsoid flags, '
        'source header defaults and 20 exact native continuations are present. Native energy/force/work '
        'differences compare parsed input/reference states; they are not source force comparisons.'),indent=2)+'\n')


if __name__=='__main__':
    main()

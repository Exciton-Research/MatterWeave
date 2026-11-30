"""Captured per-bond references, conservative work and persistent protocols."""

from dataclasses import replace
from itertools import product
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import InitialLengthBonds,HarmonicBonds,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_polynomial_bonds import write_data as polynomial_data,models as polynomials

try:
    import numpy as np
except ImportError:
    np=None


def model(s=None):return InitialLengthBonds.from_state(s or system(),bonds=((0,1,1),(1,2,1)),coefficients=((1,.4),))


def stretched():
    s=system();x=list(s.positions);x[0]=(x[0][0]+.2,x[0][1]+.1,x[0][2]+.15);x[2]=(x[2][0]-.15,x[2][1]+.1,x[2][2]+.05)
    return replace(s,positions=x)


def write_data(path,p,s=None):
    polynomial_data(path,polynomials()[0],s);text=path.read_text();start=text.index('Bond Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Bond Coeffs # harmonic/restrain\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in p.coefficients)+text[end:]
    text=text.replace('1 bonds',str(len(p.bonds))+' bonds').replace('1 bond types',str(max(row[0] for row in p.coefficients))+' bond types')
    text=text[:text.index('\nBonds')]+'\nBonds\n\n'+'\n'.join(f'{n} {label} {i+1} {j+1}' for n,(i,j,label) in enumerate(p.bonds,1))+'\n'
    path.write_text(text)


class InitialBondTests(TestCase):
    def test_distinct_reference_lengths_same_type_and_independent_energy(self):
        p=model();self.assertNotEqual(p.reference_lengths[0][2],p.reference_lengths[1][2]);s=system()
        self.assertEqual(evaluate(s,(p,)).energy,0.);self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*3)
        current=stretched();expected=0.
        for i,j,reference in p.reference_lengths:expected+=.4*(hypot(*current.displacement(i,j))-reference)**2
        self.assertAlmostEqual(evaluate(current,(p,)).energy,expected,delta=2e-17)
        pieces=tuple(HarmonicBonds(((i,j),),.8,reference) for i,j,reference in p.reference_lengths)
        a,b=evaluate(current,(p,),virial=True),evaluate(current,pieces,virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=3e-17)
        for x,y in zip(a.forces,b.forces):
            for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=2e-16)
        self.assertEqual(p.reference_lengths,model().reference_lengths)

    def test_cartesian_all_affine_derivatives_and_winding(self):
        s,p=stretched(),model();a=evaluate(s,(p,),virial=True);h=1e-6
        for i,axis in product(range(3),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-10)
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=2e-10)
        x=list(s.positions);x[0]=(x[0][0]+10.,*x[0][1:]);self.assertAlmostEqual(evaluate(replace(s,positions=x),(p,)).energy,a.energy,delta=3e-16)

    def test_stable_ids_zero_initial_lengths_signed_stiffness_and_serde(self):
        s=replace(system(),ids=(10,20,30));p=InitialLengthBonds.from_state(s,bonds=((10,20,19),(30,20,19)),coefficients=((19,-.4),))
        self.assertEqual(evaluate(s,(p,)).energy,0.);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        current=replace(stretched(),ids=s.ids);negative=evaluate(current,(p,)).energy
        self.assertAlmostEqual(negative,-evaluate(stretched(),(model(),)).energy,delta=1e-17)
        initial=system();x=list(initial.positions);x[0]=x[1];initial=replace(initial,positions=x)
        p=InitialLengthBonds.from_state(initial,bonds=((0,1,1),),coefficients=((1,.4),))
        self.assertEqual(p.reference_lengths,((0,1,0.),));self.assertEqual(evaluate(initial,(p,)).energy,0.)
        self.assertAlmostEqual(evaluate(system(),(p,)).energy,.4*1.1**2,delta=1e-16)

    def test_source_import_explicit_reference_and_invalid_rows(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data';write_data(path,model())
            self.assertEqual(read_lammps_data(path).typed_coefficients('Bonds','harmonic/restrain'),((1,.4),))
        p=model()
        for change in (dict(reference_lengths=()),dict(reference_lengths=(*p.reference_lengths,(0,2,1.))),
                dict(reference_lengths=(*p.reference_lengths,p.reference_lengths[0])),dict(bonds=((0,1,2),)),dict(bonds=((0,0,1),)),
                dict(coefficients=((1,float('inf')),))):
            with self.assertRaises(ValueError):replace(p,**change)
        with self.assertRaises(ValueError):InitialLengthBonds.from_state(system(),bonds=((0,9,1),),coefficients=((1,.4),))


@skipUnless(np is not None,'requires arrays extra')
class InitialBondRuns(TestCase):
    def test_baths_finite_particles_and_exact_reference_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            s,p=system(),model()
            for geometry,controls in product(({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0002,steps=8,pressure=True,**geometry,**controls))
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True))
                self.assertEqual(after[0].settings.potentials[0].reference_lengths,p.reference_lengths)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_automatic_capture_both_imported_protocols_and_deleted_files(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,model())
                params=dict(topology='system',lammps_coefficients='harmonic/restrain')
                entries=dict(initial_length_bonds=params) if dictionary else [dict(params,style='initial_length_bonds')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0].reference_lengths,model().reference_lengths)
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

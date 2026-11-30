"""Atom-plane distances: analytic gradients, permutations and complete runs."""

from dataclasses import replace
from itertools import permutations,product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import DistanceImpropers,SquaredDistanceImpropers,Cell,State,evaluate
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_from_spec,potential_spec,validate_topology
from tests.test_improper_models import system

try:
    import numpy as np
except ImportError:
    np=None


def models():
    groups=((0,1,2,3,1),(4,3,2,1,2))
    return DistanceImpropers(groups,((1,.7,.2),(2,-.3,.4))),SquaredDistanceImpropers(groups,((1,.7,.2),(2,.4,.3)))


def plane_state(h):
    return State(range(4),(1.,)*4,((.2,.3,h),(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)),((0.,)*3,)*4)


class DistanceImproperPhysics(TestCase):
    def test_independent_atom_plane_polynomials_and_first_center(self):
        for h in (-1.2,-.4,0.,.4,1.2):
            s=plane_state(h)
            for cls,values in ((DistanceImpropers,(.7,.2)),(DistanceImpropers,(-.3,.4)),
                    (SquaredDistanceImpropers,(.7,.2))):
                for group in permutations((1,2,3)):
                    p=cls(((0,*group,1),),((1,*values),));result=evaluate(s,[p],virial=True)
                    a,b=values
                    energy=a*(h*h-b)**2 if cls is SquaredDistanceImpropers else a*h*h+b*h**4
                    slope=4*a*h*(h*h-b) if cls is SquaredDistanceImpropers else 2*a*h+4*b*h**3
                    self.assertAlmostEqual(result.energy,energy,delta=2e-15)
                    self.assertAlmostEqual(result.forces[0][2],-slope,delta=3e-15)
                    self.assertEqual(result.forces[0][:2],(0.,0.))
                    self.assertAlmostEqual(result.virial[2],-h*slope,delta=4e-15)
        p=SquaredDistanceImpropers(((0,1,2,3,1),),((1,.7,.2),))
        q=replace(p,impropers=((3,0,1,2,1),))
        self.assertNotAlmostEqual(evaluate(plane_state(.4),[p]).energy,evaluate(plane_state(.4),[q]).energy)

    def test_cartesian_nine_affine_derivatives_momentum_and_torque(self):
        s=system();h=1e-6
        for p in models():
            actual=evaluate(s,[p],virial=True)
            for i,a in product(range(5),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(energies[1]-energies[0])/(2*h),delta=4e-9)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                self.assertAlmostEqual(actual.virial[indices[min(a,b),max(a,b)]],-(energies[1]-energies[0])/(2*h),delta=4e-9)
            for a in range(3):
                self.assertAlmostEqual(sum(row[a] for row in actual.forces),0.,delta=3e-15)
                b,c=(a+1)%3,(a+2)%3
                self.assertAlmostEqual(sum(x[b]*f[c]-x[c]*f[b] for x,f in zip(s.positions,actual.forces)),0.,delta=4e-15)

    def test_periodic_lattice_and_plane_permutation_invariance(self):
        s=system()
        moved=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,s.cell.cartesian((i,-i,2*i))))
            for i,row in enumerate(s.positions)))
        for p in models():
            expected=evaluate(s,[p],virial=True);actual=evaluate(moved,[p],virial=True)
            self.assertAlmostEqual(actual.energy,expected.energy,delta=4e-14)
            for a,b in zip(actual.virial,expected.virial):self.assertAlmostEqual(a,b,delta=2e-13)
            for order in permutations((1,2,3)):
                term=replace(p,impropers=((0,*order,1),))
                reference=replace(p,impropers=((0,1,2,3,1),))
                self.assertAlmostEqual(evaluate(s,[term]).energy,evaluate(s,[reference]).energy,delta=2e-15)

    def test_validation_disabled_degenerate_planes_and_safe_specification(self):
        for p in models():
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            validate_topology(p,5)
            with self.assertRaises(ValueError):validate_topology(p,4)
            for groups in (((0,1,1,3,1),),((0,True,2,3,1),),((0,1,2,3,9),),
                    ((0,1,2,3,1),(0,3,1,2,1))):
                with self.assertRaises(ValueError):replace(p,impropers=groups)
            for coefficients in (((1,.2),),((1,True,.2),),((1,float('nan'),.2),),((1,.2,.3),(1,.1,.2))):
                with self.assertRaises(ValueError):replace(p,coefficients=coefficients)
            with self.assertRaisesRegex(ValueError,'unknown'):evaluate(replace(system(),ids=(7,8,9,10,11)),[p])
            collinear=State(range(4),(1.,)*4,((0.,0.,1.),(0.,0.,0.),(1.,0.,0.),(2.,0.,0.)),((0.,)*3,)*4)
            with self.assertRaisesRegex(ValueError,'plane'):evaluate(collinear,[type(p)(((0,1,2,3,1),),(p.coefficients[0],))])
            off=type(p)(((0,1,2,3,1),),((1,0.,.3 if type(p) is SquaredDistanceImpropers else 0.),))
            self.assertEqual(evaluate(collinear,[off]).forces,((0.,)*3,)*4)
        for row in ((1,-.1,.2),(1,.2,-.1)):
            with self.assertRaises(ValueError):SquaredDistanceImpropers(((0,1,2,3,1),),(row,))


@skipUnless(np is not None,'requires arrays extra')
class DistanceImproperRuns(TestCase):
    def test_point_finite_ensembles_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell(system().cell.lengths))
        for p in models():
            for geometry in ({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)):
                for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[p],
                        dt=.0005,steps=4,pressure=True,**geometry,**bath))
                    with TemporaryDirectory() as tmp:
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=2,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_import_preserves_first_center_squared_target_deleted_protocol(self):
        from matterweave import read_lammps_data
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_datafile import FULL
        for source_style,native in (('distance','distance_impropers'),('sqdistharm','squared_distance_impropers')):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';runfile=root/'run.json'
                text=FULL+'\nImproper Coeffs # '+source_style+'\n\n1 .7 .2\n'
                data.write_text(text);imported=read_lammps_data(data)
                raw=imported.typed_coefficients('Impropers',source_style)
                self.assertEqual(raw[0][1:],tuple(map(float,imported.coefficients['Improper Coeffs'][0][1:])))
                runfile.write_text(json.dumps(dict(version=1,system=dict(file=data.name,format='lammps_data',atom_style='full'),
                    potentials=[dict(style=native,topology='system',lammps_coefficients=source_style)],dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(runfile);self.assertEqual(run.potentials[0].coefficients,raw)
                data.unlink();runfile.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'restart.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.extended_energy,b.extended_energy)

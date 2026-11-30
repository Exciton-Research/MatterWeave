"""Distinct periodic neural neighbors, primary atomic energies and cell work."""

from dataclasses import replace
from itertools import product
import json
from math import cos,exp,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import NeuralNetworkPotential,PeriodicImages,Cell,State,evaluate
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_neural_network import model
from tests.test_compact_neural_network import compact_fixture
from tests.test_weighted_neural_network import weighted_fixture
from tests.test_n2p2 import MAPPING
from tests.test_covalent_images import replicate

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State((0,1,2,3),(1.,16.,1.,40.),
        ((.3,.4,.5),(1.7,1.3,1.1),(2.2,2.4,1.8),(1.7,1.3,1.1)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(0.,)*3),
        Cell((3.2,3.4,3.6),(.4,-.2,.3)),types=(1,2,3,4))


def models():
    result=[replace(model(),excluded_types=(3,4))]
    with TemporaryDirectory() as tmp:
        for index,(writer,shape) in enumerate(((compact_fixture,'p2a'),(compact_fixture,'e'),
                (weighted_fixture,'p2a'),(weighted_fixture,'e'))):
            folder=Path(tmp)/str(index);writer(folder,subtype=shape)
            result.append(NeuralNetworkPotential.from_n2p2(folder,type_elements=MAPPING,cflength=.8,cfenergy=1.6))
    return tuple(result)


def cubic_model():
    return NeuralNetworkPotential(((2,1,.2,.1,1.6),(9,1,1,0.,1.,2.,1.6)),
        ((1,((((.3,.2),),(.07,)),)),))


def cubic_reference(r):
    f=.5*(1+cos(pi*r/1.6));df=-pi*sin(pi*r/1.6)/3.2
    g=exp(-.2*(r-.1)**2)*f;dg=exp(-.2*(r-.1)**2)*(df-.4*(r-.1)*f)
    return 1.8*g+1.2*f*f+.07,-r*(1.8*dg+2.4*f*df)/3


class NeuralImages(TestCase):
    def test_independent_cubic_radial_and_angular_energy_and_work(self):
        r=1.2;s=State((7,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((r,)*3))
        actual=evaluate(s,[PeriodicImages(cubic_model())],virial=True);energy,diagonal=cubic_reference(r)
        p=PeriodicImages(cubic_model());features=p.symmetry_values(s)
        f=.5*(1+cos(pi*r/1.6))
        self.assertAlmostEqual(features[0][0],6*exp(-.2*(r-.1)**2)*f,delta=2e-15)
        self.assertAlmostEqual(features[0][1],6*f*f,delta=2e-15)
        self.assertAlmostEqual(p.atomic_energies(s)[0],actual.energy,delta=5e-16)
        self.assertAlmostEqual(actual.energy,energy,delta=5e-16)
        for x in actual.virial[:3]:self.assertAlmostEqual(x,diagonal,delta=8e-16)
        self.assertEqual(actual.forces,((0.,)*3,));self.assertEqual(actual.virial[3:],(0.,)*3)

    def test_every_descriptor_family_matches_replicated_cells(self):
        for parent in models():
            for periodic in ((True,)*3,(True,True,False),(True,False,False),(False,)*3):
                s=replace(system(),cell=Cell(system().cell.lengths,system().cell.tilts,periodic))
                factors=tuple(3 if flag else 1 for flag in periodic);copies=factors[0]*factors[1]*factors[2]
                expanded=replicate(s,factors)
                actual=evaluate(s,[PeriodicImages(parent)],virial=True);expected=evaluate(expanded,[parent],virial=True)
                self.assertAlmostEqual(actual.energy,expected.energy/copies,delta=2e-11)
                for a,b in zip(actual.virial,expected.virial):self.assertAlmostEqual(a,b/copies,delta=2e-11)
                for i,row in enumerate(expected.forces):
                    for a,b in zip(row,actual.forces[i%len(s.ids)]):self.assertAlmostEqual(a,b,delta=2e-11)

    def test_cartesian_and_nine_affine_derivatives(self):
        h=2e-6;s=system()
        for parent in models():
            p=PeriodicImages(parent);actual=evaluate(s,[p],virial=True)
            for i,a in product(range(3),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(energies[1]-energies[0])/(2*h),delta=3e-8)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                self.assertAlmostEqual(actual.virial[indices[min(a,b),max(a,b)]],-(energies[1]-energies[0])/(2*h),delta=4e-8)

    def test_excluded_overlaps_units_aliases_unwrapped_and_validation(self):
        s=system();parent=models()[3];p=PeriodicImages(parent)
        result=evaluate(s,[p],virial=True)
        clean=State(s.ids[:3],s.masses[:3],s.positions[:3],s.velocities[:3],s.cell,types=s.types[:3])
        expected=evaluate(clean,[p],virial=True)
        self.assertEqual(result.energy,expected.energy);self.assertEqual(result.virial,expected.virial)
        self.assertEqual(result.forces[:3],expected.forces);self.assertEqual(result.forces[3],(0.,)*3)
        self.assertAlmostEqual(sum(p.atomic_energies(s)),result.energy,delta=2e-15)
        self.assertEqual(p.symmetry_values(s)[3],(0.,)*len(parent.symmetry_functions))
        aliased=evaluate(replace(s,types=(3,2,1,4)),[p])
        self.assertAlmostEqual(aliased.energy,result.energy,delta=3e-15)
        for a,b in zip(aliased.forces,result.forces):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-15)
        moved=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,s.cell.cartesian(image)))
            for row,image in zip(s.positions,((2,-1,1),(-1,2,0),(1,1,-2),(0,0,0)))))
        shifted=evaluate(moved,[p],virial=True)
        self.assertAlmostEqual(result.energy,shifted.energy,delta=2e-13)
        for a,b in zip(result.virial,shifted.virial):self.assertAlmostEqual(a,b,delta=2e-12)
        self.assertEqual(evaluate(replace(s,types=(4,)*4),[p]).forces,((0.,)*3,)*4)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with self.assertRaisesRegex(ValueError,'missing'):evaluate(replace(s,types=(1,2,3,9)),[p])
        with self.assertRaisesRegex(ValueError,'overlap'):evaluate(replace(s,positions=(s.positions[0],)*4),[p])
        with self.assertRaisesRegex(ValueError,'max_images'):evaluate(s,[replace(p,max_images=1)])
        with self.assertRaisesRegex(ValueError,'cutoff|box'):evaluate(s,[parent])


@skipUnless(np is not None,'requires arrays extra')
class NeuralImagesArrays(TestCase):
    def test_finite_ensembles_and_exact_restart(self):
        from matterweave import NoseHoover,AxisNPT,TriclinicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell(system().cell.lengths))
        for parent in models()[::2]:
            for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy')),
                        dict(npt=TriclinicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        potentials=[PeriodicImages(parent)],dt=.0001,steps=4,pressure=True,**geometry,**bath))
                    with TemporaryDirectory() as tmp:
                        path=Path(tmp)/'images.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=2,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_imported_files_deleted_before_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'nnp';weighted_fixture(directory);source=root/'run.json'
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,dt=.0001,
                potentials=[dict(style='periodic_images',pair=dict(style='neural_network',format='n2p2',file='nnp',
                    type_elements=MAPPING,cflength=.8,cfenergy=1.6))],
                stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source)
            import shutil
            shutil.rmtree(directory);source.unlink()
            frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
            actual=list(restart(path,steps=None,pressure=True));self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.extended_energy,b.extended_energy)

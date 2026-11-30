"""Embedding densities and angular moments include every periodic image."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ADP,EAM,PeriodicImages,Cell,State,evaluate
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_from_spec,potential_spec
from tests.test_adp import model as adp,write_file
from tests.test_covalent_images import replicate,system

try:
    import numpy as np
except ImportError:
    np=None


def models():
    a=adp()
    e=EAM(a.elements,a.embedding,a.density,a.pair,a.drho,a.dr,a.cutoff,masses=a.masses)
    fs=replace(e,density=(e.density[0],e.density[1],e.density[0],e.density[1]))
    return e,fs,a


def analytic_models():
    r=[i*.1 for i in range(21)]
    e=EAM(('X',),(tuple((i*.1)**2 for i in range(101)),),
        (tuple((2-x)**2 for x in r),),(tuple(.3*x*(2-x)**2 for x in r),),.1,.1,1.6)
    a=ADP(('X',),((0.,)*5,),((0.,)*21,),((0.,)*21,),((.7,)*21,),((.2,)*21,),1.,.1,1.6)
    return e,a


def analytic_reference(index,r):
    if index==0:
        rho=6*(2-r)**2;derivative=-12*(2-r)
        energy=rho*rho+.9*(2-r)**2
        return energy,(-r*(2*rho*derivative-1.8*(2-r))/3,)*3
    return 4*.2**2*r**4/3,(-16*.2**2*r**4/3,0.,0.)


class MetalImages(TestCase):
    def test_independent_density_and_anisotropic_quadrupole_stars(self):
        for index,parent in enumerate(analytic_models()):
            r=1.2;cell=Cell((r,)*3 if index==0 else (r,4.,4.))
            s=State((7,),(1.,),((.2,.3,.4),),((0.,)*3,),cell)
            result=evaluate(s,[PeriodicImages(parent)],virial=True)
            energy,diagonal=analytic_reference(index,r)
            self.assertAlmostEqual(result.energy,energy,delta=2e-14)
            for a,b in zip(result.virial[:3],diagonal):self.assertAlmostEqual(a,b,delta=6e-14)
            self.assertEqual(result.virial[3:],(0.,)*3)
            self.assertEqual(result.forces,((0.,)*3,))

    def test_all_density_forms_match_replicated_cells(self):
        for parent in models():
            for periodic in ((True,)*3,(True,True,False),(True,False,False),(False,)*3):
                s=replace(system(),cell=Cell(system().cell.lengths,system().cell.tilts,periodic))
                factors=tuple(3 if flag else 1 for flag in periodic);copies=factors[0]*factors[1]*factors[2]
                actual=evaluate(s,[PeriodicImages(parent)],virial=True)
                expanded=replicate(s,factors);expected=evaluate(expanded,[parent],virial=True)
                self.assertAlmostEqual(actual.energy,expected.energy/copies,delta=2e-12)
                for a,b in zip(actual.virial,expected.virial):self.assertAlmostEqual(a,b/copies,delta=2e-12)
                for i,row in enumerate(expected.forces):
                    for a,b in zip(row,actual.forces[i%len(s.ids)]):self.assertAlmostEqual(a,b,delta=2e-12)

    def test_coordinates_and_nine_cell_derivatives(self):
        s=system();h=2e-6
        for parent in models():
            p=PeriodicImages(parent);actual=evaluate(s,[p],virial=True)
            for i,a in product(range(2),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(energies[1]-energies[0])/(2*h),delta=1e-8)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                self.assertAlmostEqual(actual.virial[indices[min(a,b),max(a,b)]],-(energies[1]-energies[0])/(2*h),delta=2e-8)

    def test_null_aliases_overlap_and_unwrapped_images(self):
        base=system()
        s=State((7,19,41),(1.,2.,3.),base.positions+(base.positions[1],),base.velocities+((0.,)*3,),base.cell,types=(1,2,4))
        for parent in models():
            p=PeriodicImages(replace(parent,type_elements=((1,'X'),(2,'Y'),(3,'X'),(4,'NULL'))))
            first=evaluate(base,[p],virial=True);second=evaluate(s,[p],virial=True)
            self.assertEqual(first.energy,second.energy);self.assertEqual(first.virial,second.virial)
            self.assertEqual(second.forces[:2],first.forces);self.assertEqual(second.forces[2],(0.,)*3)
            self.assertEqual(evaluate(replace(base,types=(3,2)),[p]),evaluate(base,[p]))
            moved=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,s.cell.cartesian(image)))
                for row,image in zip(s.positions,((2,-1,1),(-1,2,0),(3,-2,1)))))
            result=evaluate(moved,[p],virial=True)
            self.assertAlmostEqual(result.energy,second.energy,delta=2e-12)
            for a,b in zip(result.virial,second.virial):self.assertAlmostEqual(a,b,delta=2e-12)
            self.assertEqual(evaluate(replace(s,types=(4,)*3),[p]).forces,((0.,)*3,)*3)
            with self.assertRaisesRegex(ValueError,'mapping'):evaluate(replace(s,types=(1,2,9)),[p])

    def test_view_scope_safety_limits_and_serialization(self):
        from matterweave import ImageSpecialBonds
        s=system()
        for parent in models():
            p=PeriodicImages(parent)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            evaluate(s,[p])
            with self.assertRaisesRegex(ValueError,'cutoff|box'):evaluate(s,[parent])
            with self.assertRaisesRegex(ValueError,'max_images'):evaluate(s,[replace(p,max_images=1)])
            with self.assertRaisesRegex(ValueError,'overlap'):evaluate(replace(s,positions=(s.positions[0],)*2),[p])
            with self.assertRaisesRegex(ValueError,'exclusions'):replace(p,image_special_bonds=ImageSpecialBonds(()))


@skipUnless(np is not None,'requires arrays extra')
class MetalImagesArrays(TestCase):
    def test_point_finite_ensembles_and_exact_continuations(self):
        from matterweave import NoseHoover,AxisNPT,TriclinicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),ids=(0,1),cell=Cell(system().cell.lengths))
        for parent in models():
            for geometry in ({},dict(radii=(.2,.3)),dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2)):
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

    def test_deleted_adp_file_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);coeff=root/'params.adp';source=root/'run.json';write_file(coeff,adp())
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,dt=.0001,
                potentials=[dict(style='periodic_images',pair=dict(style='adp',file=coeff.name))],
                stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source);self.assertIn(coeff,run.source_paths);coeff.unlink();source.unlink()
            frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
            actual=list(restart(path,steps=None,pressure=True));self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.potential_energy,b.potential_energy)
                self.assertEqual(a.extended_energy,b.extended_energy)

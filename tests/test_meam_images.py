"""Screened and spline MEAM image sums, owner gradients and continuation."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MEAM,MSMEAM,SplineMEAM,MEAMImages,Cell,State,evaluate,NoseHoover,IsotropicNPT,TriclinicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.meam_density import screening
from matterweave.meam_images import _ScreeningGraph
from matterweave.native import potential_from_spec,potential_spec
from tests.test_meam import CU,NI,write_library
from tests.test_meam_multistate import H,GA,write_library as write_ms
from tests.test_meam_spline import alloy_model,model as angular_model,curve,write_file
from tests.test_rebo_images import repeated

try:
    import numpy as np
except ImportError:
    np=None


def fcc(length):
    cell,_=canonical_cell(((0.,length/2,length/2),(length/2,0.,length/2),(length/2,length/2,0.)),(True,)*3)
    return State((0,),(1.,),((.1,.2,.3),),((.01,-.02,.03),),cell)


def models():
    return (MEAM((CU,NI)),MSMEAM((H,GA),(('augt1',(),0),)),alloy_model())


def alloy_state():
    return State((0,1),(1.,2.),((.1,.2,.3),(2.2,1.8,1.7)),((.01,-.02,.03),(-.01,.01,-.02)),
        Cell((4.3,4.7,5.1),(.3,-.2,.4)),types=(1,2))


def wide_screen():
    p=MEAM((CU,),(('Cmin',(1,1,1),1.),('Cmax',(1,1,1),5.)))
    s=State((0,1,2),(1.,)*3,((2.,1.,2.),(5.8,1.,2.),(3.9,4.6,2.)),((0.,)*3,)*3,
        Cell((12.,6.1,12.),periodic=(False,True,False)))
    return s,p


class MetalImagePhysics(TestCase):
    def test_all_families_match_explicit_supercell_energy_forces_and_work(self):
        for p in models():
            s=alloy_state();a=evaluate(s,(MEAMImages(p),),virial=True)
            big=repeated(s,(3,)*3);b=evaluate(big,(p,),virial=True)
            self.assertAlmostEqual(a.energy,b.energy/27,delta=2e-10)
            for i,row in enumerate(a.forces):
                for axis in range(3):
                    wanted=sum(b.forces[j][axis] for j in range(i,len(big.ids),2))/27
                    self.assertAlmostEqual(row[axis],wanted,delta=2e-9)
            for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y/27,delta=2e-9)
        s,p=wide_screen();a=evaluate(s,(MEAMImages(p),),virial=True)
        b=evaluate(repeated(s,(1,3,1)),(p,),virial=True)
        self.assertAlmostEqual(a.energy,b.energy/3,delta=1e-11)
        for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y/3,delta=1e-10)

    def test_cartesian_and_nine_affine_derivatives_in_all_families(self):
        h=1e-6;indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for s,parent in [(alloy_state(),p) for p in models()]+[wide_screen()]:
            p=MEAMImages(parent);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(len(s.ids)),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=1e-5)
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),(p,)).energy)
                self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=1e-5)

    def test_translated_screeners_outside_density_cutoff_are_retained(self):
        s,p=wide_screen();radius=p.cutoff*sqrt(max(max(row) for row in p._parameters.bounds))
        graph=_ScreeningGraph(s,p,radius,100000,100000);neighbors=[[] for i in graph.ids]
        for i,j,delta,squared in graph._meam_pairs:
            neighbors[i].append((j,tuple(-x for x in delta),squared));neighbors[j].append((i,delta,squared))
        vector=tuple(b-a for a,b in zip(s.positions[0],s.positions[1]));squared=sum(x*x for x in vector)
        value,gradients=screening(p._parameters,0,0,0,1,vector,squared,neighbors,[0]*len(graph.ids))
        self.assertTrue(0.<value<1.)
        self.assertTrue(any(sum(x*x for x in v)>p.cutoff**2 and any(g) for k,v,g in gradients if k!=1))
        truncated=[[row for row in adjacent if row[2]<p.cutoff**2] for adjacent in neighbors]
        wrong,_=screening(p._parameters,0,0,0,1,vector,squared,truncated,[0]*len(graph.ids))
        self.assertNotEqual(value,wrong)

    def test_independent_cohesive_and_angular_self_image_limits(self):
        for p,s,wanted in ((MEAM((CU,)),fcc(3.62),-3.54),(MSMEAM((GA,)),fcc(4.247),-2.897)):
            a=evaluate(s,(MEAMImages(p),),virial=True)
            self.assertEqual(a.forces,((0.,)*3,));self.assertAlmostEqual(a.energy,wanted,delta=1e-9)
        quadratic=curve(lambda n:n*n,lambda n:2*n,(-20.,-10.,0.,10.,20.))
        p=replace(angular_model(),embedding=(quadratic,));s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.6,)*3))
        # 26 unit neighbor directions sum to zero. Their unordered cosine
        # sum is -26/2, so the quadratic embedding energy is 169.
        a=evaluate(s,(MEAMImages(p),),virial=True);self.assertAlmostEqual(a.energy,169.,delta=2e-12)
        self.assertEqual(a.forces,((0.,)*3,));self.assertLess(max(map(abs,a.virial)),2e-12)

    def test_winding_permutation_null_types_domains_and_serialization(self):
        for parent in models():
            p=MEAMImages(parent);s=alloy_state();a=evaluate(s,(p,),virial=True)
            shift=s.cell.cartesian((7,-5,3));x=(tuple(v+d for v,d in zip(s.positions[0],shift)),s.positions[1])
            b=evaluate(replace(s,positions=x),(p,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=1e-10)
            rev=replace(s,ids=s.ids[::-1],types=s.types[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1],masses=s.masses[::-1])
            b=evaluate(rev,(p,),virial=True)
            for x,y in zip(a.forces,b.forces[::-1]):
                for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=2e-10)
            mapping=tuple(parent.type_elements)+((3,None),)
            ignored=replace(s,ids=(0,1,2),masses=(1.,2.,1.),charges=(0.,)*3,types=(1,2,3),
                positions=(*s.positions,s.positions[0]),velocities=(*s.velocities,(0.,)*3))
            b=evaluate(ignored,(MEAMImages(replace(parent,type_elements=mapping)),),virial=True)
            self.assertEqual(a.energy,b.energy);self.assertEqual(b.forces[-1],(0.,)*3)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
            for cell in (None,Cell((20.,)*3)):
                ordinary=replace(s,cell=cell);self.assertEqual(evaluate(ordinary,(parent,),virial=True),evaluate(ordinary,(p,),virial=True))
            for options in (dict(max_images=0),dict(max_sites=False),dict(max_sites=3.)):
                with self.assertRaises(ValueError):replace(p,**options)
            with self.assertRaises(ValueError):evaluate(s,(replace(p,max_sites=2),))
            with self.assertRaises(ValueError):evaluate(s,(replace(p,max_images=1),))


@skipUnless(np is not None,'requires arrays extra')
class MetalImageRuns(TestCase):
    def test_each_family_point_sphere_body_and_four_baths_continue_exactly(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        parents=(MEAM((CU,)),MSMEAM((GA,)),alloy_model())
        with TemporaryDirectory() as tmp:
            for parent in parents:
                s=fcc(3.62 if type(parent) is MEAM else 4.247) if type(parent) is not SplineMEAM else replace(fcc(4.),cell=Cell((2.6,)*3))
                p=MEAMImages(parent);cls=TriclinicNPT if any(s.cell.tilts) else IsotropicNPT
                for geometry in ({},dict(radii=(.2,),angular_velocities=((.1,.2,.3),)),
                        dict(semiaxes=((.2,.3,.4),),angular_momenta=((.01,.02,.03),))):
                    for control in ({},dict(nvt=NoseHoover(.01,.1)),dict(npt=cls(.01,.001,.1,1.)),dict(thermostat=Langevin(.01,.1,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(p,),
                            dt=.00002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2])
                        for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                            for name in ('positions','velocities','forces','radii','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_library_parameter_spline_files_and_staged_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for kind in ('meam','meam_ms','meam_spline'):
            for dictionary in (False,True):
                with TemporaryDirectory() as tmp:
                    root=Path(tmp);library=root/'material';parameter=root/'settings';source=root/'run.json'
                    if kind=='meam_spline':write_file(library,alloy_model());parent=dict(style=kind,file=library.name)
                    else:
                        (write_library if kind=='meam' else write_ms)(library)
                        parameter.write_text('Cmin(1,1,1)=0.8\n');parent=dict(style=kind,file=library.name,parameter_file=parameter.name,
                            elements=['Cu','Ni'] if kind=='meam' else ['H','Ga4'])
                    params=dict(model=parent);entries=dict(meam_images=params) if dictionary else [dict(params,style='meam_images')]
                    s=alloy_state();source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                        types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=entries,dt=.00002,
                        stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.01,tdamp=.1))])))
                    run=read_run(source);library.unlink();source.unlink()
                    if parameter.exists():parameter.unlink()
                    frames=list(run_protocol(run,pressure=True));path=root/'state.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

"""Reactive periodic image identities, three-hop closure and exact phase reuse."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (REBO,REBOImages,GaussianPair,Cell,State,evaluate,NoseHoover,TriclinicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from matterweave.neighbors import image_pairs
from tests.test_rebo import model,cluster,write_file

try:
    import numpy as np
except ImportError:
    np=None


def graphene(buckling=.12):
    b=1.42;cell=Cell((sqrt(3)*b,1.5*b,10.),(sqrt(3)*b/2,0.,0.),(True,True,False))
    return State((0,1),(1.,)*2,((.12,.18,5.),(.12,.18+b,5.+buckling)),
        ((.01,-.02,.03),(-.01,.01,-.02)),cell)


def diamond():
    a=3.57;vectors=((0.,a/2,a/2),(a/2,0.,a/2),(a/2,a/2,0.));cell,rotation=canonical_cell(vectors,(True,)*3)
    x=((.13,.14,.15),(.13+a/4+.025,.14+a/4-.01,.15+a/4+.015))
    return State((0,1),(1.,)*2,tuple(rotate(rotation,v) for v in x),((.01,-.02,.03),(-.01,.01,-.02)),cell)


def chain():
    return State((0,1),(1.,)*2,((.15,4.,5.),(1.25,4.,5.)),((.01,-.02,.03),(-.01,.01,-.02)),
        Cell((2.8,10.,10.),periodic=(True,False,False)),types=(1,2))


def repeated(state,counts):
    """Point supercells for validation, in cell-major/owner-minor order."""
    owners=[];positions=[]
    for translation in product(*(range(n) for n in counts)):
        delta=state.cell.cartesian(translation)
        for i,x in enumerate(state.positions):owners.append(i);positions.append(tuple(a+b for a,b in zip(x,delta)))
    lx,ly,lz=state.cell.lengths;xy,xz,yz=state.cell.tilts;nx,ny,nz=counts
    cell=Cell((nx*lx,ny*ly,nz*lz),(ny*xy,nz*xz,nz*yz),state.cell.periodic)
    return State(range(len(owners)),tuple(state.masses[i] for i in owners),positions,
        tuple(state.velocities[i] for i in owners),cell,types=tuple(state.types[i] for i in owners),
        charges=tuple(state.charges[i] for i in owners))


class ReactiveImagePhysics(TestCase):
    def test_explicit_supercells_match_energy_owner_forces_and_full_cell_work(self):
        p=model();images=REBOImages(p)
        for s,counts in ((graphene(),(4,4,1)),(diamond(),(4,4,4)),(chain(),(6,1,1))):
            big=repeated(s,counts);actual=evaluate(s,(images,),virial=True);reference=evaluate(big,(p,),virial=True)
            copies=len(big.ids)//len(s.ids)
            self.assertAlmostEqual(actual.energy,reference.energy/copies,delta=5e-11)
            for i,row in enumerate(actual.forces):
                expected=tuple(sum(reference.forces[j][a] for j in range(i,len(big.ids),len(s.ids)))/copies for a in range(3))
                for value,wanted in zip(row,expected):self.assertAlmostEqual(value,wanted,delta=5e-10)
            for value,wanted in zip(actual.virial,reference.virial):self.assertAlmostEqual(value,wanted/copies,delta=5e-10)

    def test_cartesian_and_nine_affine_derivatives_for_nonplanar_and_mixed_stars(self):
        p=REBOImages(model());h=1e-6;indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for s in (graphene(),chain(),diamond()):
            actual=evaluate(s,(p,),virial=True)
            for i,a in product(range(len(s.ids)),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=5e-6)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    values.append(evaluate(replace(s,positions=x,cell=cell),(p,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=1e-5)

    def test_repeated_self_images_have_zero_owner_force_and_finite_fractional_stress(self):
        p=REBOImages(model());s=State((7,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.85,)*3))
        result=evaluate(s,(p,),virial=True);self.assertEqual(result.forces,((0.,)*3,))
        self.assertGreater(abs(result.virial[0]),1.)
        for a in range(3):
            values=[]
            for sign in (-1,1):
                factor=1+sign*1e-6;cell=Cell(tuple(v*factor if i==a else v for i,v in enumerate(s.cell.lengths)))
                x=tuple(tuple(v*factor if i==a else v for i,v in enumerate(row)) for row in s.positions)
                values.append(evaluate(replace(s,positions=x,cell=cell),(p,)).energy)
            self.assertAlmostEqual(result.virial[a],-(values[1]-values[0])/2e-6,delta=2e-6)
        with self.assertRaises(ValueError):evaluate(s,(replace(p,max_images=1),))
        with self.assertRaises(ValueError):evaluate(s,(replace(p,max_sites=3),))

    def test_owner_winding_permutations_null_mapping_and_large_cell_identity(self):
        p=REBOImages(model());s=graphene();actual=evaluate(s,(p,),virial=True)
        winding=s.cell.cartesian((7,-5,0));x=(tuple(a+b for a,b in zip(s.positions[0],winding)),s.positions[1])
        for other in (replace(s,positions=x),replace(s,ids=s.ids[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1])):
            result=evaluate(other,(p,),virial=True);self.assertAlmostEqual(result.energy,actual.energy,delta=5e-11)
            order=(1,0) if other.ids!=s.ids else (0,1)
            for i,j in enumerate(order):
                for a,b in zip(result.forces[i],actual.forces[j]):self.assertAlmostEqual(a,b,delta=5e-10)
        excluded=REBOImages(model(type_elements=((1,'C'),(2,'H'),(3,None))))
        extra=replace(s,ids=(0,1,8),masses=(1.,)*3,types=(1,1,3),charges=(0.,)*3,
            positions=(*s.positions,(1e100,1e100,1e100)),velocities=(*s.velocities,(0.,)*3))
        result=evaluate(extra,(excluded,),virial=True);self.assertEqual(result.forces[2],(0.,)*3)
        self.assertAlmostEqual(result.energy,actual.energy,delta=5e-11)
        large=cluster('dihedral');self.assertEqual(evaluate(large,(p,),virial=True),evaluate(large,(p.model,),virial=True))
        self.assertEqual(evaluate(replace(large,cell=None),(p,),virial=True),evaluate(replace(large,cell=None),(p.model,),virial=True))

    def test_explicit_integer_image_translations_and_serialization_guards(self):
        s=State((1,3),(1.,)*2,((4.1,.2,.3),(.4,.6,.8)),((0.,)*3,)*2,Cell((2.,2.3,2.7),(.4,-.2,.3)))
        plain=list(image_pairs(s,3.));translated=list(image_pairs(s,3.,with_shifts=True))
        self.assertEqual(plain,[row[:4] for row in translated])
        for i,j,delta,squared,shift in translated:
            vector=s.cell.cartesian(shift)
            for a in range(3):self.assertAlmostEqual(delta[a],s.positions[i][a]-s.positions[j][a]-vector[a],delta=2e-15)
        p=REBOImages(model());self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        for arguments in (dict(max_images=0),dict(max_sites=False),dict(max_sites=3.)):
            with self.assertRaises(ValueError):replace(p,**arguments)
        with self.assertRaises(ValueError):REBOImages(GaussianPair())
        class CustomREBO(REBO):pass
        with self.assertRaises(ValueError):REBOImages(CustomREBO(p.model.parameters,p.model.angular))


@skipUnless(np is not None,'requires arrays extra')
class ReactiveImageRuns(TestCase):
    def test_point_and_body_baths_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=diamond();p=REBOImages(model())
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*2,angular_velocities=((.1,.2,.3),)*2),
                    dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2)):
                for control in ({},dict(nvt=NoseHoover(.01,.1)),dict(npt=TriclinicNPT(.01,.001,.1,1.)),dict(thermostat=Langevin(.01,.1,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        potentials=(p,),dt=.00002,steps=6,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','radii','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_potential_file_and_protocol_continuation_both_json_forms(self):
        from matterweave.array_md import periodic_md
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=diamond()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);file=root/'carbon.rebo';source=root/'run.json';write_file(file,model())
                params=dict(model=dict(style='rebo',file=file.name))
                entries=dict(rebo_images=params) if dictionary else [dict(params,style='rebo_images')]
                source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,
                    tilts=s.cell.tilts,potentials=entries,dt=.00002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.01,tdamp=.1))])))
                run=read_run(source);file.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

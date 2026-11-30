"""Adaptive hydrocarbon image identities, screening, torsion and restart."""

from dataclasses import replace
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (AIREBOImages,REBOImages,Cell,State,evaluate,NoseHoover,IsotropicNPT,TriclinicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_from_spec,potential_spec
from tests.test_airebo import model as fixture_model,state,write_file
from tests.test_rebo import model as rebo
from tests.test_rebo_images import graphene,diamond,chain,repeated

try:
    import numpy as np
except ImportError:
    np=None


KINDS=('airebo','airebo-morse','airebo-bc')


def model(kind,**options):
    return fixture_model(kind,cutoff_min=None,**options)


def periodic_switch():
    s=state('bond-order')
    return replace(s,positions=tuple(tuple(v-5.8 for v in row) for row in s.positions),
        cell=Cell((8.2,12.,12.),(.3,0.,0.),(True,False,False)))


class AdaptiveImagePhysics(TestCase):
    def test_all_families_flags_against_explicit_supercells(self):
        for kind in KINDS:
            for lj,torsion in product((False,True),repeat=2):
                p=model(kind,cutoff_scale=1.4,lj=lj,torsion=torsion)
                for s in (graphene(),chain()):
                    a=evaluate(s,(AIREBOImages(p),),virial=True)
                    big=repeated(s,tuple(6 if flag else 1 for flag in s.cell.periodic));b=evaluate(big,(p,),virial=True)
                    copies=len(big.ids)//len(s.ids)
                    self.assertAlmostEqual(a.energy,b.energy/copies,delta=5e-11)
                    for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y/copies,delta=5e-10)
                    for i,force in enumerate(a.forces):
                        for axis in range(3):
                            wanted=sum(b.forces[j][axis] for j in range(i,len(big.ids),len(s.ids)))/copies
                            self.assertAlmostEqual(force[axis],wanted,delta=5e-10)

    def test_cartesian_and_nine_affine_work_with_torsion_and_inner_switches(self):
        h=1e-6;indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for kind in KINDS:
            p=AIREBOImages(model(kind,cutoff_scale=1.4))
            for s in (graphene(),periodic_switch()):
                a=evaluate(s,(p,),virial=True)
                for i,axis in product(range(len(s.ids)),range(3)):
                    energies=[]
                    for sign in (-1,1):
                        positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h
                        energies.append(evaluate(replace(s,positions=positions),(p,)).energy)
                    self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=5e-6)
                for first,second in product(range(3),repeat=2):
                    energies=[]
                    for sign in (-1,1):
                        transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                        cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                        positions=tuple(rotate(rotation,transform(row)) for row in s.positions)
                        energies.append(evaluate(replace(s,positions=positions,cell=cell),(p,)).energy)
                    self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=5e-6)

    def test_independent_lj_morse_self_image_sums_and_cutoff_switch(self):
        for kind in KINDS:
            for scale,length in ((1.4,4.5),(1.4,4.76),(3.,5.7)):
                term=model(kind,cutoff_scale=scale);c=term.parameters
                s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((length,)*3))
                result=evaluate(s,(AIREBOImages(term),),virial=True);energy=0.;work=[0.]*6
                for shift in product(range(-2,3),repeat=3):
                    if not any(shift):continue
                    r=length*sqrt(sum(n*n for n in shift))
                    if r>=scale*c[59]:continue
                    if kind=='airebo-morse':
                        x=exp(-c[68]*(r-c[71]));radial=c[65]*x*(x-2.);derivative=2*c[65]*c[68]*x*(1.-x)
                    else:
                        sixth=(c[59]/r)**6;radial=4*c[56]*sixth*(sixth-1.);derivative=24*c[56]*sixth*(1.-2*sixth)/r
                    lo,hi=term.cutoff_min*c[59],scale*c[59];t=max(0.,(r-lo)/(hi-lo));fc=1.-t*t*(3.-2*t)
                    df=6.*(t*t-t)/(hi-lo) if r>lo else 0.
                    energy+=.5*radial*fc;force=-(derivative*fc+radial*df)/r
                    for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):work[k]+=.5*force*length**2*shift[a]*shift[b]
                self.assertEqual(result.forces,((0.,)*3,));self.assertAlmostEqual(result.energy,energy,delta=1e-15)
                for a,b in zip(result.virial,work):self.assertAlmostEqual(a,b,delta=1e-14)

    def test_winding_permutation_null_mapping_and_ordinary_forwarding(self):
        for kind in KINDS:
            term=model(kind,cutoff_scale=1.4);p=AIREBOImages(term);s=graphene();a=evaluate(s,(p,),virial=True)
            shift=s.cell.cartesian((7,-5,0));positions=(tuple(x+d for x,d in zip(s.positions[0],shift)),s.positions[1])
            b=evaluate(replace(s,positions=positions),(p,),virial=True)
            self.assertAlmostEqual(a.energy,b.energy,delta=2e-13)
            reversed_state=replace(s,ids=s.ids[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1])
            b=evaluate(reversed_state,(p,),virial=True)
            for x,y in zip(a.forces,b.forces[::-1]):
                for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=2e-12)
            ignored=replace(s,ids=(0,1,2),masses=(1.,)*3,charges=(0.,)*3,types=(1,1,3),
                positions=(*s.positions,s.positions[0]),velocities=(*s.velocities,(0.,)*3))
            b=evaluate(ignored,(AIREBOImages(replace(term,type_elements=((1,'C'),(2,'H'),(3,None)))),),virial=True)
            self.assertEqual(b.forces[-1],(0.,)*3);self.assertEqual(a.energy,b.energy)
            for cell in (None,Cell((40.,)*3)):
                ordinary=replace(state('torsion'),cell=cell)
                self.assertEqual(evaluate(ordinary,(term,),virial=True),evaluate(ordinary,(p,),virial=True))

    def test_nested_serialization_guards_limits_and_family_terms(self):
        s=graphene()
        for kind in KINDS:
            p=AIREBOImages(model(kind,cutoff_scale=1.4))
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
            for options in (dict(max_images=0),dict(max_sites=False),dict(max_sites=3.)):
                with self.assertRaises(ValueError):replace(p,**options)
            with self.assertRaises(ValueError):evaluate(s,(replace(p,max_sites=2),))
            with self.assertRaises(ValueError):evaluate(s,(replace(p,max_images=1),))
            full=evaluate(s,(p,)).energy
            self.assertNotEqual(full,evaluate(s,(replace(p,model=replace(p.model,torsion=False)),)).energy)
            self.assertNotEqual(full,evaluate(s,(replace(p,model=replace(p.model,lj=False)),)).energy)
            with self.assertRaises(ValueError):REBOImages(p.model)
        with self.assertRaises(ValueError):AIREBOImages(rebo())


@skipUnless(np is not None,'requires arrays extra')
class AdaptiveImageRuns(TestCase):
    def test_all_families_and_geometries_under_all_baths_continue_exactly(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for kind in KINDS:
                p=AIREBOImages(model(kind,cutoff_scale=1.4))
                for geometry in ({},dict(radii=(.2,),angular_velocities=((.1,.2,.3),)),
                        dict(semiaxes=((.2,.3,.4),),angular_momenta=((.01,.02,.03),))):
                    for control in ({},dict(nvt=NoseHoover(.01,.1)),dict(npt=IsotropicNPT(.01,.001,.1,1.)),dict(thermostat=Langevin(.01,.1,81))):
                        frames=list(periodic_md(((.1,.2,.3),),((.01,-.02,.03),),(4.5,)*3,masses=(1.,),
                            potentials=(p,),dt=.00002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2])
                        for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                            for name in ('positions','velocities','forces','radii','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

                # A real-mass triclinic trajectory reproduces the pressure
                # rounding boundary that depends on NumPy versus JSON tilts.
                s=diamond();masses=(12.011*1.0364269e-4,)*2
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=masses,potentials=(p,),
                    dt=.000002,steps=12,pressure=True,npt=TriclinicNPT(.005,.0001,.1,1.,mtk=False,tchain=3,pchain=3)))
                path=Path(tmp)/'triclinic.npz';save_checkpoint(path,frames[6])
                for a,b in zip(restart(path,steps=6,pressure=True),frames[6:]):
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.potential_energy,b.potential_energy)
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)

    def test_deleted_nested_files_protocols_and_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=diamond()
        for kind in KINDS:
            for dictionary in (False,True):
                with TemporaryDirectory() as tmp:
                    root=Path(tmp);file=root/'carbon.airebo';source=root/'run.json';write_file(file,model(kind))
                    params=dict(model=dict(style=kind.replace('-','_'),file=file.name,cutoff_scale=1.4))
                    entries=dict(airebo_images=params) if dictionary else [dict(params,style='airebo_images')]
                    source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                        box=s.cell.lengths,tilts=s.cell.tilts,potentials=entries,dt=.00002,
                        stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.01,tdamp=.1))])))
                    run=read_run(source);file.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                    path=root/'saved.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

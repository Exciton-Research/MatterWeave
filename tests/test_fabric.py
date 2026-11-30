"""Independent fabric moments, exact direction limits and sampled contact forces."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,hypot,sin
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,fabric_tensors,contact_fabric,FabricTensors,
    SpecialBonds,NMPair)
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


ALL=('contact','branch','force/normal','force/tangential')
BRANCHES=((1.,.2,.3),(.1,1.2,.4),(.3,.2,1.4),(.7,-.5,.2),(-.2,.8,-.6),(.4,.5,.9))


def oracle(branches,normal,tangent):
    """100-digit literal normalized tensor equations, without scale factoring."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;vectors=tuple(tuple(map(D,row)) for row in branches);radii=tuple(sum(v*v for v in row).sqrt() for row in vectors);directions=tuple(tuple(v/r for v in row) for row,r in zip(vectors,radii));axes=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));phi=tuple(sum(row[a]*row[b] for row in directions)/len(vectors) for a,b in axes);trace=sum(phi[:3]);contact=tuple(D('7.5')*(v-(trace/3 if k<3 else 0)) for k,v in enumerate(phi));denominator=tuple(1+sum(contact[k]*row[a]*row[b]*(1 if a==b else 2) for k,(a,b) in enumerate(axes)) for row in directions)
        def moment(weights):return tuple(sum(weight*row[a]*row[b]/d for weight,row,d in zip(weights,directions,denominator)) for a,b in axes)
        branch=moment(radii);fn=moment(tuple(map(D,normal)));ft=moment(tuple(map(D,tangent)))
        def deviator(tensor,factor,reference):
            trace=sum(tensor[:3]);return tuple(factor*(v-(trace/3 if k<3 else 0))/reference for k,v in enumerate(tensor))
        return tuple(tuple(map(float,row)) for row in (contact,deviator(branch,D('7.5'),sum(branch[:3])),deviator(fn,D('7.5'),sum(fn[:3])),deviator(ft,D(5),sum(fn[:3]))))


class FabricPhysics(TestCase):
    def test_exact_isotropic_and_uniaxial_all_tensor_conventions(self):
        branches=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.));r=fabric_tensors(branches,attributes=ALL,normal_forces=(2.,)*3,tangential_forces=(1.,)*3);self.assertIsInstance(r,FabricTensors);self.assertEqual(r.count,3);self.assertEqual(r.vector,(0.,)*24)
        r=fabric_tensors(((1.,0.,0.),(2.,0.,0.)),attributes=ALL,normal_forces=(2.,2.),tangential_forces=(1.,1.));expected=(5.,-2.5,-2.5,0.,0.,0.)
        for row in r.tensors[:3]:
            for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=1e-15)
        for a,b in zip(r.tensors[3],(5/3,-5/6,-5/6,0.,0.,0.)):self.assertAlmostEqual(a,b,delta=3e-16)
        self.assertEqual(r.denominators,(6.,6.));self.assertEqual(fabric_tensors((),attributes=ALL).vector,(0.,)*24)

    def test_100_digit_literal_equations_and_independent_force_scales(self):
        normal=(1.,2.,3.,4.,2.5,1.5);tangent=(.1,.2,.4,.3,.5,.2);expected=oracle(BRANCHES,normal,tangent);r=fabric_tensors(BRANCHES,attributes=ALL,normal_forces=normal,tangential_forces=tangent)
        for first,second in zip(r.tensors,expected):
            for a,b in zip(first,second):self.assertAlmostEqual(a,b,delta=3e-15)
        for length,force in product((1e-200,1e200),(1e-200,1e200)):
            branches=tuple(tuple(v*length for v in row) for row in BRANCHES);actual=fabric_tensors(branches,attributes=ALL,normal_forces=tuple(v*force for v in normal),tangential_forces=tuple(v*force for v in tangent))
            for first,second in zip(actual.tensors,r.tensors):
                for a,b in zip(first,second):self.assertAlmostEqual(a,b,delta=4e-15)
        axes=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.));r=fabric_tensors(axes,attributes=ALL,normal_forces=(1e-300,)*3,tangential_forces=(1e300,)*3);self.assertEqual(r.tensors[3],(0.,)*6)

    def test_rotation_covariance_and_contact_reversal(self):
        angle=.37;c=cos(angle);s=sin(angle);rotate=lambda v:(c*v[0]-s*v[1],s*v[0]+c*v[1],v[2]);normal=(1.,)*6;tangent=(.3,)*6;a=fabric_tensors(BRANCHES,attributes=ALL,normal_forces=normal,tangential_forces=tangent);b=fabric_tensors(tuple(rotate(row) for row in BRANCHES),attributes=ALL,normal_forces=normal,tangential_forces=tangent)
        for first,second in zip(a.tensors,b.tensors):
            xx,yy,zz,xy,xz,yz=first;expected=(c*c*xx+s*s*yy-2*c*s*xy,s*s*xx+c*c*yy+2*c*s*xy,zz,c*s*(xx-yy)+(c*c-s*s)*xy,c*xz-s*yz,s*xz+c*yz)
            for x,y in zip(second,expected):self.assertAlmostEqual(x,y,delta=4e-15)
        reversed_branches=tuple(tuple(-v for v in row) for row in BRANCHES);self.assertEqual(fabric_tensors(reversed_branches,attributes=ALL,normal_forces=normal,tangential_forces=tangent),a)

    def test_geometry_type_filters_groups_force_provider_and_saved_samples(self):
        s=system();p=NMPair(epsilon=.03);calls=[]
        def provider(contact):calls.append(contact.ids);return p.radial(contact.distance)[1],.1
        r=contact_fabric(s,cutoff=2.8,attributes=ALL,force_provider=provider);self.assertEqual(r.count,6);self.assertEqual(len(calls),6);self.assertEqual(r.fabric,fabric_tensors(tuple(row.displacement for row in r.contacts),attributes=ALL,normal_forces=r.normal_forces,tangential_forces=r.tangential_forces))
        calls.clear();contact_fabric(s,cutoff=2.8,force_provider=provider);self.assertEqual(calls,[])
        selected=contact_fabric(s,cutoff=2.8,ids=s.ids[::2]);self.assertEqual(selected.count,1);filtered=contact_fabric(s,cutoff=2.8,type_pairs=((1,2),));self.assertEqual(filtered.count,4);self.assertEqual(contact_fabric(s,cutoff=2.8,type_pairs=(('1,2','1*2'),)).count,6);self.assertEqual(contact_fabric(s,cutoff=2.8,type_pairs=()).count,0)
        contact=r.contacts[0];self.assertEqual(contact.shift,(0,0,0));fn,ft=contact.components((2.,3.,4.));self.assertGreaterEqual(ft,0.);self.assertAlmostEqual(fn,sum(v*n for v,n in zip((2.,3.,4.),contact.normal)),delta=1e-15)
        special=SpecialBonds((contact.ids,),lj=(0.,0.,0.),coul=(0.,0.,0.));self.assertEqual(contact_fabric(s,cutoff=2.8,special_bonds=special).count,5)

    def test_periodic_self_contacts_and_supercell_tensors(self):
        small=State((17,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1.,)*3),radii=(.51,));positions=tuple(tuple(map(float,row)) for row in product(range(3),repeat=3));large=State(range(27),(1.,)*27,positions,((0.,)*3,)*27,Cell((3.,)*3),radii=(.51,)*27);a=contact_fabric(small,images=True);b=contact_fabric(large);self.assertEqual(a.count,3);self.assertEqual(b.count,81);self.assertEqual(a.vector,(0.,)*12);self.assertEqual(a.vector,b.vector);self.assertEqual({tuple(abs(v) for v in row.shift) for row in a.contacts},{(1,0,0),(0,1,0),(0,0,1)})
        for row in a.contacts:
            self.assertEqual(row.ids,(17,17));self.assertAlmostEqual(hypot(*row.displacement),1.);self.assertEqual(row.displacement,tuple(-v for v in small.cell.cartesian(row.shift)))

    def test_singular_normalizations_unused_outputs_and_invalid_inputs(self):
        singular=((1.,0.,0.),(2.,0.,0.),(3.,0.,0.),(0.,1.,0.),(0.,0.,1.));self.assertEqual(fabric_tensors(singular,attributes='contact').contact_tensor,(2.,-1.,-1.,0.,0.,0.))
        with self.assertRaises(ValueError):fabric_tensors(singular)
        with self.assertRaises(ValueError):fabric_tensors(((1.,0.,0.),),attributes='force/normal',normal_forces=(0.,))
        for kwargs in (dict(attributes=()),dict(attributes=('unknown',)),dict(max_contacts=1),dict(normal_forces=(1.,)),dict(tangential_forces=(-1.,)*6)):
            with self.assertRaises(ValueError):fabric_tensors(BRANCHES,**kwargs)
        with self.assertRaises(ValueError):fabric_tensors(((0.,)*3,))
        for kwargs in (dict(attributes=ALL),dict(force_provider=3),dict(max_contacts=1),dict(max_terms=1),dict(type_pairs=((1,),)),dict(type_pairs=(('1,',2),)),dict(ids=(999,))):
            with self.assertRaises(ValueError):contact_fabric(system(),cutoff=2.8,**kwargs)
        if np is not None:self.assertEqual(fabric_tensors(np.array(BRANCHES)),fabric_tensors(BRANCHES))


@skipUnless(np is not None,'requires arrays extra')
class FabricContinuation(TestCase):
    def test_fabric_samples_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return contact_fabric(current,cutoff=2.8,attributes=ALL,force_provider=lambda contact:(p.radial(contact.distance)[1],.1))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

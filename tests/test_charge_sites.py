"""Implicit TIP4P geometry, electric work, projected forces and continuation."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (TIP4PCharges,ElectricField,Coulomb,Ewald,PPPM,CoulombShiftedForce,
    Cell,State,SpecialBonds,PeriodicImages,ImageSpecialBonds,evaluate)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.potentials import _cross

try:
    import numpy as np
except ImportError:
    np=None


THETA=105.*pi/180.
WATERS=((0,1,2),(3,4,5))
BONDS=((0,1),(0,2),(3,4),(3,5))


def system():
    return State(range(8),(16.,1.,1.)*2+(3.,4.),
        ((2.,2.,2.),(3.,2.,2.),(2.+cos(THETA),2.+sin(THETA),2.),
         (4.2,3.,2.4),(4.2,3.8,3.),(4.2+sin(THETA),3.+.8*cos(THETA),2.4+.6*cos(THETA)),
         (4.5,5.5,4.2),(5.6,5.7,4.3)),
        ((.02,.01,-.01),)*3+((-.01,.02,.01),)*3+((.01,-.02,.01),(-.01,.01,-.02)),
        Cell((12.,)*3),types=(1,2,2)*2+(3,4),charges=(-1.,.5,.5)*2+(.2,-.2))


def model(kernel=None):
    special=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3)
    return TIP4PCharges(WATERS,Coulomb(cutoff=4.5,special_bonds=special) if kernel is None else kernel,
        distance=.15,bond_length=1.,angle=THETA)


def image_system():
    s=State(range(3),(16.,1.,1.),((.1,.1,.1),(.9,.1,.1),(.1,.9,.1)),((0.,)*3,)*3,
        Cell((2.4,)*3),types=(1,2,2),charges=(-1.,.5,.5))
    exclusions=ImageSpecialBonds(((0,1,0,0,0),(0,2,0,0,0)),coul=(0.,)*3)
    return s,TIP4PCharges(((0,1,2),),PeriodicImages(Coulomb(cutoff=3.6),image_special_bonds=exclusions),
        distance=.12,bond_length=.8,angle=pi/2)


def image_replica(count=4):
    s,m=image_system();positions=[];waters=[];edges=[]
    for number,translation in enumerate(product(range(count),repeat=3)):
        offset=3*number
        positions.extend(tuple(x+2.4*d for x,d in zip(row,translation)) for row in s.positions)
        waters.append((offset,offset+1,offset+2));edges.extend(((offset,offset+1),(offset,offset+2)))
    replica=State(range(len(positions)),s.masses*count**3,positions,((0.,)*3,)*len(positions),
        Cell((2.4*count,)*3),types=s.types*count**3,charges=s.charges*count**3)
    special=SpecialBonds(edges,lj=(0.,)*3,coul=(0.,)*3)
    return replica,TIP4PCharges(waters,Coulomb(cutoff=3.6,special_bonds=special),
        distance=.12,bond_length=.8,angle=pi/2)


class ChargeSitePhysics(TestCase):
    def test_opc_geometry_persistent_ids_and_storage_permutation(self):
        s=system();m=replace(model(),distance=.1594,bond_length=.8724,angle=103.6*pi/180)
        actual=evaluate(s,(m,),virial=True)
        ids=(91,-7,204,18,402,73,6,88);order=(6,2,4,0,7,1,5,3)
        shuffled=replace(s,ids=tuple(ids[i] for i in order),masses=tuple(s.masses[i] for i in order),
            positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),
            types=tuple(s.types[i] for i in order),charges=tuple(s.charges[i] for i in order))
        special=SpecialBonds(tuple((ids[a],ids[b]) for a,b in BONDS),lj=(0.,)*3,coul=(0.,)*3)
        remapped=replace(m,waters=tuple(tuple(ids[i] for i in water) for water in WATERS),
            electrostatics=replace(m.electrostatics,special_bonds=special))
        expected=evaluate(shuffled,(remapped,),virial=True)
        self.assertAlmostEqual(actual.energy,expected.energy,delta=2e-16)
        for row,i in zip(expected.forces,order):
            for a,b in zip(row,actual.forces[i]):self.assertAlmostEqual(a,b,delta=5e-17)
        for a,b in zip(actual.virial,expected.virial):self.assertAlmostEqual(a,b,delta=2e-16)

    def test_primitive_charge_images_and_expanded_molecular_system(self):
        s,m=image_system();actual=evaluate(s,(m,),virial=True)
        large,p=image_replica();expected=evaluate(large,(p,),virial=True);count=len(large.ids)//3
        self.assertAlmostEqual(actual.energy,expected.energy/count,delta=3e-13)
        for first,second in zip(actual.forces,expected.forces[:3]):
            for a,b in zip(first,second):self.assertAlmostEqual(a,b,delta=5e-14)
        for a,b in zip(actual.virial,expected.virial):self.assertAlmostEqual(a,b/count,delta=3e-13)
    def test_independent_sites_and_uniform_field_force_torque(self):
        s=system();field=(.2,-.1,.05);m=model(ElectricField(field,virial_mode='position'))
        alpha=.15/cos(THETA/2);sites=[tuple(v) for v in s.positions];expected=[list(q*v for v in field) for q in s.charges]
        for o,h1,h2 in WATERS:
            sites[o]=tuple((1-alpha)*s.positions[o][a]+alpha/2*(s.positions[h1][a]+s.positions[h2][a]) for a in range(3))
            for a in range(3):
                expected[o][a]=(1-alpha)*s.charges[o]*field[a]
                expected[h1][a]+=alpha/2*s.charges[o]*field[a]
                expected[h2][a]+=alpha/2*s.charges[o]*field[a]
        actual=evaluate(s,(m,),virial=True)
        reference=-sum(q*sum(x*v for x,v in zip(position,field)) for q,position in zip(s.charges,sites))
        self.assertAlmostEqual(actual.energy,reference,delta=8e-16)
        for first,second in zip(m.site_positions(s),sites):
            for a,b in zip(first,second):self.assertAlmostEqual(a,b,delta=1e-15)
        for first,second in zip(actual.forces,expected):
            for a,b in zip(first,second):self.assertAlmostEqual(a,b,delta=2e-17)
        moment=tuple(sum(q*x[a] for q,x in zip(s.charges,sites)) for a in range(3))
        torque=_cross(moment,field);measured=tuple(sum(_cross(x,f)[a] for x,f in zip(s.positions,actual.forces)) for a in range(3))
        for a,b in zip(torque,measured):self.assertAlmostEqual(a,b,delta=5e-16)
        # A field selecting only M still distributes its force onto both Hs.
        selected=model(ElectricField(field,particles=(0,)))
        result=evaluate(s,(selected,))
        self.assertTrue(any(result.forces[1]));self.assertEqual(result.forces[3],(0.,)*3)

    def test_cut_longrange_cartesian_and_all_affine_work(self):
        s=system();special=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3)
        kernels=[Coulomb(cutoff=4.5,special_bonds=special),CoulombShiftedForce(cutoff=4.5,special_bonds=special),
            Coulomb(cutoff=4.5,method='wolf',alpha=.3,special_bonds=special),
            Ewald(cutoff=4.5,alpha=.4,kmax=4,special_bonds=special)]
        if np is not None:kernels.append(PPPM(cutoff=4.5,alpha=.4,mesh=(8,10,12),order=5,
            differentiation='analytic',special_bonds=special))
        h=1e-6;indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for kernel in kernels:
            m=model(kernel);actual=evaluate(s,(m,),virial=True)
            for i,a in product(range(8),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(v) for v in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(m,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=3e-9)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    values.append(evaluate(replace(s,positions=x,cell=cell),(m,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=5e-9)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_electric_field_full_nonsymmetric_affine_work(self):
        s=replace(system(),cell=None);m=model(ElectricField((.2,-.1,.05),virial_mode='position'))
        actual=evaluate(s,(m,),virial=True);h=1e-6
        upper={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5};lower={(1,0):0,(2,0):1,(2,1):2}
        for a,b in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                positions=tuple(tuple(v+sign*h*x[a] if axis==b else v for axis,v in enumerate(x)) for x in s.positions)
                values.append(evaluate(replace(s,positions=positions),(m,)).energy)
            component=actual.virial[upper[a,b]] if (a,b) in upper else actual.virial_lower[lower[a,b]]
            self.assertAlmostEqual(component,-(values[1]-values[0])/(2*h),delta=2e-10)
        self.assertNotEqual(actual.virial[3:],actual.virial_lower)

    def test_periodic_molecular_images_flexible_rule_and_validation(self):
        s=system();m=model();original=evaluate(s,(m,),virial=True)
        shifts=((0.,0.,0.),(12.,0.,0.),(0.,-12.,0.),(0.,0.,12.),(-12.,0.,0.),(0.,12.,0.),(0.,)*3,(0.,)*3)
        shifted=replace(s,positions=tuple(tuple(x+v for x,v in zip(position,shift)) for position,shift in zip(s.positions,shifts)))
        actual=evaluate(shifted,(m,),virial=True)
        self.assertAlmostEqual(original.energy,actual.energy,delta=3e-15)
        for a,b in zip(original.forces,actual.forces):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=4e-15)
        flexible=replace(s,positions=(s.positions[0],(3.4,2.,2.),*s.positions[2:]))
        self.assertNotAlmostEqual(sum((x-y)**2 for x,y in zip(m.site_positions(flexible)[0],s.positions[0])),m.distance**2)
        zero=replace(m,distance=0.)
        self.assertEqual(evaluate(s,(zero,)).energy,evaluate(s,(m.electrostatics,)).energy)
        for kwargs in (dict(waters=((0,1,1),)),dict(waters=((0,1,2),(2,3,4))),dict(waters=()),
                       dict(distance=-1.),dict(bond_length=0.),dict(angle=pi),dict(electrostatics=object())):
            with self.assertRaises(ValueError):replace(m,**kwargs)
        with self.assertRaises(ValueError):evaluate(s,(replace(m,waters=((0,1,99),)),))
        with self.assertRaises(ValueError):ElectricField((1.,float('nan'),0.))


@skipUnless(np is not None,'requires arrays extra')
class ChargeSiteRuns(TestCase):
    def test_point_sphere_body_all_baths_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*8),dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8)):
                for kernel in (Coulomb(cutoff=4.5),PPPM(cutoff=4.5,alpha=.4,mesh=(8,10,12),order=5)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                            potentials=(model(kernel),),dt=.0001,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_system_water_topology_field_and_staged_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_datafile import FULL
        for dictionary,field in product((False,True),repeat=2):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';data.write_text(FULL)
                # Imported angle H-O-H selects its center as the projected site.
                params=dict(topology=dict(types=[1]),distance=.15,bond_length=1.,angle=THETA,
                    electrostatics=dict(style='electric_field',field=[.02,-.01,.03]) if field else dict(style='coulomb',cutoff=3.))
                # The generic fixture's adjacent angles share atoms; select one.
                text=FULL.replace('2 angles','1 angles').replace('2 1 4 61 3\n','');data.write_text(text)
                potentials=dict(tip4p_charges=params) if dictionary else [dict(params,style='tip4p_charges')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name,atom_style='full'),
                    potentials=potentials,special_bonds=dict(bonds='system',lj=[0,0,0],coul=[.2,.4,.6]),dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                self.assertNotEqual(frames[0].potential_energy,0.)
                path=root/'saved.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

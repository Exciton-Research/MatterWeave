"""Soft-core and reciprocal charge-site composition without moving LJ centers."""

from dataclasses import replace
from itertools import combinations_with_replacement,product
import json
from math import sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (SoftCoreCoulomb,SoftCoreEwaldReal,GapsysCoulomb,ReciprocalEwald,
    ReciprocalPPPM,RadialMixture,SoftCoreLennardJones,TIP4PCharges,PeriodicImages,
    SpecialBonds,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_charge_sites import system,model,image_system,image_replica,WATERS,BONDS,THETA
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None


def kernels(*,reciprocal=True):
    graph=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3)
    values=[SoftCoreCoulomb(.3,softness=.5,cutoff=4.5,special_bonds=graph),
        SoftCoreEwaldReal(.3,softness=.5,screening=.4,cutoff=4.5,special_bonds=graph),
        GapsysCoulomb(.3,radius_scale=2.,cutoff=4.5,special_bonds=graph)]
    if reciprocal:values.append(ReciprocalEwald(cutoff=4.5,alpha=.4,kmax=4))
    return values


def projected(s,p):
    """Independent linear site pullback using nuclear coordinates directly."""
    half=p.distance/(2*p.bond_length*__import__('math').cos(p.angle/2));sites=[tuple(v) for v in s.positions]
    for o,a,b in WATERS:sites[o]=tuple((1-2*half)*s.positions[o][k]+half*(s.positions[a][k]+s.positions[b][k]) for k in range(3))
    reference=evaluate(replace(s,positions=sites),[p.electrostatics],virial=True);forces=[list(row) for row in reference.forces]
    for o,a,b in WATERS:
        for k in range(3):forces[o][k]-=2*half*reference.forces[o][k];forces[a][k]+=half*reference.forces[o][k];forces[b][k]+=half*reference.forces[o][k]
    return reference.energy,tuple(map(tuple,forces)),reference.virial


class SoftCoreChargeSites(TestCase):
    def test_independent_linear_sites_force_projection_and_center_overlay(self):
        s=system()
        for kernel in kernels():
            p=model(kernel);a=evaluate(s,[p],virial=True);e,f,w=projected(s,p);self.assertAlmostEqual(a.energy,e,delta=4e-15)
            for x,y in zip(sum(a.forces,()),sum(f,())):self.assertAlmostEqual(x,y,delta=3e-15)
            for x,y in zip(a.virial,w):self.assertAlmostEqual(x,y,delta=4e-15)
            for k in range(3):self.assertAlmostEqual(sum(row[k] for row in a.forces),0.,delta=2e-15)
        p=model(kernels()[1]);lj=SoftCoreLennardJones(.01,.5,.3,cutoff=4.5);a=evaluate(s,[p,lj]);b=evaluate(s,[p]);c=evaluate(s,[lj]);self.assertAlmostEqual(a.energy,b.energy+c.energy,delta=2e-15)

    def test_cartesian_cell_work_and_typed_softened_molecular_corrections(self):
        s=replace(system(),cell=Cell((12.,)*3,(1.,-.5,.8)));h=1e-6
        for kernel in kernels():
            p=model(kernel);actual=evaluate(s,[p],virial=True)
            for i,k in product(range(8),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][k]+=sign*h;values.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=6e-10)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):
                    from matterweave.cell_basis import canonical_cell,rotate
                    transform=lambda row:tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic);positions=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    values.append(evaluate(replace(s,cell=cell,positions=positions),[p]).energy)
                self.assertAlmostEqual(actual.virial[index],-(values[1]-values[0])/(2*h),delta=9e-10)
        for kernel in kernels(reciprocal=False):
            table=RadialMixture(tuple((a,b,replace(kernel,special_bonds=None)) for a,b in combinations_with_replacement(range(1,5),2)),special_bonds=kernel.special_bonds);first=evaluate(s,[model(kernel)],virial=True);second=evaluate(s,[model(table)],virial=True);self.assertAlmostEqual(first.energy,second.energy,delta=2e-15)
            for a,b in zip(sum(first.forces,()),sum(second.forces,())):self.assertAlmostEqual(a,b,delta=2e-15)

    def test_primitive_images_and_charge_only_model_validation(self):
        small,first=image_system();large,second=image_replica(count=3)
        for kernel in kernels(reciprocal=False):
            tiny=replace(first,electrostatics=replace(first.electrostatics,pair=replace(kernel,cutoff=3.5,special_bonds=None)));big=replace(second,electrostatics=replace(kernel,cutoff=3.5,special_bonds=second.electrostatics.special_bonds));a=evaluate(small,[tiny],virial=True);b=evaluate(large,[big],virial=True)
            self.assertAlmostEqual(a.energy,b.energy/27,delta=2e-13)
            for x,y in zip(sum(a.forces,()),sum(b.forces[:3],())):self.assertAlmostEqual(x,y,delta=3e-13)
            for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y/27,delta=3e-13)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(tiny)))),tiny)
        for bad in (SoftCoreLennardJones(),RadialMixture(((1,1,SoftCoreLennardJones()),)),PeriodicImages(RadialMixture(((1,1,SoftCoreLennardJones()),)))):
            with self.assertRaises(ValueError):model(bad)

    def test_runfile_forms_nested_tables_and_reference_composition(self):
        from matterweave.runfile import read_run
        s=system();values=kernels();base=values[1];values.append(RadialMixture(tuple((a,b,replace(base,special_bonds=None,activation=.02*(a+b))) for a,b in combinations_with_replacement(range(1,5),2)),special_bonds=base.special_bonds))
        for kernel in values:
            p=model(kernel);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for mapping in (False,True):
                spec=potential_spec(p);style=spec.pop('style');entries={style:spec} if mapping else [dict(spec,style=style)]
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,masses=s.masses,velocities=s.velocities,types=s.types,charges=s.charges,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));run=read_run(path);path.unlink();self.assertEqual(run.potentials,(p,))


@skipUnless(np is not None,'NumPy is optional')
class SoftCoreChargeSiteDynamics(TestCase):
    def test_rigid_flexible_baths_and_reciprocal_mesh_continuation(self):
        from matterweave import NoseHoover,Langevin,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave import Rattle
        def constraints():return Rattle(tuple((o,h,1.) for o,a,b in WATERS for h in (a,b))+tuple((a,b,2*sin(THETA/2)) for o,a,b in WATERS))
        s=system();values=kernels()+[ReciprocalPPPM(cutoff=4.5,alpha=.4,mesh=(8,8,8),order=3)]
        for kernel,bath,rigid in product(values,('nve','nvt','npt','langevin'),(False,True)):
            if rigid and bath=='npt':continue
            control=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,178)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[model(kernel)],constraints=constraints() if rigid else None,dt=.0002,steps=4,pressure=True,**control))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_deleted_protocol_input_and_full_charge_phase(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        for kernel in kernels():
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(model(kernel))],dt=.0002,stages=[dict(name='a',steps=3),dict(name='b',steps=4,dt=.0003)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

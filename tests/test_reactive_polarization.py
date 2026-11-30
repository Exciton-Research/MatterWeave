"""Complete reactive charge/dipole minima and their mechanical derivatives."""

from dataclasses import replace
from itertools import product
import json
from math import cos,sin,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (COMB,Cell,Coulomb,DipoleCut,DipoleEwald,DipolePPPM,InducedDipoles,
    ReactivePolarization,State,evaluate,velocity_verlet)
from matterweave.comb_parameters import FIELDS
from matterweave.native import potential_from_spec,potential_spec
from matterweave.rotation import multiply
from tests.test_comb import records,model as comb,system as comb_state
from tests.test_induced_dipoles import model as polarization,system as body_state
from tests.test_reaxff import model as reaxff,system as reaxff_state

try:
    import numpy as np
except ImportError:
    np=None


def quartic(chi,dj=1.,dl=.25):
    rows=records(biga1=0.,biga2=0.,bigb1=0.,bigb2=0.,beta=0.,plp1=0.,plp3=0.,plp6=0.,aconf=0.,
        addrep=0.,dj=dj,dk=0.,dl=dl,dm=0.,cmn1=0.,cml1=0.,cmn2=0.,cml2=0.)
    rows=tuple(row[:3]+tuple((0. if row[0]=='X' else chi) if name=='chi' else x
        for name,x in zip(FIELDS,row[3:])) for row in rows)
    return COMB(rows,((1,'X'),(2,'Y')),coupling=0.)


def point_polar(types,alpha=.01,dielectric=1.):
    return InducedDipoles(tuple((t,alpha) for t in types),
        DipoleCut(6.,tuple((t,0.,0.,0.) for t in types),dielectric=dielectric,include_charge_charge=False))


class ReactiveResponse(TestCase):
    def test_nonlinear_joint_quartic_minimum_and_induced_moments(self):
        r,alpha,q=1.4,.1,.2
        coefficient=2-alpha/(r**4-2*alpha*r)
        chi=2*coefficient*q+2*q**3
        p=ReactivePolarization(quartic(chi),point_polar((1,2),alpha),tolerance=1e-12)
        s=State((0,1),(1.,1.),((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,types=(1,2))
        result=evaluate(s,[p],virial=True)
        self.assertAlmostEqual(result.charges[0],q,delta=5e-14)
        self.assertAlmostEqual(result.charges[1],-q,delta=5e-14)
        self.assertAlmostEqual(result.energy,-coefficient*q*q-1.5*q**4,delta=5e-15)
        expected_moment=alpha*q/r**2/(1-2*alpha/r**3)
        for row in p.induced_dipoles(s):self.assertAlmostEqual(row[0],expected_moment,delta=2e-15)
        force=q*q*alpha*(4*r**3-2*alpha)/(r**4-2*alpha*r)**2
        self.assertAlmostEqual(result.forces[0][0],force,delta=2e-15)
        self.assertAlmostEqual(result.virial[0],-r*force,delta=3e-15)
        self.assertLess(p.solve(s).residual,1e-12)

    def test_joint_instability_with_separately_stable_models(self):
        s=State((0,1),(1.,1.),((0.,)*3,(1.,0.,0.)),((0.,)*3,)*2,types=(1,2))
        base=quartic(0.,dj=.05,dl=0.);polar=point_polar((1,2),.2)
        self.assertEqual(base.solve(s).charges,(0.,0.))
        self.assertEqual(polar.solve(s).induced_space,((0.,)*3,)*2)
        with self.assertRaisesRegex(ValueError,'stable minimum'):
            ReactivePolarization(base,polar).solve(s)

    def test_reaxff_complete_charge_gradients_and_zero_polar_limit(self):
        s=replace(reaxff_state(),charges=(.2,-.1,-.1));h=1e-6
        for method in ('qeq','qtpie','qeq_relative'):
            options=dict(charge_method=method,equilibrate_charges=False)
            if method!='qeq':options.update(gaussian_exponents=((1,1.),(2,1.2),(3,.9)),field=(.02,-.01,.03))
            base=reaxff(**options)
            for i in range(3):
                energies=[]
                for sign in (-1,1):
                    charges=list(s.charges);charges[i]+=sign*h
                    energies.append(evaluate(replace(s,charges=charges),[base]).energy)
                self.assertAlmostEqual(base.charge_gradient(s)[i],(energies[1]-energies[0])/(2*h),delta=2e-7)
            p=ReactivePolarization(base,point_polar((1,2,3),0.),tolerance=1e-10)
            actual=evaluate(s,[p],virial=True)
            expected=evaluate(s,[replace(base,equilibrate_charges=True)],virial=True)
            for a,b in zip(actual.charges,expected.charges):self.assertAlmostEqual(a,b,delta=2e-12)
            self.assertAlmostEqual(actual.energy,expected.energy,delta=2e-12)
            for x,y in zip(actual.forces,expected.forces):
                for a,b in zip(x,y):self.assertAlmostEqual(a,b,delta=2e-11)

    def test_relaxed_cartesian_rotation_nine_work_and_charge_gradients(self):
        s=replace(body_state(),cell=Cell((16.,17.,18.),(.4,-.3,.2)))
        polar=polarization();polar=replace(polar,electrostatics=replace(polar.electrostatics,include_charge_charge=False))
        definitions=((s,ReactivePolarization(comb(),polar,tolerance=1e-11)),
            (reaxff_state(),ReactivePolarization(reaxff(),point_polar((1,2,3),.0002,1/332.06371),tolerance=1e-10)))
        h=1e-6
        for s,p in definitions:
            result=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for i,axis in product(range(3),range(3)):
                energies=[];rotations=[]
                for sign in (-1,1):
                    positions=[list(x) for x in s.positions];positions[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                    if s.semiaxes is not None:
                        turn=(cos(.5*h),*(sin(sign*.5*h) if c==axis else 0. for c in range(3)))
                        qs=list(s.quaternions);qs[i]=multiply(turn,qs[i])
                        rotations.append(evaluate(replace(s,quaternions=qs),[p]).energy)
                self.assertAlmostEqual(result.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-6)
                if rotations:self.assertAlmostEqual(result.torques[i][axis],-(rotations[1]-rotations[0])/(2*h),delta=3e-9)
            for work,(a,b) in zip(result.virial+result.virial_lower,
                    ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies=[]
                for sign in (-1,1):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    energies.append(evaluate(replace(s,positions=x,cell=None),[p]).energy)
                self.assertAlmostEqual(work,-(energies[1]-energies[0])/(2*h),delta=3e-6)
            gradient=p.charge_gradient(s,result.charges)
            self.assertLess(max(gradient)-min(gradient),2*p.tolerance)
            frozen=replace(p,equilibrate_charges=False)
            for i in range(3):
                energies=[]
                for sign in (-1,1):
                    charges=list(result.charges);charges[i]+=sign*h
                    energies.append(evaluate(replace(s,charges=charges),[frozen]).energy)
                self.assertAlmostEqual(gradient[i],(energies[1]-energies[0])/(2*h),delta=2e-7)

    def test_groups_ignored_types_fixed_charges_cache_and_invalid_models(self):
        s=comb_state();base=replace(comb(),type_elements=((1,'X'),(2,'Y'),(3,None)))
        s=replace(s,types=(1,2,3),charges=(0.,0.,.3))
        p=ReactivePolarization(base,point_polar((1,2,3)),total_charge=.12,particles=(0,1))
        first=p.solve(s)
        self.assertAlmostEqual(sum(first.charges[:2]),.12,delta=2e-17)
        self.assertEqual(first.charges[2],.3)
        self.assertEqual(p.solve(replace(s,charges=(3.,-2.,.3))),first)
        self.assertEqual(replace(p).solve(s),first)
        self.assertNotEqual(p.solve(replace(s,charges=(0.,0.,.4))).charges[:2],first.charges[:2])
        for options in (dict(reactive=Coulomb()),dict(polarization=replace(p.polarization,
                electrostatics=replace(p.polarization.electrostatics,include_charge_charge=True))),
                dict(particles=(0,0)),dict(tolerance=0.),dict(max_iterations=0)):
            with self.assertRaises(ValueError):replace(p,**options)
        with self.assertRaisesRegex(ValueError,'complete electric energy'):evaluate(s,[p,Coulomb()])
        with self.assertRaisesRegex(ValueError,'included element'):replace(p,particles=(0,2)).solve(s)
        with self.assertRaisesRegex(ValueError,'unknown IDs'):replace(p,particles=(99,)).solve(s)
        with self.assertRaisesRegex(ValueError,'currently requires'):
            ReactivePolarization(reaxff('acks2-water',charge_method='acks2'),point_polar((1,2)))

    def test_charged_reactive_motion_with_cancelling_charge_energy(self):
        x,y=.97*sin(104.5*pi/360),.97*cos(104.5*pi/360)
        positions=tuple(tuple(v+6 for v in row) for row in ((-x,y,0.),(0.,0.,0.),(x,y,0.)))
        s=State((0,1,2),(1.,2.,1.),positions,((.01,.02,-.01),(-.01,.02,-.01),(.01,-.02,-.01)),
            Cell((26.,)*3),types=(2,3,2))
        p=ReactivePolarization(reaxff(),point_polar((1,2,3),.0002,1/332.06371),total_charge=.2,tolerance=1e-10)
        for state,result in velocity_verlet(s,[p],.0001,5):
            gradient=p.charge_gradient(state,result.charges)
            self.assertLess(max(gradient)-min(gradient),2*p.tolerance)
            self.assertEqual(replace(p).solve(state),p.solve(state))

    def test_long_range_and_charged_slab_relaxed_derivatives(self):
        for cls,slab in product((DipoleEwald,DipolePPPM),(False,True)):
            if cls is DipolePPPM and np is None:continue
            s=comb_state()
            s=replace(s,cell=Cell((16.,17.,18.),(.4,0.,0.),(True,True,not slab)))
            options=dict(mesh=(8,10,12),order=4) if cls is DipolePPPM else dict(kmax=2)
            kernel=cls(3.,((1,0.,0.,0.),(2,0.,0.,0.)),alpha=.8,neutralizing_background=True,
                include_charge_charge=False,slab_factor=3. if slab else None,**options)
            p=ReactivePolarization(comb(),InducedDipoles(((1,.02),(2,.01)),kernel,field=(.01,-.02,.03)),
                total_charge=.1,tolerance=1e-11)
            actual=evaluate(s,[p],virial=True);h=1e-6
            for i,axis in ((0,0),(2,2)):
                energies=[]
                for sign in (-1,1):
                    positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-9)
            for work,(a,b) in zip(actual.virial[:3]+actual.virial_lower,((0,0),(1,1),(2,2),(1,0),(2,0),(2,1))):
                if slab and a==2 and b!=2:continue
                energies=[]
                for sign in (-1,1):
                    def strain(row):return tuple(v+sign*h*row[a] if c==b else v for c,v in enumerate(row))
                    vectors=list(map(strain,s.cell.vectors))
                    cell=Cell((vectors[0][0],vectors[1][1],vectors[2][2]),
                        (vectors[1][0],vectors[2][0],vectors[2][1]),s.cell.periodic)
                    energies.append(evaluate(replace(s,positions=list(map(strain,s.positions)),cell=cell),[p]).energy)
                self.assertAlmostEqual(work,-(energies[1]-energies[0])/(2*h),delta=3e-9)

    @skipUnless(np is not None,'requires arrays extra')
    def test_embedded_reactive_file_body_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=body_state();polar=polarization()
        polar=replace(polar,electrostatics=replace(polar.electrostatics,include_charge_charge=False))
        for ensemble in ('nvt','npt'):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'run.json';coeff=root/'field.comb';checkpoint=root/'continued.npz'
                coeff.write_text('\n'.join(' '.join(map(str,row)) for row in records())+'\n')
                path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                    types=s.types,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    box=[16,17,18],dt=.0001,potentials=[dict(style='reactive_polarization',
                        reactive=dict(style='comb',file=coeff.name,type_elements=[[1,'X'],[2,'Y']],coupling=.7),
                        polarization=potential_spec(polar))],stages=[dict(name='free',steps=3),dict(name='bath',steps=4,
                            **{ensemble:dict(temperature=.1,tdamp=.3,**(dict(pressure=.001,pdamp=1.) if ensemble=='npt' else {}))})])))
                run=read_run(path)
                self.assertIn(coeff,run.source_paths)
                frames=list(run_protocol(run,pressure=True))
                save_checkpoint(checkpoint,frames[2]);path.unlink();coeff.unlink()
                actual=list(restart(checkpoint,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)


if __name__=='__main__':
    import unittest
    unittest.main()

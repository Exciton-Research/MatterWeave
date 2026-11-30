"""Source-Wolf self energy, conservative force integration and exact phase."""

from dataclasses import replace
from itertools import product
import json
from math import erfc,exp,fsum,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Coulomb,CoulombShiftedForce,PeriodicImages,ImageSpecialBonds,State,Cell,SpecialBonds,evaluate
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State(range(4),(1.,2.,1.,2.),((1.,2.,3.),(2.2,2.2,3.1),(3.5,2.5,3.2),(1.3,3.5,3.4)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,-.02,.03)),Cell((10.,)*3),
        types=(1,2,1,2),charges=(.7,-.4,.3,-.6))


def source_energy(s,p):
    edge=erfc(p.alpha*p.cutoff)/p.cutoff
    energy=-(p.alpha/sqrt(pi)+edge/2)*fsum(q*q for q in s.charges)/p.dielectric
    for i in range(len(s.ids)):
        for j in range(i):
            r=sqrt(sum(x*x for x in s.displacement(i,j)))
            if r>=p.cutoff:continue
            weight=p.special_bonds._coul_weights.get(tuple(sorted((s.ids[i],s.ids[j]))),1.) if p.special_bonds else 1.
            energy+=s.charges[i]*s.charges[j]/p.dielectric*((erfc(p.alpha*r)-(1-weight))/r-edge)
    return energy


class WolfPhysics(TestCase):
    def test_source_self_dsf_difference_and_zero_damping_limit(self):
        s=system()
        for alpha in (0.,.2,1.):
            p=Coulomb(3.2,method='wolf',alpha=alpha,dielectric=2.)
            edge_force=erfc(alpha*3.2)/3.2**2+2*alpha/sqrt(pi)*exp(-(alpha*3.2)**2)/3.2
            a,b=evaluate(s,(p,),virial=True),evaluate(s,(replace(p,method='dsf'),),virial=True)
            self.assertEqual(a.forces,b.forces);self.assertEqual(a.virial,b.virial)
            self.assertAlmostEqual(a.energy-b.energy,3.2*edge_force/4*sum(q*q for q in s.charges),delta=1e-16)
            isolated=replace(s,cell=Cell((100.,)*3),positions=tuple((20.*i,0.,0.) for i in range(4)))
            self.assertAlmostEqual(evaluate(isolated,(p,)).energy,-(alpha/sqrt(pi)+erfc(alpha*3.2)/6.4)*sum(q*q for q in s.charges)/2,delta=1e-16)
            if not alpha:
                shifted=evaluate(s,(CoulombShiftedForce(3.2,dielectric=2.),))
                for first,second in zip(a.forces,shifted.forces):
                    for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=3e-17)
                self.assertAlmostEqual(a.energy-shifted.energy,-sum(q*q for q in s.charges)/(4*3.2),delta=1e-16)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_independent_force_quadrature_and_raw_source_energy_difference(self):
        p=Coulomb(3.,method='wolf',alpha=.3);r=1.2;q=.7*(-.4)
        s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,charges=(.7,-.4))
        edge=erfc(.9)/3.;fc=edge/3+2*.3/sqrt(pi)*exp(-.9**2)/3
        self_energy=-(.3/sqrt(pi)+edge/2)*(.7**2+.4**2)
        # Composite Simpson integrates the independently written source force.
        count=2000;h=(3-r)/count
        force=lambda x:q*((erfc(.3*x)/x+2*.3/sqrt(pi)*exp(-(.3*x)**2))/x-fc)
        integral=h/3*fsum((1 if i in (0,count) else 4 if i%2 else 2)*force(r+i*h) for i in range(count+1))
        actual=evaluate(s,(p,))
        self.assertAlmostEqual(actual.energy-self_energy,integral,delta=2e-14)
        self.assertAlmostEqual(actual.energy-source_energy(s,p),q*(r-3.)*fc,delta=3e-17)

    def test_cartesian_and_all_affine_derivatives_with_fractional_exclusions(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(1.,)*3,coul=(0.,.3,.6));p=Coulomb(3.2,method='wolf',alpha=.3,special_bonds=special)
        actual=evaluate(s,(p,),virial=True);indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for i,a in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][a]+=sign*h
                values.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-10)
        for a,b in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
            self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=2e-10)

    def test_primitive_self_images_and_bare_image_exclusions(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),charges=(.4,));p=Coulomb(2.8,method='wolf',alpha=.3)
        actual=evaluate(s,(PeriodicImages(p),),virial=True);r=2.;edge=erfc(.3*2.8)/2.8
        fc=(edge+2*.3/sqrt(pi)*exp(-(.3*2.8)**2))/2.8
        expected=-.4**2*(.3/sqrt(pi)+edge/2)+3*.4**2*(erfc(.3*r)/r-edge+(r-2.8)*fc)
        self.assertAlmostEqual(actual.energy,expected,delta=1e-17);self.assertEqual(actual.forces,((0.,)*3,))
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),coul=(0.,0.,0.)))
        changed=evaluate(s,(excluded,),virial=True)
        self.assertAlmostEqual(changed.energy-actual.energy,-.4**2/2,delta=1e-17)
        self.assertAlmostEqual(changed.virial[0]-actual.virial[0],-.4**2/2,delta=2e-17)


@skipUnless(np is not None,'requires arrays extra')
class WolfRuns(TestCase):
    def test_point_sphere_body_all_baths_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=Coulomb(3.2,method='wolf',alpha=.3)
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                        potentials=(p,),dt=.0002,steps=6,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_runfile_staged_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json'
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                charges=s.charges,box=s.cell.lengths,potentials=[dict(style='coulomb',method='wolf',cutoff=3.2,alpha=.3)],
                dt=.0002,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source);source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz'
            save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
            for a,b in zip(actual,frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

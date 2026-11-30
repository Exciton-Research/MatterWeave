"""Cubic LJ continuity, endpoint accuracy, source mixing and exact phase reuse."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CubicLennardJones,CubicLennardJonesMixture,RadialMixture,PeriodicImages,
    State,Cell,SpecialBonds,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mie import system
from tests.test_expanded_lj import write_data as write_expanded

try:
    import numpy as np
except ImportError:
    np=None


def model(rule='geometric',mode='none',override=False):
    rows=((1,1,.4,.9),(2,2,.7,1.1))
    return CubicLennardJonesMixture((*rows,(1,2,.3,1.)) if override else rows,mix=rule,cutoff_mode=mode)


def write_data(path,p,*,diagonal=True):
    write_expanded(path,p,diagonal=diagonal)
    path.write_text(path.read_text().replace('# lj/expand','# lj/cubic'))


def decimal_reference(p,r):
    with localcontext() as ctx:
        ctx.prec=80
        e,s,rs,rc,r=map(Decimal.from_float,map(float,(p.epsilon,p.sigma,p.splice,p.cutoff,r)))
        if r>=rc:return 0.,0.
        if r<=rs:
            sixth=(s/r)**6
            return float(4*e*sixth*(sixth-1)),float(24*e*sixth*(2*sixth-1)/r)
        sixth=(s/rs)**6;slope=24*e*sixth*(1-2*sixth)/rs;d=rc-rs;x=r-rs
        # Independent cubic coefficients about the inflection point.
        c0=-2*slope*d/3;c3=-slope/(3*d*d)
        return float(c0+slope*x+c3*x**3),float(-slope-3*c3*x*x)


class CubicPairPhysics(TestCase):
    def test_decimal_core_cubic_splice_and_stable_cutoff_limits(self):
        for e,sigma in ((.4,.9),(1.,1.),(.7,1.1)):
            p=CubicLennardJones(e,sigma)
            for r in (.8*sigma,sigma,1.1*sigma,p.splice,p.splice+1e-8,(p.splice+p.cutoff)/2,p.cutoff-1e-8,nextafter(p.cutoff,0.)):
                a=p.radial(r);b=decimal_reference(p,r)
                for value,wanted in zip(a,b):self.assertAlmostEqual(value,wanted,delta=3e-14*max(1.,abs(wanted)))
            near=p.radial(nextafter(p.cutoff,0.));self.assertLess(near[0],0.);self.assertLess(near[1],0.)
            self.assertEqual(p.radial(p.cutoff),(0.,0.));self.assertEqual(p.radial(p.cutoff+1.),(0.,0.))
            h=1e-7*sigma;left=p.radial(p.splice-h);right=p.radial(p.splice+h)
            self.assertAlmostEqual(left[0],right[0]+2*h*p.radial(p.splice)[1],delta=1e-12)
            self.assertAlmostEqual(left[1],right[1],delta=1e-10)
            for mode in ('none','energy_shift','force_shift'):
                self.assertEqual(evaluate(system(),(replace(p,cutoff_mode=mode),)),evaluate(system(),(p,)))

    def test_source_mixing_explicit_overrides_and_radial_composition(self):
        for rule in ('geometric','arithmetic','sixthpower'):
            p=model(rule);child=p._table._parameters[1,2]
            expected=(.4*.7)**.5
            sigma=(.9*1.1)**.5 if rule=='geometric' else 1. if rule=='arithmetic' else ((.9**6+1.1**6)/2)**(1/6)
            if rule=='sixthpower':expected*=2*.9**3*1.1**3/(.9**6+1.1**6)
            self.assertAlmostEqual(child.epsilon,expected,delta=3e-16);self.assertAlmostEqual(child.sigma,sigma,delta=3e-16)
            self.assertEqual(model(rule,override=True)._table._parameters[1,2].epsilon,.3)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
            mixed=RadialMixture(tuple((a,b,dict(potential_spec(term))) for a,b,term in p._table.pairs))
            self.assertEqual(evaluate(system(),(p,),virial=True),evaluate(system(),(mixed,),virial=True))
        p=CubicLennardJonesMixture(((1,1,1e300,1e-150),(2,2,1e300,1.)),mix='sixthpower')
        self.assertAlmostEqual(p._table._parameters[1,2].epsilon/2e-150,1.,delta=3e-13)

    def test_cartesian_and_nine_affine_work_with_fractional_molecular_weights(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        p=replace(model('arithmetic'),special_bonds=special);a=evaluate(s,(p,),virial=True)
        for i,axis in product(range(4),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-9)
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                energies.append(evaluate(replace(s,positions=x,cell=cell),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=2e-9)

    def test_self_image_work_permutations_and_physical_domains(self):
        p=CubicLennardJones(.4,1.);s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.1,)*3))
        result=evaluate(s,(PeriodicImages(p),),virial=True);self.assertEqual(result.forces,((0.,)*3,))
        h=1e-6;energies=[]
        for sign in (-1,1):
            scale=1.+sign*h;cell=Cell(tuple(v*scale for v in s.cell.lengths))
            energies.append(evaluate(replace(s,cell=cell,positions=tuple(tuple(v*scale for v in row) for row in s.positions)),(PeriodicImages(p),)).energy)
        self.assertAlmostEqual(sum(result.virial[:3]),-(energies[1]-energies[0])/(2*h),delta=1e-7)
        s=system();a=evaluate(s,(model(),));rev=replace(s,ids=s.ids[::-1],types=s.types[::-1],masses=s.masses[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1])
        b=evaluate(rev,(model(),));self.assertAlmostEqual(a.energy,b.energy,delta=2e-16)
        for x,y in zip(a.forces,b.forces[::-1]):
            for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=2e-16)
        for options in (dict(epsilon=-1.),dict(sigma=0.),dict(sigma=float('inf')),dict(search='bad')):
            with self.assertRaises(ValueError):CubicLennardJones(**options)
        with self.assertRaises(ValueError):p.radial(0.)
        self.assertEqual(CubicLennardJones(0.).radial(0.),(0.,0.))

    def test_source_diagonal_and_pairij_import_no_independent_cutoff(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'atoms.data'
            for explicit in (False,True):
                p=model(override=explicit);write_data(path,p,diagonal=not explicit);data=read_lammps_data(path)
                self.assertEqual(data.pair_coefficients('lj/cubic'),p.coefficients)
                self.assertEqual(CubicLennardJonesMixture(data.pair_coefficients('lj/cubic')),p)
                with self.assertRaises(ValueError):data.pair_coefficients('lj/cubic',3.)


@skipUnless(np is not None,'requires arrays extra')
class CubicPairRuns(TestCase):
    def test_four_baths_and_point_sphere_body_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=model('sixthpower',override=True)
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),
                    dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                        dt=.0005,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_deleted_imported_data_and_protocol_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'atoms.data';source=root/'run.json';write_data(data,model())
                params=dict(lammps_coefficients='lj/cubic',mix='arithmetic')
                entries=dict(cubic_lj_mixture=params) if dictionary else [dict(params,style='cubic_lj_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(format='lammps_data',file=data.name),potentials=entries,dt=.0005,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                checkpoint=root/'state.npz';save_checkpoint(checkpoint,frames[2])
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

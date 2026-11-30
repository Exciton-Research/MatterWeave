"""Cosine adhesion, WCA-only limits, explicit coefficients and phase reuse."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,nextafter,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CosineSquaredPair,CosineSquaredMixture,RadialMixture,PeriodicImages,SpecialBonds,
    State,Cell,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_from_spec,potential_spec
from tests.test_mie import system
from tests.test_expanded_lj import write_data as write_expanded

try:
    import numpy as np
except ImportError:
    np=None


def model(mode='none'):
    return CosineSquaredMixture(((1,1,.4,1.,2.8,False),(1,2,.3,1.1,2.5,True),(2,2,.7,1.8,1.8,True)),cutoff_mode=mode)


def write_data(path,p,*,diagonal=False):
    write_expanded(path,p,diagonal=diagonal)
    path.write_text(path.read_text().replace('# lj/expand','# cosine/squared').replace(' True',' wca').replace(' False',''))


class CosinePairPhysics(TestCase):
    def test_independent_adhesion_wca_and_pure_wca_formulas(self):
        for epsilon,wca,pure in product((-.4,0.,.4),(False,True),(False,True)):
            if pure and not wca:continue
            p=CosineSquaredPair(epsilon,1.,1. if pure else 2.5,wca)
            for r in (.8,1.,1.2,2.,2.5,2.6):
                if r>=p.cutoff:expected=(0.,0.)
                elif r<=p.sigma:
                    if wca:
                        sixth=(p.sigma/r)**6;energy=epsilon*(sixth*sixth-2*sixth+(1. if pure else 0.))
                        force=12*epsilon*sixth*(sixth-1.)/r;expected=(energy,force)
                    else:expected=(-epsilon,0.)
                else:
                    theta=pi*(r-p.sigma)/(2*(p.cutoff-p.sigma))
                    expected=(-epsilon*cos(theta)**2,-epsilon*pi/(2*(p.cutoff-p.sigma))*sin(2*theta))
                for a,b in zip(p.radial(r),expected):self.assertAlmostEqual(a,b,delta=3e-13*max(1.,abs(b)))
            for mode in ('none','energy_shift','force_shift'):
                self.assertEqual(evaluate(system(),(replace(p,cutoff_mode=mode),)),evaluate(system(),(p,)))

    def test_stable_pure_wca_minimum_and_exact_soft_overlap(self):
        p=CosineSquaredPair(.4,1.,1.,True);r=nextafter(1.,0.)
        with localcontext() as ctx:
            ctx.prec=80;e,s,d=map(Decimal.from_float,(p.epsilon,p.sigma,r));sixth=(s/d)**6
            energy=float(e*(sixth-1)**2);force=float(12*e*sixth*(sixth-1)/d)
        actual=p.radial(r)
        self.assertGreater(actual[0],0.);self.assertAlmostEqual(actual[0]/energy,1.,delta=2e-15)
        self.assertAlmostEqual(actual[1]/force,1.,delta=2e-15)
        self.assertEqual(p.radial(1.),(0.,0.))
        flat=CosineSquaredPair(.4,1.,2.5)
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        a=evaluate(s,(flat,),virial=True);self.assertEqual(a.energy,-.4);self.assertEqual(a.forces,((0.,)*3,)*2)
        self.assertEqual(flat.radial(nextafter(flat.cutoff,0.))[0]<0.,True)
        with self.assertRaises(ValueError):evaluate(s,(p,))
        self.assertEqual(CosineSquaredPair(0.,wca=True).radial(0.),(0.,0.))

    def test_all_cartesian_and_nine_affine_work_with_fractional_weights(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6));p=replace(model(),special_bonds=special)
        a=evaluate(s,(p,),virial=True);indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for i,axis in product(range(4),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=1e-8)
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=1e-8)

    def test_images_permutation_explicit_composition_and_domains(self):
        p=CosineSquaredPair(.4,1.,2.5);s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.3,)*3))
        a=evaluate(s,(PeriodicImages(p),),virial=True);self.assertEqual(a.forces,((0.,)*3,));h=1e-6;energies=[]
        for sign in (-1,1):
            scale=1+sign*h
            energies.append(evaluate(replace(s,cell=Cell(tuple(x*scale for x in s.cell.lengths)),
                positions=tuple(tuple(v*scale for v in row) for row in s.positions)),(PeriodicImages(p),)).energy)
        self.assertAlmostEqual(sum(a.virial[:3]),-(energies[1]-energies[0])/(2*h),delta=2e-8)
        p=model();s=system();a=evaluate(s,(p,),virial=True)
        mixed=RadialMixture(tuple((i,j,potential_spec(pair)) for i,j,pair in p._table.pairs))
        self.assertEqual(a,evaluate(s,(mixed,),virial=True));self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        rev=replace(s,ids=s.ids[::-1],types=s.types[::-1],masses=s.masses[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1])
        b=evaluate(rev,(p,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=1e-15)
        for x,y in zip(a.forces,b.forces[::-1]):
            for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=2e-15)
        for options in (dict(sigma=0.),dict(cutoff=.5),dict(cutoff=1.),dict(wca=1),dict(epsilon=float('inf'))):
            with self.assertRaises(ValueError):CosineSquaredPair(**options)
        with self.assertRaises(ValueError):CosineSquaredMixture(((1,1,.4,1.,2.5),(2,2,.4,1.,2.5)))

    def test_source_pairij_flags_and_cutoff_fallback(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'atoms.data';p=model();write_data(path,p);data=read_lammps_data(path)
            self.assertEqual(data.pair_coefficients('cosine/squared'),p.coefficients)
            text=path.read_text();path.write_text(text.replace('1 2 0.3 1.1 2.5 wca','1 2 0.3 1.1 wca'))
            with self.assertRaises(ValueError):read_lammps_data(path).pair_coefficients('cosine/squared')
            self.assertEqual(read_lammps_data(path).pair_coefficients('cosine/squared',2.5),p.coefficients)


@skipUnless(np is not None,'requires arrays extra')
class CosinePairRuns(TestCase):
    def test_point_sphere_body_under_four_baths_continue_exactly(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=model()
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

    def test_deleted_source_data_and_protocol_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'atoms.data';source=root/'run.json';write_data(data,model())
                params=dict(lammps_coefficients='cosine/squared');entries=dict(cosine_squared_mixture=params) if dictionary else [dict(params,style='cosine_squared_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0005,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'state.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

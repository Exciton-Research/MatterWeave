"""Mie normalization, close powers, type mixing, image work and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Mie,MieMixture,RadialMixture,LennardJones,PeriodicImages,ImageSpecialBonds,
    SpecialBonds,State,Cell,evaluate,read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate

try:
    import numpy as np
except ImportError:
    np=None


COEFFICIENTS=((1,1,.4,.9,14.2,6.3,2.8),(2,2,.7,1.1,10.5,4.5,3.2))


def system():
    return State(range(4),(1.,2.,1.,2.),((1.,2.,3.),(2.2,2.2,3.1),(3.5,2.5,3.2),(1.3,3.5,3.4)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,-.02,.03)),Cell((10.,)*3),types=(1,2,1,2))


def decimal_reference(p,r):
    with localcontext() as ctx:
        ctx.prec=80
        e,s,n,m,r=map(Decimal.from_float,map(float,(p.epsilon,p.sigma,p.repulsive,p.attractive,r)))
        c=n/(n-m)*((n/m).ln()*m/(n-m)).exp();first=(n*(s/r).ln()).exp();second=(m*(s/r).ln()).exp()
        return float(c*e*(first-second)),float(c*e*(n*first-m*second)/r)


def write_data(path,diagonal=True):
    s=system();rows=COEFFICIENTS if diagonal else (*COEFFICIENTS,(1,2,.3,1.,13.1,5.8,3.))
    coefficients='\n'.join(' '.join(map(str,(a,*values) if diagonal else (a,b,*values))) for a,b,*values in rows)
    atoms='\n'.join(' '.join(map(str,(i+1,t,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    path.write_text('Mie import\n\n4 atoms\n2 atom types\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n'
        '\nMasses\n\n1 1\n2 2\n\n'+('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # mie/cut\n\n'+
        coefficients+'\n\nAtoms # atomic\n\n'+atoms+'\n')


class MiePhysics(TestCase):
    def test_analytic_normalization_lj_limit_and_close_exponents(self):
        for n,m in ((12.,6.),(14.2,6.3),(6.000000000001,6.),(.7,.2)):
            p=Mie(.4,.9,n,m)
            with localcontext() as ctx:
                ctx.prec=80;dn,dm=Decimal.from_float(n),Decimal.from_float(m)
                minimum=float(Decimal.from_float(.9)*((dn/dm).ln()/(dn-dm)).exp())
            energy,force=p.radial(minimum)
            self.assertAlmostEqual(energy,-.4,delta=2e-15)
            self.assertAlmostEqual(force,0.,delta=3e-14)
            for radius in (.7,.9,1.1,2.):
                actual=p.radial(radius);expected=decimal_reference(p,radius)
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=2e-14*max(1.,abs(b)))
        s=system();p=Mie(.4,.9,12.,6.,3.,cutoff_mode='energy_shift')
        lj=LennardJones(epsilon=.4,sigma=.9,cutoff=3.)
        a,b=evaluate(s,(p,),virial=True),evaluate(s,(lj,),virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=2e-16)
        for x,y in zip(a.forces,b.forces):
            for u,v in zip(x,y):self.assertAlmostEqual(u,v,delta=8e-16)

    def test_mixing_rules_explicit_overrides_and_serialization(self):
        for rule in ('geometric','arithmetic','sixthpower'):
            p=MieMixture(COEFFICIENTS,mix=rule);a,b=COEFFICIENTS
            e=(a[2]*b[2])**.5
            if rule=='sixthpower':e*=2*a[3]**3*b[3]**3/(a[3]**6+b[3]**6)
            mix=lambda x,y:(x*y)**.5 if rule=='geometric' else (x+y)/2 if rule=='arithmetic' else ((x**6+y**6)/2)**(1/6)
            expected=Mie(e,*(mix(x,y) for x,y in zip(a[3:],b[3:])))
            child=p._table._parameters[1,2]
            for x,y in zip(child.radial(1.2),expected.radial(1.2)):self.assertAlmostEqual(x,y,delta=2e-14)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            override=(1,2,.1,1.,12.,6.,3.)
            explicit=MieMixture((*COEFFICIENTS,override),mix=rule)
            self.assertEqual(explicit._table._parameters[1,2],Mie(*override[2:]))
        mixed=RadialMixture(((1,1,dict(style='mie',epsilon=.4)),))
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(mixed)))),mixed)

    def test_cartesian_and_all_cell_derivatives_molecular_weights(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for mode in ('none','energy_shift','force_shift'):
            p=MieMixture(COEFFICIENTS,mix='arithmetic',cutoff_mode=mode,special_bonds=special)
            actual=evaluate(s,(p,),virial=True)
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
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-10)

    def test_primitive_images_exclusions_and_smooth_edges(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3));p=Mie(.4,.9,14.2,6.3,2.8)
        actual=evaluate(s,(PeriodicImages(p),),virial=True);energy,force=decimal_reference(p,2.)
        self.assertAlmostEqual(actual.energy,3*energy,delta=2e-17)
        self.assertEqual(actual.forces,((0.,)*3,))
        for value in actual.virial[:3]:self.assertAlmostEqual(value,2*force,delta=2e-16)
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,0.,0.)))
        self.assertAlmostEqual(evaluate(s,(excluded,)).energy,2*energy,delta=2e-17)
        for cls in (lambda:Mie(cutoff_mode='force_shift'),lambda:MieMixture(COEFFICIENTS,cutoff_mode='force_shift')):
            m=cls();table=m if isinstance(m,Mie) else m._table._parameters[1,1]
            edge,radial=table.radial(table.cutoff);near,f=table.radial(table.cutoff-1e-7)
            self.assertLess(abs(near-edge-1e-7*radial),1e-13);self.assertLess(abs(f-radial),1e-7)

    def test_invalid_coefficients_zero_depth_and_overlap(self):
        for kw in (dict(repulsive=6.),dict(attractive=0.),dict(epsilon=-1.),dict(sigma=0.),dict(repulsive=float('nan'))):
            with self.assertRaises(ValueError):Mie(**kw)
        for rows in ((),((1,2,.4,1.,12.,6.,3.),),(*COEFFICIENTS,COEFFICIENTS[0]),((True,1,.4,1.,12.,6.,3.),)):
            with self.assertRaises(ValueError):MieMixture(rows)
        s=State(range(2),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        self.assertEqual(evaluate(s,(Mie(epsilon=0.),)).energy,0.)
        with self.assertRaises(ValueError):evaluate(s,(Mie(),))
        with self.assertRaisesRegex(ValueError,'finite range'):Mie().radial(1e-40)


@skipUnless(np is not None,'requires arrays extra')
class MieRuns(TestCase):
    def test_all_baths_and_finite_geometry_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=MieMixture(COEFFICIENTS,cutoff_mode='force_shift')
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                        dt=.0002,steps=6,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_diagonal_pairij_import_and_deleted_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for diagonal,dictionary in product((False,True),repeat=2):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';write_data(data,diagonal)
                parsed=read_lammps_data(data).pair_coefficients('mie/cut')
                params=dict(lammps_coefficients='mie/cut',mix='arithmetic',cutoff_mode='energy_shift')
                entries=dict(mie_mixture=params) if dictionary else [dict(params,style='mie_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0],MieMixture(parsed,mix='arithmetic',cutoff_mode='energy_shift'))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

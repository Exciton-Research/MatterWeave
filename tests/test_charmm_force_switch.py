"""Conservative CHARMM force-switch energy, shifted charges and 1-4 terms."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CharmmForceSwitch,CharmmForceSwitchDihedrals,CoulombShiftedForce,
    Cell,State,PeriodicImages,SpecialBonds,evaluate)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_charmm import PAIRS,state

try:
    import numpy as np
except ImportError:
    np=None


def integrated_reference(r,inner,cutoff,epsilon,sigma_squared):
    """80-digit integral of the distributed force, in dimensional powers."""
    with localcontext() as context:
        context.prec=80
        radius,ri,rc,eps,sig2=map(Decimal.from_float,map(float,(r,inner,cutoff,epsilon,sigma_squared)))
        a,b=ri*ri,rc*rc
        weights=(b*b*(b-3*a),6*a*b,-3*(a+b),Decimal(2))
        energy=Decimal(0);lower=max(radius,ri)
        for power,amplitude in ((-13,48*eps*sig2**6),(-7,-24*eps*sig2**3)):
            for k,w in enumerate(weights):
                n=power+2*k+1
                value=(rc**n-lower**n)/n if n else (rc/lower).ln()
                energy+=amplitude*w*value/(b-a)**3
        if radius<ri:
            q=(sig2/(radius*radius))**3;edge=(sig2/(ri*ri))**3
            energy+=4*eps*(q*(q-1)-edge*(edge-1))
        return float(energy)


def models():
    return (CharmmForceSwitch(PAIRS,inner=1.1,cutoff=2.5),CoulombShiftedForce(cutoff=2.5),
        CharmmForceSwitchDihedrals(((0,1,2,3,1),),((1,.3,2,.2,.5),),PAIRS,inner=1.1,cutoff=2.5,coulomb_cutoff=2.5))


class CharmmForceSwitchPhysics(TestCase):
    def test_independent_high_precision_integral_and_cutoff_limits(self):
        for inner,cutoff in ((2.,3.),(2.9999,3.)):
            m=CharmmForceSwitch(((1,1,.4,1.2,.2,1.1),),inner=inner,cutoff=cutoff)
            for radius in (.9*inner,inner,inner+.2*(cutoff-inner),inner+.7*(cutoff-inner),cutoff-1e-8):
                actual,scale=m._radial(radius*radius,.4,1.2**2)
                expected=integrated_reference(radius,inner,cutoff,.4,1.2**2)
                self.assertAlmostEqual(actual,expected,delta=max(1e-28,abs(expected)*8e-12))
                q=(1.2/radius)**6
                switch=1.
                if radius>inner:
                    y=(cutoff*cutoff-radius*radius)/(cutoff*cutoff-inner*inner)
                    switch=y*y*(3-2*y)
                self.assertAlmostEqual(scale*radius,24*.4*q*(2*q-1)/radius*switch,delta=2e-12)
            self.assertEqual(m._radial(cutoff*cutoff,.4,1.2**2),(0.,0.))
        m=models()[0]
        energies=[abs(m._radial((2.5-h)**2,.4,.9**2)[0]) for h in (1e-4,5e-5,2.5e-5)]
        self.assertAlmostEqual(energies[0]/energies[1],8.,delta=.003)
        self.assertAlmostEqual(energies[1]/energies[2],8.,delta=.002)

    def test_charge_pair_shift_has_no_charge_square_self_energy(self):
        s=State((7,19),(1.,1.),((0.,0.,0.),(2.,0.,0.)),((0.,)*3,)*2,charges=(.4,-.3))
        m=CoulombShiftedForce(cutoff=3.,dielectric=2.)
        result=evaluate(s,(m,),virial=True)
        q=.4*(-.3)/2.
        self.assertAlmostEqual(result.energy,q*(1/2+2/9-2/3),delta=1e-17)
        self.assertAlmostEqual(result.forces[1][0],q*(1/4-1/9),delta=1e-17)
        self.assertEqual(evaluate(State((0,),(1.,),((0.,)*3,),((0.,)*3,),charges=(1.,)),(m,)).energy,0.)
        excluded=replace(m,special_bonds=SpecialBonds(((7,19),),lj=(1.,1.,1.),coul=(0.,0.,0.)))
        self.assertEqual(evaluate(replace(s,positions=((0.,)*3,)*2),(excluded,)).energy,0.)

    def test_all_cartesian_and_affine_derivatives(self):
        s=state();h=1e-6
        for m in models():
            result=evaluate(s,(m,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                increment=1e-5
                for sign in (-2,-1,1,2):
                    x=[list(v) for v in s.positions];x[i][a]+=sign*increment
                    values.append(evaluate(replace(s,positions=x),(m,)).energy)
                derivative=(values[0]-8*values[1]+8*values[2]-values[3])/(12*increment)
                self.assertAlmostEqual(result.forces[i][a],-derivative,delta=8e-9)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    values.append(evaluate(replace(s,positions=x,cell=cell),(m,)).energy)
                self.assertAlmostEqual(result.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=2e-8)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_primitive_cell_self_images_and_invalid_parameters(self):
        cell=Cell((1.4,)*3)
        s=State((0,),(1.,),((.3,.4,.5),),((0.,)*3,),cell,charges=(.4,))
        for m in (CharmmForceSwitch(((1,1,.4,.9,.2,.8),),inner=1.1,cutoff=2.5),CoulombShiftedForce(cutoff=2.5)):
            result=evaluate(s,(PeriodicImages(m),),virial=True)
            self.assertEqual(result.forces,((0.,)*3,))
            energy=0.;diagonal=[0.]*3
            for translation in product(range(-2,3),repeat=3):
                if translation==(0,0,0):continue
                delta=tuple(1.4*v for v in translation);r=sqrt(sum(v*v for v in delta))
                if r>=2.5:continue
                if isinstance(m,CharmmForceSwitch):
                    value,scale=m._radial(r*r,.4,.9**2)
                else:
                    value=.16*(1/r+r/2.5**2-2/2.5);scale=.16*(1/r**2-1/2.5**2)/r
                energy+=value/2
                for a in range(3):diagonal[a]+=.5*scale*delta[a]**2
            self.assertAlmostEqual(result.energy,energy,delta=2e-15)
            for actual,expected in zip(result.virial[:3],diagonal):self.assertAlmostEqual(actual,expected,delta=3e-15)
        for kwargs in (dict(inner=0.),dict(inner=3.,cutoff=2.)):
            with self.assertRaises(ValueError):CharmmForceSwitch(PAIRS,**kwargs)
        with self.assertRaises(ValueError):CoulombShiftedForce(cutoff=0.)
        with self.assertRaises(ValueError):replace(models()[2],coulomb_cutoff=0.)


@skipUnless(np is not None,'requires arrays extra')
class CharmmForceSwitchRuns(TestCase):
    def test_deleted_imported_system_and_weighted_torsion_protocol(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_datafile import FULL
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json'
                text=FULL.replace('Dihedral Coeffs # opls','Dihedral Coeffs # charmmfsw').replace('1 .1 .2 .3 .4','1 .3 2 0 1')
                data.write_text(text+'\nPair Coeffs # lj/charmmfsw\n\n1 .4 .9 .2 .8\n2 .3 1.1 .15 .95\n')
                params=dict(charmm_force_switch=dict(inner=1.1,cutoff=2.5,lammps_coefficients='lj/charmmfsw'),
                    coulomb_shifted_force=dict(cutoff=2.5),
                    charmm_force_switch_dihedrals=dict(inner=1.1,cutoff=2.5,coulomb_cutoff=2.5,
                        topology='system',lammps_coefficients='charmmfsw'))
                potentials=params if dictionary else [dict(p,style=name) for name,p in params.items()]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name,atom_style='full'),
                    potentials=potentials,special_bonds=dict(bonds='system',lj=[0,0,0],coul=[0,0,0]),dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_point_sphere_body_ensembles_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();terms=models()
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                        potentials=terms,dt=.0001,steps=6,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

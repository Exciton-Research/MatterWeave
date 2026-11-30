"""Live charge/radius expression inputs, weight selection and physical work."""

from dataclasses import replace
from itertools import product
import json
from math import exp,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ChargeExpressionPair,SphereExpressionPair,ExpressionPair,RadialMixture,Coulomb,
    SpecialBonds,PeriodicImages,ImageSpecialBonds,Cell,State,evaluate,ChargeEquilibration,read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.expressions import RadialExpression
from tests.test_mie import system as positions

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return replace(positions(),charges=(.7,-.4,.3,-.6),radii=(.2,.3,.25,.35))


def models():
    return (ChargeExpressionPair('qi*qj*exp(-.4*r)/r+.3*exp(-r)',3.2,dielectric=2.),
        SphereExpressionPair('.4*(r-radi-radj)^2+.1*radi*radj/r',3.2))


def mixed(mode='none'):
    charge,sphere=models()
    return RadialMixture(((1,1,replace(charge,cutoff_mode=mode)),(1,2,ExpressionPair('.2*exp(-r)',3.2,cutoff_mode=mode)),
        (2,2,replace(sphere,cutoff_mode=mode))))


def table(kind,mode='none'):
    child=models()[kind=='sphere']
    return RadialMixture(tuple((a,b,replace(child,cutoff=c,cutoff_mode=mode))
        for a,b,c in ((1,1,2.7),(1,2,3.2),(2,2,3.))))


def write_data(path,kind,p=None,s=None,*,compact=False):
    s=system() if s is None else s;p=table(kind) if p is None else p
    style='lepton/coul' if kind=='charge' else 'lepton/sphere';lines=['Particle expressions','',
        f'{len(s.ids)} atoms',f'{max(s.types)} atom types']
    lines += [f'0 {v:.17g} {a}lo {a}hi' for a,v in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    if kind=='charge':
        lines+=['','Masses','']+[f'{t} {s.masses[s.types.index(t)]:.17g}' for t in sorted(set(s.types))]
    lines+=['','PairIJ Coeffs # '+style,'']
    for a,b,child in p.pairs:
        text=child.expression+''.join('; '+name+'='+format(v,'.17g') for name,v in child.parameters)
        if compact:text=''.join(text.split())
        lines.append(f'{a} {b} '+json.dumps(text)+' '+str(child.cutoff))
    lines+=['','Atoms # '+('full' if kind=='charge' else 'sphere'),'']
    for i,(t,m,q,x) in enumerate(zip(s.types,s.masses,s.charges,s.positions)):
        fields=(i+1,1,t,q,*x) if kind=='charge' else (i+1,t,2*s.radii[i],m/(4*pi*s.radii[i]**3/3),*x)
        lines.append(' '.join(map(str,fields)))
    lines+=['','Velocities','']
    for i,v in enumerate(s.velocities):
        fields=(i+1,*v) if kind=='charge' else (i+1,*v,*s.angular_velocities[i])
        lines.append(' '.join(map(str,fields)))
    path.write_text('\n'.join(lines)+'\n')


class ParticleExpressionPhysics(TestCase):
    def test_analytic_charge_scaling_radius_forces_and_live_values(self):
        s=State((0,1),(1.,)*2,((1.2,0.,0.),(0.,)*3),((0.,)*3,)*2,charges=(.7,-.4),radii=(.2,.35))
        charge,sphere=models();q=.7*(-.4)/2;r=1.2
        energy=q*exp(-.4*r)/r+.3*exp(-r)
        force=q*exp(-.4*r)/r*(.4+1/r)+.3*exp(-r)
        actual=evaluate(s,(charge,));self.assertAlmostEqual(actual.energy,energy,delta=2e-16)
        self.assertAlmostEqual(actual.forces[0][0],force,delta=2e-16)
        d=r-.2-.35;energy=.4*d*d+.1*.2*.35/r;force=-.8*d+.1*.2*.35/r**2
        actual=evaluate(s,(sphere,));self.assertAlmostEqual(actual.energy,energy,delta=2e-16)
        self.assertAlmostEqual(actual.forces[0][0],force,delta=2e-16)
        self.assertNotEqual(evaluate(replace(s,charges=(.1,.2)),(charge,)).energy,evaluate(s,(charge,)).energy)
        self.assertNotEqual(evaluate(replace(s,radii=(.4,.1)),(sphere,)).energy,evaluate(s,(sphere,)).energy)
        for p in models():self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_charge_and_lj_weights_are_selected_per_child(self):
        s=system();special=SpecialBonds(((0,1),),lj=(.2,.4,.6),coul=(.8,.7,.5))
        charge,sphere=models()
        for p,kind in ((charge,'coul'),(sphere,'lj')):
            pair=replace(s,ids=(0,1),masses=s.masses[:2],positions=s.positions[:2],velocities=s.velocities[:2],
                types=(1,1),charges=s.charges[:2],radii=s.radii[:2],angular_velocities=s.angular_velocities[:2])
            bare=evaluate(pair,(p,));weighted=evaluate(pair,(replace(p,special_bonds=special),))
            expected=.8 if kind=='coul' else .2
            self.assertAlmostEqual(weighted.energy,expected*bare.energy,delta=2e-16)

    def test_mixed_cartesian_and_all_affine_derivatives(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.8,.7,.5))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for mode in ('none','energy_shift','force_shift'):
            for p in (replace(models()[0],cutoff_mode=mode,special_bonds=special),
                    replace(models()[1],cutoff_mode=mode,special_bonds=special),replace(mixed(mode),special_bonds=special)):
                actual=evaluate(s,(p,),virial=True)
                for i,a in product(range(4),range(3)):
                    values=[]
                    for sign in (-1,1):
                        x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                    self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-9)
                for a,b in product(range(3),repeat=2):
                    values=[]
                    for sign in (-1,1):
                        transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                        cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                        values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
                    self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-9)

    def test_primitive_charge_and_radius_images(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),charges=(.4,),radii=(.3,))
        p=ChargeExpressionPair('qi*qj*exp(-r)/r',2.8);actual=evaluate(s,(PeriodicImages(p),),virial=True)
        pair=.16*exp(-2)/2;force=pair*1.5
        self.assertAlmostEqual(actual.energy,3*pair,delta=1e-17);self.assertEqual(actual.forces,((0.,)*3,))
        for value in actual.virial[:3]:self.assertAlmostEqual(value,2*force,delta=1e-17)
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),coul=(0.,)*3))
        self.assertAlmostEqual(evaluate(s,(excluded,)).energy,2*pair,delta=1e-17)
        sphere=SphereExpressionPair('(r-radi-radj)^2',2.8)
        self.assertAlmostEqual(evaluate(s,(PeriodicImages(sphere),)).energy,3*1.4**2,delta=2e-15)

    def test_input_validation_and_charge_provider_companion_guard(self):
        q,sphere=models();s=system()
        with self.assertRaises(ValueError):evaluate(replace(s,radii=None,angular_velocities=None),(sphere,))
        with self.assertRaises(ValueError):replace(q,dielectric=0.)
        with self.assertRaises(ValueError):replace(q,parameters=(('qi',1.),))
        for inputs in ((['qi'],),('r',),('qi','qi')):
            with self.assertRaises(ValueError):RadialExpression('r',inputs=inputs)
        expression=RadialExpression('qi*r',inputs=('qi',))
        with self.assertRaises(ValueError):expression.at(1.,2.)
        self.assertEqual(expression.at(1.,2.,variables=dict(qi=.4)),(.4,.4))
        table=RadialMixture(((1,1,ChargeExpressionPair('qi*qj/r')),))
        self.assertTrue(table.uses_charges)
        state=State((0,1),(1.,)*2,((1.,0.,0.),(0.,)*3),((0.,)*3,)*2)
        provider=ChargeEquilibration(((1,-.2,3.),),cutoff=2.5)
        with self.assertRaises(ValueError):evaluate(state,(provider,table))

    def test_symmetric_formulas_follow_particles_when_storage_order_changes(self):
        s=system();order=(3,1,0,2)
        params={name:tuple(getattr(s,name)[i] for i in order) for name in
            ('ids','masses','positions','velocities','types','charges','radii','angular_velocities')}
        reordered=replace(s,**params)
        for p in (*models(),mixed('force_shift')):
            a,b=evaluate(s,(p,),virial=True),evaluate(reordered,(p,),virial=True)
            self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
            for i,j in enumerate(order):
                for x,y in zip(b.forces[i],a.forces[j]):self.assertAlmostEqual(x,y,delta=1e-15)

    def test_quoted_source_imports_cutoff_fallback_and_dielectric(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data'
            for kind in ('charge','sphere'):
                p=table(kind);style='lepton/coul' if kind=='charge' else 'lepton/sphere'
                write_data(path,kind,p);parsed=read_lammps_data(path)
                options=dict(dielectric=2.) if kind=='charge' else {}
                self.assertEqual(RadialMixture(parsed.radial_pairs(style,**options)),p)
                self.assertEqual(parsed.state.charges,system().charges if kind=='charge' else (0.,)*4)
                if kind=='sphere':self.assertEqual(parsed.state.radii,system().radii)
                with self.assertRaises(ValueError):parsed.radial_pairs('lepton',dielectric=2.)
                path.write_text('\n'.join(line.rsplit(' ',1)[0] if line.startswith(('1 1 "','1 2 "','2 2 "')) else line
                    for line in path.read_text().splitlines())+'\n')
                with self.assertRaises(ValueError):read_lammps_data(path).radial_pairs(style)
                self.assertEqual(tuple(row[2]['cutoff'] for row in read_lammps_data(path).radial_pairs(style,3.)),(3.,)*3)

    def test_radius_expression_receives_prepared_plastic_contact_radii(self):
        from matterweave import velocity_verlet
        from tests.test_mdr import pair,model
        contact=model();p=SphereExpressionPair('.01*(r-radi-radj)^2',3.)
        states=list(velocity_verlet(pair(),(contact,p),.0001,100))
        self.assertGreater(states[-1][0].radii[0],states[0][0].radii[0])
        for state,force in states[::10]:
            own=evaluate(state,(contact,),virial=True)
            current=replace(state,radii=own.updated_radii,contact_history=())
            expected=evaluate(current,(p,),virial=True)
            for terms in ((contact,p),(p,contact)):
                actual=evaluate(state,terms,virial=True)
                self.assertAlmostEqual(actual.energy,own.energy+expected.energy,delta=1e-18)
                for row,left,right in zip(actual.forces,own.forces,expected.forces):
                    for value,a,b in zip(row,left,right):self.assertAlmostEqual(value,a+b,delta=2e-13)


@skipUnless(np is not None,'requires arrays extra')
class ParticleExpressionRuns(TestCase):
    def test_deleted_imported_protocol_continuation_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for kind,dictionary in product(('charge','sphere'),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json';write_data(data,kind)
                params=dict(lammps_coefficients='lepton/coul' if kind=='charge' else 'lepton/sphere',cutoff_mode='force_shift')
                if kind=='charge':params['dielectric']=2.
                entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    for name in ('positions','forces','charges','radii'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_all_baths_and_exact_restart_with_actual_sphere_inputs(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),angular_velocities=((.1,.2,.3),(-.2,.1,-.3),(.2,-.1,.1),(.1,-.2,-.1)))
        with TemporaryDirectory() as tmp:
            for p in (*models(),mixed('force_shift')):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,
                        potentials=(p,),dt=.0002,steps=6,pressure=True,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','radii','angular_velocities','torques'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_charge_point_and_ellipsoid_baths_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=positions();charge=models()[0]
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=(.7,-.4,.3,-.6),
                        potentials=(charge,),dt=.0002,steps=6,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

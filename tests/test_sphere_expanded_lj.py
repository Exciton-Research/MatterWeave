"""Live radius-based LJ gaps, mixed types, affine work and plastic coupling."""

from dataclasses import replace
from itertools import product
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (SphereExpandedLennardJones,SphereExpandedLennardJonesMixture,ExpandedLennardJones,
    SpecialBonds,PeriodicImages,ImageSpecialBonds,State,Cell,evaluate,read_lammps_data)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_particle_expressions import system

try:
    import numpy as np
except ImportError:
    np=None


def model(rule='geometric',mode='none',override=False):
    rows=((1,1,.4,.4,1.8),(2,2,.7,.45,2.2))
    if override:rows+=((1,2,.3,.42,2.),)
    return SphereExpandedLennardJonesMixture(rows,mix=rule,cutoff_mode=mode)


def write_data(path,p,state=None,*,diagonal=True):
    s=system() if state is None else state
    lines=['Sphere-expanded LJ','',f'{len(s.ids)} atoms',f'{max(s.types)} atom types']
    lines += [f'0 {v:.17g} {a}lo {a}hi' for a,v in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    lines+=['',('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # lj/expand/sphere','']
    for a,b,*row in p.coefficients:lines.append(' '.join(map(str,(a,*row) if diagonal else (a,b,*row))))
    lines+=['','Atoms # sphere','']
    for i,(t,m,r,x) in enumerate(zip(s.types,s.masses,s.radii,s.positions)):
        lines.append(' '.join(map(str,(i+1,t,2*r,m/(4*pi*r**3/3),*x))))
    lines+=['','Velocities','']
    for i,(v,w) in enumerate(zip(s.velocities,s.angular_velocities)):lines.append(' '.join(map(str,(i+1,*v,*w))))
    path.write_text('\n'.join(lines)+'\n')


class SphereExpandedPhysics(TestCase):
    def test_analytic_gap_energy_force_live_sizes_and_true_support(self):
        s=State((0,1),(1.,)*2,((1.2,0.,0.),(0.,)*3),((0.,)*3,)*2,radii=(.2,.3))
        for mode in ('none','energy_shift','force_shift'):
            p=SphereExpandedLennardJones(.4,.4,1.8,cutoff_mode=mode)
            fixed=ExpandedLennardJones(.4,.4,.5,1.8,cutoff_mode=mode)
            actual,expected=evaluate(s,(p,),virial=True),evaluate(s,(fixed,),virial=True)
            self.assertEqual(actual,expected)
            larger=replace(s,radii=(.25,.35));self.assertNotEqual(evaluate(larger,(p,)).energy,actual.energy)
            self.assertAlmostEqual(p.interaction_cutoff(larger),1.8+.7,delta=2e-16)
            edge=replace(s,positions=((2.3,0.,0.),(0.,)*3))
            self.assertEqual(evaluate(edge,(p,)).energy,0.)
        # A change of radius can bring a previously absent pair into range.
        s=replace(s,positions=((2.4,0.,0.),(0.,)*3));p=SphereExpandedLennardJones(.4,.4,1.8)
        self.assertEqual(evaluate(s,(p,)).energy,0.)
        self.assertNotEqual(evaluate(replace(s,radii=(.35,.35)),(p,)).energy,0.)

    def test_all_mixing_rules_explicit_sixthpower_override_and_serialization(self):
        for rule in ('geometric','arithmetic','sixthpower'):
            p=model(rule);child=p._parameters[1,2]
            self.assertAlmostEqual(child.epsilon,(.4*.7)**.5 if rule!='sixthpower' else 0.,delta=2e-16)
            self.assertEqual(model(rule,override=True)._parameters[1,2].epsilon,.3)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        s=system();p=model();order=(3,1,0,2)
        reordered=replace(s,**{name:tuple(getattr(s,name)[i] for i in order) for name in
            ('ids','masses','types','positions','velocities','charges','radii','angular_velocities')})
        a,b=evaluate(s,(p,)),evaluate(reordered,(p,));self.assertAlmostEqual(a.energy,b.energy,delta=1e-16)
        for i,j in enumerate(order):
            for x,y in zip(b.forces[i],a.forces[j]):self.assertAlmostEqual(x,y,delta=2e-16)

    def test_cartesian_and_nine_affine_derivatives_fractional_weights(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for mode in ('none','energy_shift','force_shift'):
            p=replace(model('arithmetic',mode,True),special_bonds=special);actual=evaluate(s,(p,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-10)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-10)

    def test_primitive_images_core_domains_and_explicit_exclusions(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),radii=(.3,))
        p=SphereExpandedLennardJones(.4,.5,1.9);actual=evaluate(s,(PeriodicImages(p),),virial=True)
        energy,force=ExpandedLennardJones(.4,.5,.6,1.9).radial(2.)
        self.assertAlmostEqual(actual.energy,3*energy,delta=5e-17);self.assertEqual(actual.forces,((0.,)*3,))
        for value in actual.virial[:3]:self.assertAlmostEqual(value,2*force,delta=5e-17)
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,)*3))
        self.assertAlmostEqual(evaluate(s,(excluded,)).energy,2*energy,delta=5e-17)
        with self.assertRaises(ValueError):evaluate(replace(s,radii=None,angular_velocities=None),(p,))
        two=State((0,1),(1.,)*2,((0.,)*3,(.5,0.,0.)),((0.,)*3,)*2,radii=(.3,)*2)
        with self.assertRaises(ValueError):evaluate(two,(p,))
        self.assertEqual(evaluate(two,(replace(p,epsilon=0.),)).energy,0.)

    def test_diagonal_pairij_imports_and_positive_core_cutoff_fallbacks(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data'
            for diagonal in (False,True):
                p=model(override=not diagonal);write_data(path,p,diagonal=diagonal)
                self.assertEqual(SphereExpandedLennardJonesMixture(read_lammps_data(path).pair_coefficients('lj/expand/sphere')),p)
                lines=[];inside=False
                for line in path.read_text().splitlines():
                    if line.startswith('Pair'):inside=True
                    elif line.startswith('Atoms'):inside=False
                    elif inside and line.strip():line=line.rsplit(' ',1)[0]
                    lines.append(line)
                path.write_text('\n'.join(lines)+'\n')
                with self.assertRaises(ValueError):read_lammps_data(path).pair_coefficients('lj/expand/sphere')
                rows=read_lammps_data(path).pair_coefficients('lj/expand/sphere',2.)
                self.assertEqual(tuple(r[-1] for r in rows),(2.,)*len(p.coefficients))

    def test_plastic_radius_preparation_changes_support_and_pair_energy(self):
        from matterweave import velocity_verlet
        from tests.test_mdr import pair,model as contact_model
        s=pair();s=replace(s,ids=(0,1,2),masses=(*s.masses,1.),types=(1,1,2),charges=(0.,)*3,
            positions=(*s.positions,(4.5,2.4,2.)),velocities=(*s.velocities,(0.,)*3),
            radii=(*s.radii,.2),angular_velocities=(*s.angular_velocities,(.1,.2,.3)))
        p=SphereExpandedLennardJonesMixture(((1,1,0.,.2,3.),(2,2,0.,.2,3.),(1,2,.001,.2,3.)))
        contact=contact_model();states=list(velocity_verlet(s,(contact,p),.0001,100))
        self.assertGreater(states[-1][0].radii[0],states[0][0].radii[0])
        for state,result in states[::10]:
            own=evaluate(state,(contact,),virial=True);current=replace(state,radii=own.updated_radii,contact_history=())
            expected=evaluate(current,(p,),virial=True)
            for terms in ((contact,p),(p,contact)):
                actual=evaluate(state,terms,virial=True);self.assertEqual(actual.energy,expected.energy)
                for row,a,b in zip(actual.forces,own.forces,expected.forces):
                    for value,left,right in zip(row,a,b):self.assertAlmostEqual(value,left+right,delta=2e-13)


@skipUnless(np is not None,'requires arrays extra')
class SphereExpandedRuns(TestCase):
    def test_all_baths_exact_restart_and_deleted_imported_protocol(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for p in (SphereExpandedLennardJones(.4,.4,2.,cutoff_mode='force_shift'),model(mode='force_shift')):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
                        angular_velocities=((.1,.2,.3),)*4,potentials=(p,),dt=.0002,steps=6,pressure=True,**control))
                    path=root/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','radii','angular_velocities','torques'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            for dictionary in (False,True):
                data=root/'system.data';source=root/'run.json';p=model();write_data(data,p)
                params=dict(lammps_coefficients='lj/expand/sphere',cutoff_mode='energy_shift')
                entries=dict(sphere_expanded_lj_mixture=params) if dictionary else [dict(params,style='sphere_expanded_lj_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials,(replace(p,cutoff_mode='energy_shift'),))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

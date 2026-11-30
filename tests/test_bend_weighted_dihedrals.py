"""Quadratic angle envelopes, cyclic force tables and conservative coupling."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BendWeightedDihedrals,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_dihedral_tables import model as table_model,write_data as table_data,write_table,independent_curves
from tests.test_spherical_dihedrals import angular_state

try:
    import numpy as np
except ImportError:
    np=None


def model(interpolation='spline',supplied=False,resolution=11):
    p=table_model(interpolation,supplied,resolution)
    return BendWeightedDihedrals(p.dihedrals,p.coefficients,interpolation,resolution,envelopes=((1,.7,.5,1.7),))


def envelope(q,k,lo,hi):
    return (k,0.) if q<=lo else (k*(1-(q-lo)**2/(hi-lo)**2),-2*k*(q-lo)/(hi-lo)**2)


def oracle(p,phi,t1,t2):
    sample=independent_curves(p);energy,force,raw,mean=sample(phi);_,k,lo,hi=p.envelopes[0]
    g1,d1=envelope(t1,k,lo,hi);g2,d2=envelope(t2,k,lo,hi)
    return g1*g2*energy,(g1*g2*force,-d1*g2*energy,-g1*d2*energy),g1*g2*raw


def write_data(path,p,s=None,table='torsion.table'):
    table_data(path,p,s,table);text=path.read_text().replace('Dihedral Coeffs # table','Dihedral Coeffs # table/cut')
    for label,k,lo,hi in p.envelopes:
        line=str(label)+' '+table+' TORSION'
        text=text.replace(line,f'{label} aat {k:.17g} {lo*180/pi:.17g} {hi*180/pi:.17g} '+table+' TORSION')
    path.write_text(text)


class BendWeightedTests(TestCase):
    def test_independent_energy_and_all_three_angular_work_components(self):
        for interpolation,supplied in product(('linear','spline'),(False,True)):
            p=model(interpolation,supplied)
            for t1,t2 in ((.3,.4),(.9,.3),(.3,1.2),(.9,1.2),(1.7,.9),(2.3,.9),(2.3,2.4)):
                phi=.9;s=angular_state(phi,t1,t2);a=evaluate(s,(p,),virial=True);energy,work,raw=oracle(p,phi,t1,t2)
                self.assertAlmostEqual(a.energy,energy,delta=2e-15)
                directions=((0.,-1.2*sin(t2)*sin(phi),1.2*sin(t2)*cos(phi)),(-1.1*sin(t1),1.1*cos(t1),0.),
                    (1.2*sin(t2),1.2*cos(t2)*cos(phi),1.2*cos(t2)*sin(phi)))
                for force,direction,expected in zip((a.forces[3],a.forces[0],a.forces[3]),directions,work):
                    self.assertAlmostEqual(sum(x*y for x,y in zip(force,direction)),expected,delta=4e-15)

    def test_cartesian_all_affine_derivatives(self):
        h=1e-6;s=angular_state()
        for interpolation,supplied in product(('linear','spline'),(False,True)):
            p=model(interpolation,supplied);a=evaluate(s,(p,),virial=True)
            self.assertAlmostEqual(sum(a.virial[:3]),0.,delta=3e-15)
            for i,axis in product(range(5),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-10)
            index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-10)

    def test_source_quadratic_continuation_sign_symmetry_and_inactive_limits(self):
        p=model();s=angular_state(theta1=2.3,theta2=.9)
        self.assertLess(evaluate(s,(p,)).energy,0.)
        self.assertEqual(evaluate(s,(p,)),evaluate(s,(replace(p,envelopes=((1,-.7,.5,1.7),)),)))
        zero=replace(p,envelopes=((1,0.,.5,1.7),));bad=replace(s,positions=((2.,)*3,)*5)
        self.assertEqual(evaluate(bad,(zero,)).energy,0.)
        row=p.coefficients[0];constant=replace(p,coefficients=((1,row[1],(1.,)*len(row[1]),()),),envelopes=((1,.7,.5,pi),))
        s=angular_state(theta1=pi);x=list(s.positions);x[0]=(.9,2.,2.);s=replace(s,positions=x)
        with self.assertRaises(ValueError):evaluate(s,(constant,))
        x=list(s.positions);x[3]=(4.5,2.,2.)
        self.assertEqual(evaluate(replace(s,positions=x),(constant,)).forces,((0.,)*3,)*5)
        # Below onset, two envelope factors give K squared.
        below=angular_state(theta1=.3,theta2=.4);a=evaluate(below,(p,));b=evaluate(below,(table_model(),))
        self.assertAlmostEqual(a.energy,.7**2*b.energy,delta=2e-16)

    def test_import_serde_domains_and_periodic_winding(self):
        p=model();self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data';write_data(path,p)
            row=read_lammps_data(path).typed_coefficients('Dihedrals','table/cut')[0]
            for x,y in zip(row[:4],p.envelopes[0]):self.assertAlmostEqual(x,y,delta=3e-16)
            self.assertEqual(row[4:],('torsion.table','TORSION'))
        for envelopes in ((),((1,.7,.5,.5),),((2,.7,.5,1.7),),((1,.7,.5,1.7),(1,.3,.5,1.7))):
            with self.assertRaises(ValueError):replace(p,envelopes=envelopes)
        s=angular_state();x=list(s.positions);x[0]=(x[0][0]+s.cell.lengths[0],*x[0][1:])
        self.assertAlmostEqual(evaluate(replace(s,positions=x),(p,)).energy,evaluate(s,(p,)).energy,delta=5e-16)


@skipUnless(np is not None,'requires arrays extra')
class BendWeightedRuns(TestCase):
    def test_all_modes_baths_finite_particles_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for interpolation,supplied in product(('linear','spline'),(False,True)):
                p=model(interpolation,supplied);s=replace(angular_state(),cell=Cell(angular_state().cell.lengths))
                for geometry,controls in product(({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_protocol_forms_imported_files_and_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary,imported in product((False,True),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,table,source=root/'molecule.data',root/'torsion.table',root/'run.json';p=model()
                write_data(data,p);write_table(table,p);params=dict(topology='system',interpolation='spline',resolution=11)
                params.update(dict(lammps_coefficients='table/cut') if imported else dict(files=[[1,table.name,'TORSION']],envelopes=p.envelopes))
                entries=dict(bend_weighted_dihedrals=params) if dictionary else [dict(params,style='bend_weighted_dihedrals')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertIn(table.resolve(),run.source_paths);data.unlink();table.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

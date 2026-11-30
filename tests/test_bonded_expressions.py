"""Analytic custom bonded laws, source coordinates, safe parsing and restart."""

from dataclasses import replace
from itertools import product
import json
from math import cos,log,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ExpressionBonds,ExpressionAngles,ExpressionDihedrals,State,Cell,evaluate,read_lammps_data
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_dihedral_models import system

try:
    import numpy as np
except ImportError:
    np=None


SCHEMAS={ExpressionBonds:('Bonds','bond','expression_bonds'),ExpressionAngles:('Angles','angle','expression_angles'),
    ExpressionDihedrals:('Dihedrals','dihedral','expression_dihedrals')}


def models():
    return (ExpressionBonds(((0,1,1),(1,2,1),(2,3,1)),((1,.9,'k*r^2+.2*r^3+4; k=.4'),)),
        ExpressionAngles(((0,1,2,1),(1,2,3,1)),((1,1.1,'k*theta^2+.2*(1-cos(2*theta))+.1; k=.4'),)),
        ExpressionDihedrals(((0,1,2,3,1),),((1,'.3*(1+cos(2*phi-.4))+.1*sin(phi)+.2*phi'),)))


def write_data(path,m,s=None,*,compact=False):
    s=system() if s is None else s;kind,token,native=SCHEMAS[type(m)]
    rows=[]
    for row in m.coefficients:
        expression=row[-1]+''.join('; '+name+'='+format(value,'.17g') for name,value in m.parameters)
        if compact:expression=''.join(expression.split())
        reference=() if kind=='Dihedrals' else (row[1]*180/pi if kind=='Angles' else row[1],)
        rows.append(' '.join(map(str,(row[0],*reference)))+' '+json.dumps(expression))
    topology=getattr(m,kind.lower())
    connections='\n'.join(' '.join(map(str,(i+1,row[-1],*(v+1 for v in row[:-1])))) for i,row in enumerate(topology))
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    path.write_text('Bonded expression import\n\n4 atoms\n2 atom types\n'+str(len(topology))+' '+kind.lower()+'\n1 '+token+' types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'+kind[:-1]+' Coeffs # lepton\n\n'+'\n'.join(rows)+
        '\n\nAtoms # full\n\n'+atoms+'\n\nVelocities\n\n'+velocities+'\n\n'+kind+'\n\n'+connections+'\n')


class BondedExpressionPhysics(TestCase):
    def test_independent_coordinate_energies_and_signed_torsion_work(self):
        for phi in (-2.4,-.7,.4,1.2,2.6):
            s=system(phi);bond,angle,torsion=models();d=.1
            self.assertAlmostEqual(evaluate(s,(bond,)).energy,3*(.4*d*d+.2*d**3),delta=2e-16)
            theta=pi/2-1.1
            self.assertAlmostEqual(evaluate(s,(angle,)).energy,2*(.4*theta*theta+.2*(1-cos(2*theta))),delta=1e-15)
            positive=phi+2*pi if phi<0 else phi
            energy=.3*(1+cos(2*positive-.4))+.1*sin(positive)+.2*positive
            derivative=-.6*sin(2*positive-.4)+.1*cos(positive)+.2
            actual=evaluate(s,(torsion,));work=-actual.forces[3][1]*sin(phi)+actual.forces[3][2]*cos(phi)
            self.assertAlmostEqual(actual.energy,energy,delta=1e-15);self.assertAlmostEqual(work,-derivative,delta=8e-16)
            for m in models():self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_cartesian_all_affine_gradients_and_periodic_bond_images(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for m in models():
            actual=evaluate(s,(m,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(m,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=7e-10)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(m,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=1e-9)
            x=list(s.positions);x[0]=tuple(a+b for a,b in zip(x[0],s.cell.vectors[1]))
            self.assertAlmostEqual(evaluate(replace(s,positions=x),(m,)).energy,actual.energy,delta=1e-15)

    def test_offsets_parameters_and_positive_phi_branch(self):
        s=system();bond,angle,torsion=models()
        self.assertAlmostEqual(evaluate(s,(replace(bond,auto_offset=False),)).energy-evaluate(s,(bond,)).energy,12.,delta=2e-15)
        self.assertAlmostEqual(evaluate(s,(replace(angle,auto_offset=False),)).energy-evaluate(s,(angle,)).energy,.2,delta=1e-16)
        p=ExpressionBonds(((0,1,1),),((1,.9,'k*r^2+q'),),parameters=(('k',.4),('q',2.)))
        self.assertAlmostEqual(evaluate(s,(p,)).energy,.004,delta=2e-16)
        phi=ExpressionDihedrals(((0,1,2,3,1),),((1,'phi'),))
        self.assertAlmostEqual(evaluate(system(-.7),(phi,)).energy,2*pi-.7,delta=1e-15)

    def test_constants_collinear_limits_domains_and_invalid_syntax(self):
        s=replace(system(),positions=((0.,)*3,)*4)
        for cls,topology,coefficients in ((ExpressionBonds,((0,1,1),),((1,0.,'2'),)),
                (ExpressionAngles,((0,1,2,1),),((1,0.,'2'),)),(ExpressionDihedrals,((0,1,2,3,1),),((1,'2'),))):
            m=cls(topology,coefficients);actual=evaluate(s,(m,))
            self.assertEqual(actual.energy,2. if cls is ExpressionDihedrals else 0.)
            self.assertEqual(actual.forces,((0.,)*3,)*4)
        zero=ExpressionBonds(((0,1,1),),((1,0.,'r^2'),));self.assertEqual(evaluate(s,(zero,)).forces,((0.,)*3,)*4)
        with self.assertRaises(ValueError):evaluate(s,(replace(zero,coefficients=((1,1.,'r^2'),)),))
        straight=replace(system(),positions=((1.,0.,0.),(0.,)*3,(-1.,0.,0.),(2.,1.,0.)))
        m=ExpressionAngles(((0,1,2,1),),((1,pi,'theta^2'),));self.assertEqual(evaluate(straight,(m,)).forces,((0.,)*3,)*4)
        with self.assertRaises(ValueError):evaluate(straight,(replace(m,coefficients=((1,1.,'theta^2'),)),))
        for expression in ('__import__("os")','r.__class__','open(1)','[r]','rc+r','x+r','r; q=q'):
            with self.assertRaises(ValueError):ExpressionBonds(((0,1,1),),((1,1.,expression),))
        with self.assertRaises(ValueError):ExpressionBonds(((0,1,1),),((1,1.,'log(r)'),))
        allowed=ExpressionBonds(((0,1,1),),((1,0.,'log(r)'),),auto_offset=False)
        self.assertEqual(evaluate(system(),(allowed,)).energy,0.)
        shifted=replace(allowed,coefficients=((1,-1.,'log(r)'),))
        self.assertAlmostEqual(evaluate(system(),(shifted,)).energy,log(2),delta=1e-16)

    def test_quoted_source_coefficient_import_and_malformed_rows(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data'
            for m in models():
                write_data(path,m);kind,token,native=SCHEMAS[type(m)]
                parsed=read_lammps_data(path).typed_coefficients(kind,'lepton')
                self.assertEqual(replace(m,coefficients=parsed),m)
                text=path.read_text().replace(json.dumps(m.coefficients[0][-1]),'"unterminated')
                path.write_text(text)
                with self.assertRaises(ValueError):read_lammps_data(path).typed_coefficients(kind,'lepton')


@skipUnless(np is not None,'requires arrays extra')
class BondedExpressionRuns(TestCase):
    def test_all_geometries_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for m in models():
                for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_import_and_staged_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for m,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';write_data(data,m)
                kind,token,native=SCHEMAS[type(m)];params=dict(topology='system',lammps_coefficients='lepton')
                if kind!='Dihedrals':params['auto_offset']=False
                entries={native:params} if dictionary else [dict(params,style=native)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

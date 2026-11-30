"""Actual source cossq/ring geometry, all derivatives and molecular persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import permutations,product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CosineSquaredImpropers,RingImpropers,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec,validate_topology
from tests.test_improper_models import system as original_system

try:
    import numpy as np
except ImportError:
    np=None


def system():return replace(original_system(),types=(1,2,1,2,3))
def models():return (CosineSquaredImpropers(((0,1,2,3,1),),((1,.7,.4),)),RingImpropers(((0,1,2,3,1),),((1,.003,1.23),)))
STYLES={CosineSquaredImpropers:('cosine_squared_impropers','cossq'),RingImpropers:('ring_impropers','ring')}


def independent_energy(s,p):
    with localcontext() as context:
        context.prec=80;params={row[0]:row[1:] for row in p.coefficients};indices={pid:i for i,pid in enumerate(s.ids)};energy=Decimal(0)
        def unit(a,b):
            v=list(map(Decimal,s.displacement(a,b)));norm=sum(x*x for x in v).sqrt()
            return [x/norm for x in v]
        for *ids,label in p.impropers:
            i,j,k,l=(indices[pid] for pid in ids);strength,target=params[label]
            if isinstance(p,RingImpropers):
                arms=[unit(pid,j) for pid in (i,k,l)];c=sum(sum(x*y for x,y in zip(arms[a],arms[b])) for a,b in ((0,1),(0,2),(1,2)))
                d=-c-3*Decimal(cos(target));energy+=Decimal(strength)*d**6/6
            else:
                a,b=unit(j,i),unit(l,k);c=sum(x*y for x,y in zip(a,b));sine=max(Decimal(0),1-c*c).sqrt()
                value=c*Decimal(cos(target))+sine*Decimal(sin(target));energy+=Decimal(strength)*value*value/2
        return float(energy)


def write_data(path,p,s=None):
    s=system() if s is None else s
    lines=['Cosine improper input','',str(len(s.ids))+' atoms',str(max(s.types))+' atom types',str(len(p.impropers))+' impropers',str(max(row[0] for row in p.coefficients))+' improper types','']
    lines += [f'0 {length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines.append(' '.join(map(str,s.cell.tilts))+' xy xz yz')
    lines+=['','Masses','']+[f'{label} {next(m for m,t in zip(s.masses,s.types) if t==label):.17g}' for label in sorted(set(s.types))]
    lines+=['','Improper Coeffs # '+STYLES[type(p)][1],'']+[f'{label} {k:.17g} {theta*180/pi:.17g}' for label,k,theta in p.coefficients]
    lines+=['','Atoms # full','']+[' '.join(map(str,(i,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions),1)]
    lines+=['','Velocities','']+[' '.join(map(str,(i,*v))) for i,v in enumerate(s.velocities,1)]
    lines+=['','Impropers','']+[' '.join(map(str,(i,label,*(pid+1 for pid in ids)))) for i,(*ids,label) in enumerate(p.impropers,1)]
    Path(path).write_text('\n'.join(lines)+'\n')


class CosineImproperTests(TestCase):
    def test_independent_source_geometry_and_energy_oracles(self):
        s=system()
        for p in models():
            for target in (0.,.4,pi/2,1.23,pi,-.4):
                q=replace(p,coefficients=((1,p.coefficients[0][1],target),))
                self.assertAlmostEqual(evaluate(s,(q,)).energy,independent_energy(s,q),delta=2e-15)
        p=models()[0];positions=list(s.positions)
        for i in (2,3):positions[i]=tuple(v+shift for v,shift in zip(positions[i],(.3,-.2,.7)))
        self.assertAlmostEqual(evaluate(replace(s,positions=positions),(p,)).energy,evaluate(s,(p,)).energy,delta=4e-16)

    def test_cartesian_all_affine_derivatives_and_zero_isotropic_work(self):
        s=system();h=1e-6
        for p in models():
            a=evaluate(s,(p,),virial=True)
            self.assertAlmostEqual(sum(a.virial[:3]),0.,delta=2e-14)
            for i,axis in product(range(5),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-9)
            index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-9)

    def test_ring_center_permutations_and_cossq_pair_symmetries(self):
        s=system();cossq,ring=models();expected=evaluate(s,(ring,))
        for outer in permutations((0,2,3)):
            p=replace(ring,impropers=((outer[0],1,outer[1],outer[2],1),));actual=evaluate(s,(p,))
            self.assertAlmostEqual(actual.energy,expected.energy,delta=2e-15)
            for a,b in zip(actual.forces,expected.forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=4e-15)
        # Full reversal moves the central atom and can coexist with the original.
        other=replace(ring,impropers=((3,2,1,0,1),));both=replace(ring,impropers=(*ring.impropers,*other.impropers))
        self.assertAlmostEqual(evaluate(s,(both,)).energy,evaluate(s,(ring,other)).energy,delta=2e-15)
        for row in ((0,1,2,3,1),(3,2,1,0,1),(2,3,0,1,1),(1,0,3,2,1)):
            self.assertAlmostEqual(evaluate(s,(replace(cossq,impropers=(row,)),)).energy,evaluate(s,(cossq,)).energy,delta=2e-16)
        for p,row in ((ring,(2,1,0,3,1)),(cossq,(2,3,0,1,1))):
            with self.assertRaises(ValueError):replace(p,impropers=(*p.impropers,row))

    def test_collinear_stationary_limits_signed_coefficients_and_winding(self):
        s=replace(system(),positions=((1.,2.,2.),(2.,2.,2.),(3.,2.,2.),(4.,2.,2.),(5.,3.,2.)))
        for target in (0.,pi/2,pi):
            p=replace(models()[0],coefficients=((1,.7,target),));a=evaluate(s,(p,))
            self.assertEqual(a.forces,((0.,)*3,)*5)
            self.assertAlmostEqual(a.energy,.35 if target!=pi/2 else 0.,delta=1e-16)
        with self.assertRaises(ValueError):evaluate(s,(models()[0],))
        for p in models():
            state=system();a=evaluate(state,(p,));negative=replace(p,coefficients=((1,-p.coefficients[0][1],p.coefficients[0][2]),))
            self.assertEqual(evaluate(state,(negative,)).energy,-a.energy)
            x=list(state.positions);x[0]=(x[0][0]+state.cell.lengths[0],*x[0][1:])
            self.assertAlmostEqual(evaluate(replace(state,positions=x),(p,)).energy,a.energy,delta=2e-15)

    def test_source_import_serde_domains_and_typed_labels(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data'
            for p in models():
                write_data(path,p);rows=read_lammps_data(path).typed_coefficients('Impropers',STYLES[type(p)][1])
                for x,y in zip(rows[0],p.coefficients[0]):self.assertAlmostEqual(x,y,delta=3e-16)
                self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                validate_topology(replace(p,impropers=((0,1,2,3,19),),coefficients=((19,*p.coefficients[0][1:]),)),5)
                with self.assertRaises(ValueError):replace(p,impropers=((0,1,2,2,1),))
                s=system();x=list(s.positions);x[0]=x[1]
                with self.assertRaises(ValueError):evaluate(replace(s,positions=x),(p,))
                self.assertEqual(evaluate(replace(s,positions=x),(replace(p,coefficients=((1,0.,.4),)),)).energy,0.)


@skipUnless(np is not None,'requires arrays extra')
class CosineImproperRuns(TestCase):
    def test_baths_finite_particles_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for p in models():
                s=replace(system(),cell=Cell(system().cell.lengths))
                for geometry,control in product(({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imported_both_protocol_forms_and_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for p,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,p);style,source_style=STYLES[type(p)]
                params=dict(topology='system',lammps_coefficients=source_style);entries={style:params} if dictionary else [dict(params,style=style)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

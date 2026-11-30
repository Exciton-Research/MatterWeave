"""Complete COMB3 synthetic energies, conservative derivatives and continuation."""

from dataclasses import replace
from itertools import product
import json
from math import cos,exp,fsum,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import COMB3,Cell,State,evaluate
from matterweave.comb3_parameters import FIELDS
from matterweave.comb3_library import Library
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np=None


def records(**changes):
    base=dict.fromkeys(FIELDS,0.)
    base.update(powerm=1.,powern=1.,veps=.008,vsig=3.,vdwflag=2.,lami=2.,alfi=1.,
        QL=-4.,QU=4.,DL=.8,DU=-.8,qmin=-.3,qmax=.3,chi=.4,dj=4.,dk=.1,dl=.04,esm=1.,
        cmn1=.02,cmn2=.01,pcmn1=.3,pcmn2=.4,coulcut=6.,curl=.1,curl0=.05,curlcut1=.5,curlcut2=1.5,
        alpha1=1.,bigB1=.6,alpha2=2.,bigB2=.1,alpha3=3.,bigB3=.05,bigA=1.3,beta=.2,
        bigr=2.7,bigd=.2,pcos0=.3,pcos1=-.1,pcos2=.05,pcna=.02,pcnb=.01,pcnc=.1,pcnd=-.005,
        p6p0=.01,p6p1=.02,p6p2=.03,p6p3=.01,p6p6=.005,addrepr=1.8,addrep=.1,pcross=1.)
    result=[];labels=('X','Y','Z');groups={e:i for i,e in enumerate(labels,1)}
    for a,b,c in product(labels,repeat=3):
        p=dict(base,ielementgp=groups[a],jelementgp=groups[b],kelementgp=groups[c],
            chi={'X':.4,'Y':.9,'Z':.6}[a],esm={'X':1.,'Y':1.3,'Z':.9}[a],
            ang_flag=(2 if b=='Y' else 1) if a=='X' else 0,
            pcn_flag={'X':3,'Y':1,'Z':2}[b] if a=='X' else 0,
            rad_flag=3 if a==b=='X' else 1 if (a,b)==('X','Z') else 2 if (a,b)==('Z','X') else 0,
            tor_flag=1 if a==b=='X' else 0)
        p.update(changes);result.append((a,b,c,*tuple(p[name] for name in FIELDS)))
    return tuple(result)


def library(torsion_constant=None):
    rows=[(3.2,3.7,2.,3.,3.2,3.7),(.2,-.1,.03,0.,0.,0.,0.),(4.,3.,1.),(4.,4.,4.),(4.,4.,11.)]
    rows.extend((i,9.,.02*i,.01*i) for i in range(1,5));rows.append((2.,))
    rows.extend((i+1,.2+.05*c,.05,0.) for i,c in enumerate((-1.,0.,1.)))
    exponents=tuple(product(range(4),repeat=3))
    for name,families,origin,maximum in (('coord',4,0,4),('radical',3,1,11),('torsion',1,1,11)):
        coefficients=[]
        for f in range(1,families+1):
            if name=='coord':terms={(0,0,0):.01*f,(1,0,0):.002,(0,1,0):.003,(0,0,1):.001,(1,1,0):.0002}
            elif name=='radical':terms={(1,0,0):.001*f,(0,1,0):.001*f,(0,0,1):.0002,(0,0,0):-.0002}
            elif torsion_constant is not None:terms={(0,0,0):torsion_constant}
            else:terms={(0,0,0):-.004,(1,0,0):.001,(0,1,0):.001,(0,0,1):.0002}
            coefficients.append(tuple(terms.get(e,0.) for e in exponents))
            for x,y,z in product(range(5),range(5),range(origin,maximum+1)):
                v=0.;gradient=[0.,0.,0.];point=(x,y,z)
                for e,c in terms.items():
                    v+=c*x**e[0]*y**e[1]*z**e[2]
                    for a,p in enumerate(e):
                        if p:
                            powers=list(e);powers[a]-=1
                            gradient[a]+=c*p*point[0]**powers[0]*point[1]**powers[1]*point[2]**powers[2]
                rows.append((f,x,y,z,v,*gradient))
        for f in range(1,families+1):
            for x,y,z in product(range(4),range(4),range(origin,maximum)):
                rows.extend(((f,x,y,z),coefficients[f-1][:32],coefficients[f-1][32:]))
    return tuple(rows)


def model(**options):
    return COMB3(records(),((1,'X'),(2,'Y'),(3,'Z'),(4,None)),library(),coupling=.7,**options)


def torsion_model():
    changed=records(bigA=0.,bigB1=0.,bigB2=0.,bigB3=0.,vdwflag=0.,ang_flag=0.,pcn_flag=0.,rad_flag=0.,
        pcna=0.,pcnb=0.,pcnd=0.,pcos0=0.,pcos1=0.,pcos2=0.,p6p0=0.,p6p1=0.,p6p2=0.,p6p3=0.,p6p6=0.,
        cmn1=0.,cmn2=0.)
    rows=[]
    for row in changed:
        params=dict(zip(FIELDS,row[3:]))
        if row[:2]==('X','X'):params.update(bigB1=.8,alpha1=.7)
        rows.append((*row[:3],*(params[name] for name in FIELDS)))
    return COMB3(tuple(rows),((1,'X'),(2,'Y')),library(torsion_constant=.07),coupling=0.,equilibrate_charges=False)


def system():
    return State(range(4),(1.,2.,1.,3.),((1.,2.,3.),(2.4,2.2,3.1),(3.5,3.4,3.3),(2.4,3.5,2.2)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,.02,.01)),
        Cell((16.,17.,18.),(.4,-.3,.2)),types=(1,2,1,3),charges=(.1,-.2,.05,.05))


def write_model(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    coefficients=root/'params.comb3';lib=root/'lib.comb3'
    coefficients.write_text('# Complete synthetic COMB3 coefficients\n'+'\n'.join(
        ' '.join(row[:3])+' '+' '.join(format(v,'.17g') for v in row[3:]) for row in records())+'\n')
    lib.write_text('\n'.join(' '.join(format(v,'.17g') for v in row) for row in library())+'\n')
    return coefficients,lib


class COMB3Physics(TestCase):
    def test_independent_nonlinear_atomic_minimum_and_soft_bounds(self):
        r=records(bigA=0.,bigB1=0.,bigB2=0.,bigB3=0.,veps=0.,vdwflag=0.,pcna=0.,pcnb=0.,pcnd=0.,
            cmn1=0.,cmn2=0.,ang_flag=0.,pcn_flag=0.,rad_flag=0.,tor_flag=0.,
            p6p0=0.,p6p1=0.,p6p2=0.,p6p3=0.,p6p6=0.,dj=1.,dk=0.,dl=.25)
        altered=[]
        for row in r:
            values=dict(zip(FIELDS,row[3:]));values['chi']=0. if row[0]=='X' else .816
            altered.append((*row[:3],*(values[name] for name in FIELDS)))
        p=COMB3(tuple(altered),((1,'X'),(2,'Y')),coupling=0.,tolerance=1e-12)
        s=State((0,1),(1.,1.),((0.,)*3,(1.4,0.,0.)),((0.,)*3,)*2,types=(1,2))
        result=evaluate(s,[p]);self.assertAlmostEqual(result.charges[0],.2,delta=2e-13)
        self.assertAlmostEqual(result.energy,-.0824,delta=2e-15);self.assertEqual(result.forces,((0.,)*3,)*2)
        frozen=replace(p,equilibrate_charges=False)
        for charge in (-.6,.6):
            q=(charge,-charge);result=evaluate(replace(s,charges=q),[frozen])
            expected=sum(values[0]*v+v*v+.25*v**4+100*max(0.,abs(v)-.3)**4
                for v,values in zip(q,((0.,),(.816,))))
            self.assertAlmostEqual(result.energy,expected,delta=2e-15)

    def test_independent_four_body_torsion_and_terminal_rotation_force(self):
        p=torsion_model()
        for phi in (.2,.7,1.2,2.2):
            s=State(range(4),(1.,)*4,((0.,)*3,(1.4,0.,0.),(0.,1.1,0.),(1.4,1.2*cos(phi),1.2*sin(phi))),
                ((0.,)*3,)*4,types=(1,1,2,2))
            result=evaluate(s,[p]);amplitude=.8*exp(-.7*1.4)
            self.assertAlmostEqual(result.energy,-amplitude*(1+.14*sin(phi)**2),delta=3e-15)
            torque=1.2*(-sin(phi)*result.forces[3][1]+cos(phi)*result.forces[3][2])
            self.assertAlmostEqual(torque,4*.07*amplitude*sin(phi)*cos(phi),delta=3e-15)

    def test_fixed_relaxed_charge_cartesian_and_nine_affine_gradients(self):
        s=system();h=2e-6
        for relaxed,mode in ((False,'energy_shift'),(True,'energy_shift'),(True,'force_shift')):
            p=model(equilibrate_charges=relaxed,coulomb_mode=mode,field=(.01,-.02,.03))
            result=evaluate(s,[p],virial=True)
            for i,a in product(range(4),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(v) for v in s.positions];x[i][a]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/(2*h),delta=2e-8)
            work=result.virial+result.virial_lower
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies=[]
                for sign in (-1,1):
                    positions=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    energies.append(evaluate(replace(s,positions=positions,cell=None),[p]).energy)
                self.assertAlmostEqual(work[index],-(energies[1]-energies[0])/(2*h),delta=3e-8)
            frozen=replace(p,equilibrate_charges=False);gradient=frozen.charge_gradient(s,result.charges)
            for i in range(4):
                energies=[]
                for sign in (-1,1):
                    q=list(result.charges);q[i]+=sign*h
                    energies.append(evaluate(replace(s,charges=q),[frozen]).energy)
                self.assertAlmostEqual(gradient[i],(energies[1]-energies[0])/(2*h),delta=1e-8)
            if relaxed:self.assertLess(max(gradient)-min(gradient),2*p.tolerance)

    def test_dispersion_switch_library_values_and_polynomial_partials(self):
        from matterweave.comb3_energy import dispersion
        from matterweave.differentiation import Scalar,reverse,value
        p=model(equilibrate_charges=False);params=p._params['X','Y','Y']
        for r in (2.4,2.6,2.8,3.1,5.9):
            tape=[];leaf=Scalar(r,tape);energy=dispersion(params,leaf,6.);reverse(energy);h=1e-6
            difference=(dispersion(params,r+h,6.)-dispersion(params,r-h,6.))/(2*h)
            self.assertAlmostEqual(leaf.gradient,difference,delta=2e-9)
        lib=Library(library())
        for family in range(1,5):
            tape=[];x,y,z=(Scalar(v,tape) for v in (1.2,.7,2.1))
            energy=lib.cubic('coord',family,x,y,z);reverse(energy)
            self.assertAlmostEqual(value(energy),.01*family+.002*1.2+.003*.7+.001*2.1+.0002*1.2*.7,delta=1e-15)
            self.assertAlmostEqual(x.gradient,.002+.0002*.7,delta=1e-15)
            self.assertAlmostEqual(y.gradient,.003+.0002*1.2,delta=1e-15)
            self.assertAlmostEqual(z.gradient,.001,delta=1e-15)

    def test_finite_analytic_slater_and_core_limits_without_inverse_radius_cancellation(self):
        from matterweave.comb3_energy import electrostatic_kernels
        p=model(equilibrate_charges=False);a=p._params['X','X','X'];z=a.esm;rc=p._coulomb_cutoff
        edge,de=p._slater_edges[(z,z)];e=exp(-2*z*rc)
        shift=-e*(z+1/rc);ds=e*(2*z*z+2*z/rc+1/rc**2)
        expected=(5*z/8-2*p.alpha/sqrt(pi)-p._point_edge-edge+rc*de,
            3*z/8-shift+edge+rc*(ds-de))
        for r in (0.,1e-14,1e-10):
            pair,first,second=electrostatic_kernels(p,a,a,z,z,r)
            self.assertAlmostEqual(pair,expected[0],delta=2e-14)
            self.assertAlmostEqual(first,expected[1],delta=2e-14);self.assertEqual(first,second)

    def test_alias_null_permutations_fixed_sites_and_validation(self):
        s=system();p=model(equilibrate_charges=False)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        actual=evaluate(s,[p],virial=True);order=(3,1,0,2)
        reordered=replace(s,**{name:tuple(getattr(s,name)[i] for i in order) for name in
            ('ids','masses','positions','velocities','types','charges')})
        shuffled=evaluate(reordered,[p],virial=True)
        self.assertAlmostEqual(actual.energy,shuffled.energy,delta=2e-15)
        for i,row in zip(order,shuffled.forces):
            for a,b in zip(row,actual.forces[i]):self.assertAlmostEqual(a,b,delta=2e-14)
        aliased=replace(p,type_elements=p.type_elements+((5,'X'),))
        extra=State(s.ids+(8,),s.masses+(1.,),s.positions+(s.positions[0],),s.velocities+((0.,)*3,),s.cell,
            types=(5,2,1,3,4),charges=s.charges+(.7,))
        result=evaluate(extra,[aliased],virial=True)
        self.assertEqual(result.energy,actual.energy);self.assertEqual(result.forces[:4],actual.forces)
        selected=replace(p,equilibrate_charges=True,particles=(0,1),total_charge=.2)
        q=selected.equilibrate(s);self.assertEqual(q[2:],s.charges[2:]);self.assertAlmostEqual(fsum(q[:2]),.2,delta=1e-16)
        for change in (dict(library=()),dict(records=p.records[:-1]),dict(coulomb_mode='bad'),dict(max_iterations=0),
                dict(type_elements=((1,None),)),dict(records=p.records+(p.records[0],))):
            with self.assertRaises(ValueError):replace(p,**change)
        with self.assertRaisesRegex(ValueError,'overlap'):evaluate(replace(s,positions=(s.positions[0],)*4),[p])
        with self.assertRaises(ValueError):Library(library()[:-1])


@skipUnless(np is not None,'requires arrays extra')
class COMB3Runs(TestCase):
    def test_deleted_coefficient_and_library_files_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);coefficients,lib=write_model(root);source=root/'run.json'
            spec=dict(style='comb3',file=coefficients.name,type_elements=((1,'X'),(2,'Y'),(3,'Z'),(4,None)),coupling=.7)
            for potentials in ([spec],{'comb3':{k:v for k,v in spec.items() if k!='style'}}):
                source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,charges=s.charges,
                    masses=s.masses,types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=potentials,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source)
                self.assertIn(coefficients.resolve(),run.source_paths);self.assertIn(lib.resolve(),run.source_paths)
            coefficients.unlink();lib.unlink();source.unlink()
            frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
            actual=list(restart(path,steps=None,pressure=True));self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces','charges'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.extended_energy,b.extended_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_ensembles_dynamic_charges_schedule_and_reactive_polarization(self):
        from matterweave import (ChargeDynamics,ScheduledCharges,ReactivePolarization,InducedDipoles,DipoleCut,
            NoseHoover,IsotropicNPT,Langevin)
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell(system().cell.lengths));parent=model()
        polar=InducedDipoles(((1,.01),(2,.012),(3,.008)),DipoleCut(6.,
            ((1,0.,0.,0.),(2,0.,0.,0.),(3,0.,0.,0.)),dielectric=1/.7,include_charge_charge=False))
        joint=ReactivePolarization(parent,polar)
        q=joint.equilibrate(s);g=joint.charge_gradient(s,q)
        self.assertLess(max(g)-min(g),3e-9)
        for p in (parent,ChargeDynamics(parent,mass=.7),ScheduledCharges(parent,every=3),joint):
            for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                        potentials=[p],dt=.0001,steps=4,pressure=True,**geometry,**bath))
                    with TemporaryDirectory() as tmp:
                        path=Path(tmp)/'restart.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=2,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','charges','charge_velocities','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.extended_energy,b.extended_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

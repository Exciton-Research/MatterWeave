"""Conservative Slater-density Streitz-Mintmire charge electrostatics."""

from dataclasses import dataclass,replace
from decimal import Decimal,localcontext
from fractions import Fraction
from math import erf,erfc,exp,expm1,factorial,fsum,isfinite,log10,pi,sqrt
from pathlib import Path

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .qeq import ChargeEquilibration,ChargeSolution
from .pressure import _add_outer


_POLYNOMIAL = (Fraction(1),Fraction(11,16),Fraction(3,16),Fraction(1,48))
_EQUAL_SERIES = tuple(float(-sum((p*Fraction((-1)**(n-k),factorial(n-k))
    for k,p in enumerate(_POLYNOMIAL) if k <= n),Fraction(0))) for n in range(1,32))


def point_density(zeta,r):
    """Potential of a normalized Slater 1s density at a point."""
    x = 2.*zeta*r
    if x < .5:
        terms = [(-1.)**n*(1.-n)/factorial(n+1) for n in range(2,28)]
        value = zeta*(1.+fsum(c*x**n for n,c in enumerate(terms,2)))
        derivative = 2.*zeta*zeta*fsum(n*c*x**(n-1) for n,c in enumerate(terms,2))
        return value,derivative
    e = exp(-x)
    return -expm1(-x)/r-zeta*e,(expm1(-x)+x*e)/(r*r)+2.*zeta*zeta*e


def slater_integral(first,second,r):
    """Full positive density-density Coulomb integral and radial derivative.

    Close exponents and small separations use enough Decimal precision to
    avoid cancellation of inverse powers of the exponent difference/radius.
    """
    a,b = min(first,second),max(first,second)
    if a == b:
        x = 2.*a*r
        if x < .5:
            value = 2.*a*fsum(c*x**k for k,c in enumerate(_EQUAL_SERIES))
            derivative = 4.*a*a*fsum(k*c*x**(k-1) for k,c in enumerate(_EQUAL_SERIES) if k)
            return value,derivative
        e = exp(-x)
        polynomial = 1./r+a*(11./8.+3./4.*a*r+a*a*r*r/6.)
        return 1./r-e*polynomial,-1./(r*r)+e*(1./(r*r)+2.*a/r+a*a*(2.+7./6.*a*r+a*a*r*r/3.))
    if a*r > 400.:
        return 1./r,-1./(r*r)
    relative = (b-a)/b
    if relative < .05 or b*r < .5 or r == 0.:
        loss = -3.*log10(relative)+3.*max(0.,-log10(b)-log10(r)) if r else -3.*log10(relative)
        with localcontext() as context:
            context.prec = max(80,int(loss)+64)
            da,db,dr = map(Decimal.from_float,(float(a),float(b),float(r)))
            e1 = da*db**4/((da+db)**2*(da-db)**2)
            e2 = db*da**4/((da+db)**2*(db-da)**2)
            e3 = (3*da**2*db**4-db**6)/((da+db)**3*(da-db)**3)
            e4 = (3*db**2*da**4-da**6)/((da+db)**3*(db-da)**3)
            if not r:
                return float(2*(da*e3+db*e4)-e1-e2),0.
            ea,eb = (-2*da*dr).exp(),(-2*db*dr).exp()
            value = 1/dr-ea*(e1+e3/dr)-eb*(e2+e4/dr)
            derivative = -1/dr**2+ea*(2*da*(e1+e3/dr)+e3/dr**2)+eb*(2*db*(e2+e4/dr)+e4/dr**2)
            return float(value),float(derivative)
    difference,total = a-b,a+b
    e1 = a*b**4/(total**2*difference**2)
    e2 = b*a**4/(total**2*difference**2)
    e3 = (3.*a*a*b**4-b**6)/(total**3*difference**3)
    e4 = (3.*b*b*a**4-a**6)/(-total**3*difference**3)
    ea,eb = exp(-2.*a*r),exp(-2.*b*r)
    value = 1./r-ea*(e1+e3/r)-eb*(e2+e4/r)
    derivative = -1./(r*r)+ea*(2.*a*(e1+e3/r)+e3/(r*r))+eb*(2.*b*(e2+e4/r)+e4/(r*r))
    return value,derivative


def erf_over_r(alpha,r):
    x = alpha*r
    if x < .5:
        coefficients = [(-1.)**n/(factorial(n)*(2*n+1)) for n in range(24)]
        return (2.*alpha/sqrt(pi)*fsum(c*x**(2*n) for n,c in enumerate(coefficients)),
                2.*alpha*alpha/sqrt(pi)*fsum(2*n*c*x**(2*n-1) for n,c in enumerate(coefficients) if n))
    return erf(x)/r,(2.*alpha/sqrt(pi)*r*exp(-x*x)-erf(x))/(r*r)


def taper(r,cutoff,width):
    if not width or r <= cutoff-width:
        return 1.,0.
    if r >= cutoff:
        return 0.,0.
    x = (r-cutoff+width)/width
    return (1.-x)**3*(1.+3.*x+6.*x*x),-30.*x*x*(1.-x)**2/width


@dataclass(frozen=True)
class StreitzMintmire:
    """Wolf/DSF electrostatic part of the Streitz-Mintmire model.

    Rows: type,chi,eta,zeta,qcore. Default units are eV, Angstrom and e.
    Add a separately parameterized charge-independent EAM/material model.
    """

    coefficients: tuple
    cutoff: float = 12.
    alpha: float = .3
    summation: str = 'dsf'
    taper_width: float = 0.
    coupling: float = 14.399645
    total_charge: float = 0.
    tolerance: float = 1e-11
    max_iterations: int = 500
    particles: tuple = None
    equilibrate_charges: bool = True
    energy_scale: float = 1.
    equilibrates_charges = True
    uses_charges = True
    summations = ('wolf','dsf')

    def __post_init__(self):
        if self.summation not in self.summations:
            raise ValueError('Slater summation must be one of '+', '.join(self.summations))
        if type(self.equilibrate_charges) is not bool:
            raise ValueError('equilibrate_charges must be true or false')
        rows,labels = [],set()
        for row in self.coefficients:
            if len(row) != 5:
                raise ValueError('Streitz coefficients require type,chi,eta,zeta,qcore')
            label = particle_type(row[0])
            if label in labels:
                raise ValueError('Streitz coefficients repeat a particle type')
            labels.add(label)
            for k,x in enumerate(row[1:]):
                _number(x,'Streitz coefficient',positive=k in (1,2))
            rows.append((label,)+tuple(map(float,row[1:])))
        if not rows:
            raise ValueError('Streitz requires at least one coefficient row')
        object.__setattr__(self,'coefficients',tuple(rows))
        for name in ('cutoff','alpha','coupling','total_charge','tolerance','energy_scale','taper_width'):
            _number(getattr(self,name),name,positive=name in ('cutoff','coupling','tolerance','energy_scale'))
            object.__setattr__(self,name,float(getattr(self,name)))
        if self.alpha < 0. or not 0. <= self.taper_width <= self.cutoff:
            raise ValueError('Streitz damping must be nonnegative and taper width within cutoff')
        self_energy = .5*erfc(self.alpha*self.cutoff)/self.cutoff+self.alpha/sqrt(pi)
        object.__setattr__(self,'_self',self_energy)
        solver = ChargeEquilibration(tuple(row[:3] for row in rows),cutoff=self.cutoff,coupling=self.coupling,
            total_charge=self.total_charge,tolerance=self.tolerance,max_iterations=self.max_iterations,particles=self.particles)
        object.__setattr__(self,'particles',solver.particles)
        object.__setattr__(self,'_solver',solver)
        if any(row[2]-2.*self.coupling*self_energy <= 0. for row in rows):
            raise ValueError('Streitz shifted atomic hardness must be positive')
        cutoff_data = {}
        for a in {row[3] for row in rows}:
            for b in {row[3] for row in rows}:
                try:
                    cutoff_data[a,b] = slater_integral(a,b,self.cutoff)+point_density(a,self.cutoff)+point_density(b,self.cutoff)
                except (OverflowError,ArithmeticError) as exc:
                    raise ValueError('Streitz Coulomb coefficients exceed the finite range') from exc
        object.__setattr__(self,'_cutoff_data',cutoff_data)

    @classmethod
    def from_file(cls,path,*,type_elements=(),**options):
        elements = {}
        for raw in Path(path).read_text(encoding='ascii').splitlines():
            words = raw.split('#',1)[0].split()
            if not words:
                continue
            if len(words) != 6:
                raise ValueError('Streitz files need element,chi,eta,gamma,zeta,qcore')
            element = words[0].upper()
            values = tuple(float(x.replace('D','e').replace('d','e')) for x in words[1:])
            if element in elements or not all(map(isfinite,values)):
                raise ValueError('Streitz files need unique elements and finite coefficients')
            elements[element] = values[:2]+values[3:]
        mapping = tuple(type_elements) or tuple(enumerate(elements,1))
        rows = []
        for label,element in mapping:
            if not isinstance(element,str) or element.upper() not in elements:
                raise ValueError('Streitz type has no supplied element')
            rows.append((label,)+elements[element.upper()])
        return cls(tuple(rows),**options)

    def _radial(self,a,b,r):
        cutoff = self.cutoff
        j,dj = slater_integral(a,b,r)
        jc,djc,pac,dpac,pbc,dpbc = self._cutoff_data[a,b]
        pa,dpa = point_density(a,r)
        pb,dpb = point_density(b,r)
        first = (pa-j)-(pac-jc)-(r-cutoff)*(dpac-djc)
        second = (pb-j)-(pbc-jc)-(r-cutoff)*(dpbc-djc)
        dfirst,dsecond = dpa-dj-dpac+djc,dpb-dj-dpbc+djc
        ft,df = taper(r,cutoff,self.taper_width)
        ci_cut,dci_cut = jc-1./cutoff,djc+1./cutoff**2
        pc = erfc(self.alpha*cutoff)/cutoff
        dpc = -erfc(self.alpha*cutoff)/cutoff**2-2.*self.alpha/sqrt(pi)*exp(-(self.alpha*cutoff)**2)/cutoff
        if ft == 1.:
            smooth,dsmooth = erf_over_r(self.alpha,r)
            kernel = j-smooth-pc-ci_cut-(r-cutoff)*dci_cut
            dkernel = dj-dsmooth-dci_cut
        else:
            point = erfc(self.alpha*r)/r
            dpoint = -erfc(self.alpha*r)/r**2-2.*self.alpha/sqrt(pi)*exp(-(self.alpha*r)**2)/r
            ci,dci = j-1./r-ci_cut-(r-cutoff)*dci_cut,dj+1./r**2-dci_cut
            kernel,dkernel = point-pc+ci*ft,dpoint+dci*ft+ci*df
        if self.summation == 'dsf':
            kernel -= (r-cutoff)*dpc
            dkernel -= dpc
        return (kernel,dkernel,first*ft,dfirst*ft+first*df,second*ft,dsecond*ft+second*df)

    def _system(self,state):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            atomic = [lookup[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('Streitz is missing coefficients for a particle type') from exc
        active = set(state.ids if self.particles is None else self.particles)
        if not active.issubset(state.ids):
            raise ValueError('Streitz selected particles contain unknown IDs')
        indices = [i for i,pid in enumerate(state.ids) if pid in active]
        rows = [[chi,eta-2.*self.coupling*self._self] for chi,eta,_,_ in atomic]
        pairs,details = [],[]
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if squared == 0.:
                raise ValueError('Streitz shifted integrals do not allow overlapping centers')
            r = sqrt(squared)
            try:
                radial = tuple(self.coupling*x for x in self._radial(atomic[i][2],atomic[j][2],r))
            except (OverflowError,ArithmeticError) as exc:
                raise ValueError('Streitz Coulomb integral exceeds the finite range') from exc
            value,derivative,first,dfirst,second,dsecond = radial
            if not all(map(isfinite,radial)):
                raise ValueError('Streitz Coulomb integral exceeds the finite range')
            rows[i][0] += atomic[j][3]*first
            rows[j][0] += atomic[i][3]*second
            pairs.append((i,j,tuple(map(float,delta)),value,0.))
            details.append((r,derivative,atomic[j][3]*dfirst,atomic[i][3]*dsecond))
        return rows,indices,pairs,details

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('Streitz includes its complete charge energy; remove other charge-dependent models')

    def solve(self,state):
        if not self.equilibrate_charges:
            return ChargeSolution(tuple(state.charges),0,0.,0.)
        rows,indices,pairs,_ = self._system(state)
        return self._solver._solve(state,rows,indices,pairs)

    def equilibrate(self,state):
        return self.solve(state).charges

    def charge_gradient(self,state):
        rows,_,pairs,_ = self._system(state)
        q = state.charges
        gradient = [chi+eta*x for (chi,eta),x in zip(rows,q)]
        for i,j,_,value,_ in pairs:
            gradient[i] += value*q[j]
            gradient[j] += value*q[i]
        result = tuple(self.energy_scale*x for x in gradient)
        if not all(map(isfinite,result)):
            raise ValueError('Slater charge gradient exceeds the finite range')
        return result

    def evaluate_equilibrated(self,state,*,virial=False):
        rows,_,pairs,details = self._system(state)
        q = state.charges
        energy = [chi*v+.5*eta*v*v for (chi,eta),v in zip(rows,q)]
        forces = [[0.,0.,0.] for _ in q]
        tally = [0.]*6 if virial else None
        for (i,j,delta,weight,_),(r,derivative,first,second) in zip(pairs,details):
            energy.append(weight*q[i]*q[j])
            de = derivative*q[i]*q[j]+first*q[i]+second*q[j]
            if not r and abs(de) > 1e-12:
                raise ValueError('Streitz force is undefined at overlapping centers')
            factor = -self.energy_scale*de/r if r else 0.
            force = tuple(factor*d for d in delta)
            for k,value in enumerate(force):
                forces[i][k] += value
                forces[j][k] -= value
            if virial:
                _add_outer(tally,delta,force)
        total = self.energy_scale*fsum(energy)
        if not isfinite(total) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('Streitz energy or force exceeds the finite range')
        return Evaluation(total,tuple(map(tuple,forces)),tuple(tally) if virial else None,tuple(q))

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)


@dataclass(frozen=True)
class SlaterQEq(StreitzMintmire):
    """Complete conservative energy associated with fix qeq/slater's kernel.

    The reference charge fix and pair coul/streitz use different cutoff
    corrections. This class retains the charge-fix kernel explicitly;
    StreitzMintmire instead minimizes the reported pair energy.
    """

    alpha: float = .2
    summation: str = 'cut'
    summations = ('cut','wolf','dsf')

    def _radial(self,a,b,r):
        rc = self.cutoff
        j,dj = slater_integral(a,b,r)
        pa,dpa = point_density(a,r)
        pb,dpb = point_density(b,r)
        first,second = pa-j,pb-j
        dfirst,dsecond = dpa-dj,dpb-dj
        ft,df = taper(r,rc,self.taper_width)
        smooth,dsmooth = erf_over_r(self.alpha,r)
        if self.summation == 'cut':
            kernel,dkernel = (j-smooth)*ft,(dj-dsmooth)*ft+(j-smooth)*df
        else:
            pc = erfc(self.alpha*rc)/rc
            if self.summation == 'wolf':
                jc,_,pac,dpac,pbc,dpbc = self._cutoff_data[a,b]
                first -= pac-jc
                second -= pbc-jc
                ci_cut = jc-1./rc
                # The charge fix reuses each point-density cutoff slope
                # for its pair-density correction. Its full-list matvec
                # symmetrizes those two directional Hessian entries.
                slope = .5*(dpac+dpbc)+1./rc**2
                shift,dshift = ci_cut+(r-rc)*slope,slope
            else:
                shift,dshift = 0.,0.
            if ft == 1.:
                kernel,dkernel = j-smooth-pc-shift,dj-dsmooth-dshift
            else:
                point = erfc(self.alpha*r)/r
                dpoint = -erfc(self.alpha*r)/r**2-2.*self.alpha/sqrt(pi)*exp(-(self.alpha*r)**2)/r
                ci,dci = j-1./r-shift,dj+1./r**2-dshift
                kernel,dkernel = point-pc+ci*ft,dpoint+dci*ft+ci*df
            if self.summation == 'dsf':
                slope = -erfc(self.alpha*rc)/rc**2-2.*self.alpha/sqrt(pi)*exp(-(self.alpha*rc)**2)/rc
                kernel -= (r-rc)*slope
                dkernel -= slope
        return kernel,dkernel,first*ft,dfirst*ft+first*df,second*ft,dsecond*ft+second*df

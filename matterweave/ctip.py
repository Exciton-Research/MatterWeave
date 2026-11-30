"""Conservative CTIP electrostatics with soft charge-bound penalties."""

from dataclasses import dataclass,replace
from math import erf,exp,fsum,isfinite,pi,sqrt,factorial
from pathlib import Path

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .pressure import _add_outer
from .qeq import ChargeEquilibration,ChargeSolution,_dot,_project
from .streitz import erf_over_r


@dataclass(frozen=True)
class CTIPSolution(ChargeSolution):
    cycles: int = 0


def shielded_radial(gamma,alpha,r):
    radius = (r**3+gamma**-3)**(1./3.)
    value,first = erf_over_r(alpha,r)
    x = alpha*r
    if x < .5:
        second = 2.*alpha**3/sqrt(pi)*fsum(2*n*(2*n-1)*(-1.)**n*x**(2*n-2)/
            (factorial(n)*(2*n+1)) for n in range(1,24))
    else:
        second = 2.*erf(x)/r**3-4.*alpha/sqrt(pi)*exp(-x*x)/r**2-4.*alpha**3/sqrt(pi)*exp(-x*x)
    return (1./radius-value,-r*r/radius**4-first,
            -2.*r/radius**4+4.*r**4/radius**7-second)


def penalty(charge,low,high,omega):
    difference = charge-min(high,max(low,charge))
    return omega*difference*difference,2.*omega*difference


@dataclass(frozen=True)
class CTIP:
    """Complete CTIP charge energy, composable with a fitted EAM/FS model.

    Rows contain type,chi,eta,gamma,qmin,qmax,omega. Bounds are soft
    quadratic penalties, rather than hard clipping of charge values.
    """

    coefficients: tuple
    cutoff: float = 12.
    alpha: float = .3
    coupling: float = 14.399645
    total_charge: float = 0.
    tolerance: float = 1e-11
    max_iterations: int = 1000
    max_cycles: int = 50
    particles: tuple = None
    equilibrate_charges: bool = True
    energy_scale: float = 1.
    equilibrates_charges = True
    uses_charges = True

    def __post_init__(self):
        if type(self.equilibrate_charges) is not bool:
            raise ValueError('equilibrate_charges must be true or false')
        rows,labels = [],set()
        for row in self.coefficients:
            if len(row) != 7:
                raise ValueError('CTIP coefficients require type,chi,eta,gamma,qmin,qmax,omega')
            label = particle_type(row[0])
            if label in labels:
                raise ValueError('CTIP coefficients repeat a particle type')
            labels.add(label)
            for k,x in enumerate(row[1:]):
                _number(x,'CTIP coefficient',positive=k in (1,2))
            if row[4] > row[5] or row[6] < 0.:
                raise ValueError('CTIP requires ordered charge bounds and nonnegative penalties')
            rows.append((label,)+tuple(map(float,row[1:])))
        if not rows:
            raise ValueError('CTIP requires at least one coefficient row')
        object.__setattr__(self,'coefficients',tuple(rows))
        for name in ('cutoff','alpha','coupling','total_charge','tolerance','energy_scale'):
            _number(getattr(self,name),name,positive=name not in ('alpha','total_charge'))
            object.__setattr__(self,name,float(getattr(self,name)))
        if self.alpha < 0.:
            raise ValueError('CTIP damping must be nonnegative')
        if type(self.max_cycles) is not int or self.max_cycles < 1:
            raise ValueError('CTIP max_cycles must be a positive integer')
        solver = ChargeEquilibration(tuple(row[:3] for row in rows),cutoff=self.cutoff,coupling=self.coupling,
            total_charge=self.total_charge,tolerance=self.tolerance/4.,max_iterations=self.max_iterations,particles=self.particles)
        object.__setattr__(self,'particles',solver.particles)
        object.__setattr__(self,'_solver',solver)
        cutoff_data,hardness = {},{}
        for first in rows:
            for second in rows:
                gamma = sqrt(first[3]*second[3])
                try:
                    cutoff_data[first[0],second[0]] = shielded_radial(gamma,self.alpha,self.cutoff)
                except ArithmeticError as exc:
                    raise ValueError('CTIP coefficients exceed the supported finite range') from exc
            g,dg,ddg = cutoff_data[first[0],first[0]]
            e_shift = g-self.cutoff*dg+.5*self.cutoff**2*ddg
            hardness[first[0]] = first[2]-self.coupling*(e_shift+2.*self.alpha/sqrt(pi))
            if not isfinite(hardness[first[0]]) or hardness[first[0]] <= 0.:
                raise ValueError('CTIP self-corrected atomic hardness must be positive')
        object.__setattr__(self,'_cutoff_data',cutoff_data)
        object.__setattr__(self,'_hardness',hardness)

    @classmethod
    def from_file(cls,path,*,type_elements=(),**options):
        elements = {}
        for raw in Path(path).read_text(encoding='ascii').splitlines():
            words = raw.split('#',1)[0].split()
            if not words:
                continue
            if len(words) != 9:
                raise ValueError('CTIP files need element,chi,eta,gamma,zeta,qcore,qmin,qmax,omega')
            values = tuple(float(x.replace('D','e').replace('d','e')) for x in words[1:])
            element = words[0].upper()
            if element in elements or not all(map(isfinite,values)):
                raise ValueError('CTIP files require distinct elements and finite values')
            elements[element] = values[:3]+values[5:]
        mapping = tuple(type_elements) or tuple(enumerate(elements,1))
        rows = []
        for label,element in mapping:
            if not isinstance(element,str) or element.upper() not in elements:
                raise ValueError('CTIP particle type has no supplied element')
            rows.append((label,)+elements[element.upper()])
        return cls(tuple(rows),**options)

    def _system(self,state):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            atomic = [lookup[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('CTIP is missing coefficients for a particle type') from exc
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('CTIP selected particles contain unknown IDs')
        indices = [i for i,pid in enumerate(state.ids) if pid in selected]
        rows = [(a[0],self._hardness[t]) for a,t in zip(atomic,state.types)]
        pairs = []
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if squared == 0.:
                raise ValueError('CTIP shifted integrals do not allow overlapping centers')
            r = sqrt(squared)
            try:
                value,derivative,_ = shielded_radial(sqrt(atomic[i][2]*atomic[j][2]),self.alpha,r)
            except ArithmeticError as exc:
                raise ValueError('CTIP radial integral exceeds the finite range') from exc
            g,dg,ddg = self._cutoff_data[state.types[i],state.types[j]]
            dr = r-self.cutoff
            value = self.coupling*(value-g-dr*dg-.5*dr*dr*ddg)
            derivative = self.coupling*(derivative-dg-dr*ddg)
            if not isfinite(value) or not isfinite(derivative):
                raise ValueError('CTIP radial integral exceeds the finite range')
            pairs.append((i,j,tuple(map(float,delta)),value,-derivative/r))
        return atomic,rows,indices,pairs

    def solve(self,state):
        if not self.equilibrate_charges:
            return CTIPSolution(tuple(state.charges),0,0.,0.,0)
        atomic,rows,indices,pairs = self._system(state)
        self._solver._check_stability(rows,indices,pairs)
        def product(q):
            result = [row[1]*x for row,x in zip(rows,q)]
            for i,j,_,value,_ in pairs:
                result[i] += value*q[j]
                result[j] += value*q[i]
            return result
        def measure(q):
            base = [row[0]+x for row,x in zip(rows,product(q))]
            gradient = [base[i]+penalty(q[i],*atomic[i][3:])[1] for i in indices]
            residual = max(map(abs,_project(gradient)))
            if not isfinite(residual) or not all(map(isfinite,gradient)):
                raise ValueError('CTIP charge response exceeds the finite range')
            return base,gradient,residual
        q = list(state.charges)
        charge_error = fsum(q[i] for i in indices)-self.total_charge
        base,gradient,residual = measure(q)
        if abs(charge_error) <= 8e-15*max(1.,abs(self.total_charge),fsum(abs(q[i]) for i in indices)) and residual <= self.tolerance:
            return CTIPSolution(tuple(q),0,residual,fsum(gradient)/len(indices),0)
        for i in indices:
            q[i] -= charge_error/len(indices)
        q[indices[-1]] += self.total_charge-fsum(q[i] for i in indices)
        iterations = 0
        for cycle in range(self.max_cycles+1):
            base,gradient,residual = measure(q)
            if residual <= self.tolerance:
                return CTIPSolution(tuple(q),iterations,residual,fsum(gradient)/len(indices),cycle)
            if cycle == self.max_cycles:
                break
            surrogate = []
            for (chi,eta),a,charge in zip(rows,atomic,q):
                low,high,omega = a[3:]
                if charge < low or charge > high:
                    surrogate.append((chi-2.*omega*(low if charge < low else high),eta+2.*omega))
                else:
                    surrogate.append((chi,eta))
            solution = self._solver._solve(replace(state,charges=q),surrogate,indices,pairs)
            iterations += solution.iterations
            direction = [a-b for a,b in zip(solution.charges,q)]
            slope,curvature = _dot(base,direction),_dot(direction,product(direction))
            def line(alpha):
                return slope+alpha*curvature+fsum(penalty(q[i]+alpha*direction[i],*atomic[i][3:])[1]*direction[i] for i in indices)
            if line(0.) >= 0.:
                raise ValueError('CTIP charge solver could not reduce the residual')
            alpha = 1.
            if line(alpha) > 0.:
                low,high = 0.,1.
                for _ in range(60):
                    middle = .5*(low+high)
                    if line(middle) < 0.:
                        low = middle
                    else:
                        high = middle
                alpha = .5*(low+high)
            q = [charge+alpha*d for charge,d in zip(q,direction)]
            q[indices[-1]] += self.total_charge-fsum(q[i] for i in indices)
        raise ValueError(f'CTIP did not converge in {self.max_cycles} charge cycles (residual {residual:.6g})')

    def equilibrate(self,state):
        return self.solve(state).charges

    def charge_gradient(self,state):
        atomic,rows,_,pairs = self._system(state)
        q = state.charges
        gradient = [chi+eta*x+penalty(x,*a[3:])[1] for (chi,eta),a,x in zip(rows,atomic,q)]
        for i,j,_,value,_ in pairs:
            gradient[i] += value*q[j]
            gradient[j] += value*q[i]
        result = tuple(self.energy_scale*x for x in gradient)
        if not all(map(isfinite,result)):
            raise ValueError('CTIP charge gradient exceeds the finite range')
        return result

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('CTIP includes its complete charge energy; remove other charge-dependent models')

    def evaluate_equilibrated(self,state,*,virial=False):
        atomic,rows,_,pairs = self._system(state)
        q = state.charges
        energy = [chi*x+.5*eta*x*x+penalty(x,*a[3:])[0] for (chi,eta),a,x in zip(rows,atomic,q)]
        forces = [[0.,0.,0.] for _ in q]
        tally = [0.]*6 if virial else None
        for i,j,delta,value,factor in pairs:
            charge = q[i]*q[j]
            energy.append(charge*value)
            force = tuple(self.energy_scale*charge*factor*d for d in delta)
            for k,f in enumerate(force):
                forces[i][k] += f
                forces[j][k] -= f
            if virial:
                _add_outer(tally,delta,force)
        total = self.energy_scale*fsum(energy)
        if not isfinite(total) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('CTIP energy or force exceeds the finite range')
        return Evaluation(total,tuple(map(tuple,forces)),tuple(tally) if virial else None,tuple(q))

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

"""Variational Gaussian-overlap QTPIE and relative-potential QEq."""

from dataclasses import dataclass,replace
from math import exp,fsum,isfinite,log,sqrt
from pathlib import Path

from .core import Evaluation,particle_type,vector
from .interactions import _number
from .neighbors import neighbor_pairs
from .pressure import _add_outer
from .qeq import ChargeEquilibration


BOHR_EXPONENT = 3.571064831


def read_gaussian_exponents(path):
    rows = []
    for raw in Path(path).read_text(encoding='ascii').splitlines():
        words = raw.split('#',1)[0].split('!',1)[0].split()
        if not words:
            continue
        if len(words) != 2:
            raise ValueError('Gaussian exponent files need type and exponent records')
        label = particle_type(int(words[0]))
        exponent = float(words[1].replace('D','e').replace('d','e'))
        _number(exponent,'Gaussian exponent',positive=True)
        rows.append((label,exponent))
    return tuple(rows)


class OverlapElectronegativity:
    """Effective chi and its complete Cartesian/cell derivative.

    Rows are None for excluded sites, or chi,eta,gamma,alpha in Bohr^-2.
    The common overlap cutoff retains the reference 1e-10 convention.
    """

    def __init__(self,state,rows,cutoff,relative,field,scale):
        self.state,self.rows = state,rows
        self.relative,self.field,self.scale = relative,field,scale
        self.denominator = [1.]*len(rows)
        numerator = [[] for _ in rows]
        self.pairs = []
        for i,j,delta,squared in neighbor_pairs(state,cutoff):
            if rows[i] is None or rows[j] is None:
                continue
            a,b = rows[i][3]*BOHR_EXPONENT,rows[j][3]*BOHR_EXPONENT
            # Ratios avoid overflow in a*b for valid, large exponents.
            low,high = min(a,b),max(a,b)
            ratio = low/high
            exponent = low/(1.+ratio)
            prefactor = (4.*ratio/(1.+ratio)**2)**.75
            weight = prefactor*exp(-exponent*squared)
            difference = (0. if relative else rows[i][0]-rows[j][0])-scale*fsum(e*d for e,d in zip(field,delta))
            if not isfinite(difference):
                raise ValueError('overlap electronegativity exceeds the finite range')
            numerator[i].append(weight*difference)
            numerator[j].append(-weight*difference)
            self.denominator[i] += weight
            self.denominator[j] += weight
            self.pairs.append((i,j,tuple(map(float,delta)),weight,exponent,difference))
        self.average = [fsum(v)/d for v,d in zip(numerator,self.denominator)]
        self.effective = tuple((a+(row[0] if relative else 0.)) if row is not None else 0.
                               for a,row in zip(self.average,rows))
        if not all(map(isfinite,self.effective)):
            raise ValueError('overlap electronegativity exceeds the finite range')

    def contribution(self,charges,*,correction=False,virial=False,energy_scale=1.):
        energy = energy_scale*fsum(q*(chi-(row[0] if correction else 0.))
            for q,chi,row in zip(charges,self.effective,self.rows) if row is not None)
        forces = [[0.,0.,0.] for _ in self.rows]
        tally,lower = ([0.]*6,[0.]*3) if virial else (None,None)
        for i,j,delta,weight,exponent,difference in self.pairs:
            first,second = charges[i]/self.denominator[i],charges[j]/self.denominator[j]
            ds = first*(difference-self.average[i])+second*(-difference-self.average[j])
            dd = weight*(first-second)
            force = tuple(energy_scale*(2.*exponent*weight*ds*d+self.scale*dd*e)
                          for d,e in zip(delta,self.field))
            for k,f in enumerate(force):
                forces[i][k] += f
                forces[j][k] -= f
            if virial:
                _add_outer(tally,delta,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*force[b]
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('overlap energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),tuple(tally) if virial else None,
                          charges=tuple(charges),virial_lower=tuple(lower) if virial else None)


@dataclass(frozen=True)
class QTPIE:
    """Complete shielded charge energy with Gaussian-overlap effective chi.

    Rows contain type,chi,eta,gamma,alpha. Alpha uses Bohr^-2; eta is
    already doubled from a ReaxFF force field. Field uses eV/(e Angstrom).
    """

    coefficients: tuple
    cutoff: float = 10.
    coupling: float = 14.4
    total_charge: float = 0.
    tolerance: float = 1e-11
    max_iterations: int = 500
    field: tuple = (0.,0.,0.)
    field_scale: float = 1.
    energy_scale: float = 1.
    equilibrates_charges = True
    uses_charges = True
    relative = False

    def __post_init__(self):
        rows,labels = [],set()
        for row in self.coefficients:
            if len(row) != 5:
                raise ValueError('overlap coefficients require type,chi,eta,gamma,alpha')
            label = particle_type(row[0])
            if label in labels:
                raise ValueError('overlap coefficients repeat a particle type')
            labels.add(label)
            for i,x in enumerate(row[1:]):
                _number(x,'overlap coefficient',positive=i > 0)
            alpha = float(row[4])*BOHR_EXPONENT
            if not isfinite(alpha) or not alpha or not isfinite(20.*log(10.)/alpha):
                raise ValueError('Gaussian exponent exceeds the supported finite range')
            rows.append((label,)+tuple(map(float,row[1:])))
        if not rows:
            raise ValueError('overlap charge models need at least one particle type')
        object.__setattr__(self,'coefficients',tuple(rows))
        object.__setattr__(self,'field',tuple(map(float,vector(self.field))))
        for name in ('field_scale','energy_scale'):
            _number(getattr(self,name),name,positive=name == 'energy_scale')
            object.__setattr__(self,name,float(getattr(self,name)))
        for name in ('cutoff','coupling','total_charge','tolerance'):
            _number(getattr(self,name),name,positive=name != 'total_charge')
            object.__setattr__(self,name,float(getattr(self,name)))
        solver = ChargeEquilibration(tuple(row[:4] for row in rows),cutoff=self.cutoff,
            method='shielded',coupling=self.coupling,total_charge=self.total_charge,
            tolerance=self.tolerance,max_iterations=self.max_iterations)
        object.__setattr__(self,'_solver',solver)
        object.__setattr__(self,'overlap_cutoff',sqrt(20.*log(10.)/min(row[4]*BOHR_EXPONENT for row in rows)))

    @classmethod
    def from_files(cls,parameter_file,gaussian_file,**options):
        params = ChargeEquilibration.from_file(parameter_file,method='shielded').coefficients
        exponents = read_gaussian_exponents(gaussian_file)
        lookup = dict(exponents)
        if len(lookup) != len(exponents) or set(lookup) != {row[0] for row in params}:
            raise ValueError('Gaussian exponents must match each coefficient type exactly once')
        return cls(tuple(row+(lookup[row[0]],) for row in params),**options)

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('overlap charge models include their complete charge energy; remove other charge-dependent models')

    def _system(self,state):
        rows,indices,pairs = self._solver._system(state)
        lookup = {row[0]:row[1:] for row in self.coefficients}
        overlap = OverlapElectronegativity(state,[lookup[t] for t in state.types],self.overlap_cutoff,
                                           self.relative,self.field,self.field_scale)
        effective = [(chi,)+tuple(row[1:]) for chi,row in zip(overlap.effective,rows)]
        return effective,indices,pairs,overlap

    def solve(self,state):
        rows,indices,pairs,_ = self._system(state)
        return self._solver._solve(state,rows,indices,pairs)

    def equilibrate(self,state):
        return self.solve(state).charges

    def effective_electronegativities(self,state):
        return self._system(state)[3].effective

    def charge_gradient(self,state):
        rows,_,pairs,_ = self._system(state)
        q = state.charges
        gradient = [row[0]+row[1]*x for row,x in zip(rows,q)]
        for i,j,_,value,_ in pairs:
            gradient[i] += value*q[j]
            gradient[j] += value*q[i]
        result = tuple(self.energy_scale*x for x in gradient)
        if not all(map(isfinite,result)):
            raise ValueError('overlap charge gradient exceeds the finite range')
        return result

    def evaluate_equilibrated(self,state,*,virial=False):
        rows,_,pairs,overlap = self._system(state)
        result = overlap.contribution(state.charges,virial=virial,energy_scale=self.energy_scale)
        energies = [result.energy]+[.5*self.energy_scale*row[1]*q*q for row,q in zip(rows,state.charges)]
        forces = [list(row) for row in result.forces]
        tally = list(result.virial) if virial else None
        lower = list(result.virial_lower) if virial else None
        for i,j,delta,weight,factor in pairs:
            charge = state.charges[i]*state.charges[j]*self.energy_scale
            energies.append(charge*weight)
            force = tuple(charge*factor*d for d in delta)
            for k,v in enumerate(force):
                forces[i][k] += v
                forces[j][k] -= v
            if virial:
                _add_outer(tally,delta,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*force[b]
        energy = fsum(energies)
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('overlap charge energy or force exceeds the finite range')
        return replace(result,energy=energy,forces=tuple(map(tuple,forces)),
                       virial=tuple(tally) if virial else None,virial_lower=tuple(lower) if virial else None)

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)


@dataclass(frozen=True)
class RelativeQEq(QTPIE):
    """QEq with overlap-weighted relative external electric potentials."""

    relative = True

"""Variational charge equilibration against complete Ewald/PPPM energies."""

from dataclasses import dataclass,field,replace
from math import fsum,isfinite,sqrt

from .charge_response import ChargeResponse,DipoleChargeResponse
from .dipole_ewald import DipoleEwald
from .dipole_mesh import DipolePPPM
from .electrostatics import Ewald,_ewald_geometry,_ewald_state
from .mesh import PPPM
from .periodic_images import PeriodicImages
from .qeq import ChargeEquilibration,ChargeSolution,_dot,_project
from .special_bonds import SpecialBonds


@dataclass(frozen=True)
class LongRangeQEq:
    """Atomic chi/eta self energy plus one self-consistent charge solver.

    Coefficients are type,chi,eta. Active particle IDs share total_charge;
    other charges stay fixed. Electrostatics may be Ewald or analytic PPPM,
    with optional all-image sums, molecular exclusions or charge slabs.
    """

    coefficients: tuple
    electrostatics: object = field(default_factory=Ewald)
    total_charge: float = 0.
    tolerance: float = 1e-10
    max_iterations: int = 200
    particles: tuple = None
    special_bonds: SpecialBonds = None
    _cache: object = field(default=None,init=False,repr=False,compare=False)
    _phase_cache: object = field(default=None,init=False,repr=False,compare=False)
    equilibrates_charges = True
    uses_charges = True

    def __post_init__(self):
        checked = ChargeEquilibration(self.coefficients,total_charge=self.total_charge,
            tolerance=self.tolerance,max_iterations=self.max_iterations,particles=self.particles,
            special_bonds=self.special_bonds)
        object.__setattr__(self,'coefficients',checked.coefficients)
        object.__setattr__(self,'particles',checked.particles)
        kernel = self.electrostatics.pair if type(self.electrostatics) is PeriodicImages else self.electrostatics
        if type(kernel) not in (Ewald,PPPM,DipoleEwald,DipolePPPM):
            raise ValueError('long-range QEq requires charge or dipolar Ewald/PPPM electrostatics')
        if type(kernel) in (PPPM,DipolePPPM) and kernel.differentiation != 'analytic':
            raise ValueError('long-range QEq requires analytic mesh forces')
        if self.special_bonds is not None:
            if kernel.special_bonds is not None:
                raise ValueError('choose QEq or electrostatic special_bonds, not both')
            # Keep the original nested specification intact for round trips;
            # apply inherited weights only to the model used at evaluation.

    def _kernel(self):
        model = self.electrostatics
        if self.special_bonds is None:
            return model
        if type(model) is PeriodicImages:
            return replace(model,pair=replace(model.pair,special_bonds=self.special_bonds))
        return replace(model,special_bonds=self.special_bonds)

    @property
    def cutoff(self):
        model = self.electrostatics
        return (model.pair if type(model) is PeriodicImages else model).cutoff

    validate_companions = ChargeEquilibration.validate_companions

    @classmethod
    def from_file(cls,path,*,type_count=None,**params):
        checked = ChargeEquilibration.from_file(path,type_count=type_count)
        return cls(checked.coefficients,**params)

    def _system(self,state):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            rows = tuple(lookup[t] for t in state.types)
        except KeyError as exc:
            raise ValueError('long-range QEq is missing a particle type') from exc
        active = set(state.ids if self.particles is None else self.particles)
        if not active.issubset(state.ids):
            raise ValueError('long-range QEq contains unknown particle IDs')
        indices = tuple(i for i,pid in enumerate(state.ids) if pid in active)
        kernel = self._kernel()
        inner = kernel.pair if type(kernel) is PeriodicImages else kernel
        feasible = list(state.charges)
        shift = (fsum(feasible[i] for i in indices)-self.total_charge)/len(indices)
        for i in indices:
            feasible[i] -= shift
        feasible[indices[-1]] += self.total_charge-fsum(feasible[i] for i in indices)
        _ewald_state(_ewald_geometry(replace(state,charges=feasible),inner.slab_factor),inner.neutralizing_background)
        polar = type(inner) in (DipoleEwald,DipolePPPM)
        key = (state.ids,state.types,state.positions,state.cell)+((state.quaternions,state.semiaxes) if polar else ())
        cached = self._cache
        if cached is None or cached[0] != key:
            response = DipoleChargeResponse(state,kernel) if polar else ChargeResponse(state,kernel)
            # Check the complete constrained Hessian for small systems,
            # including zero-residual saddles. Larger solves check each
            # encountered curvature without a full spectral certificate.
            if 1 < len(indices) <= 64:
                last = indices[-1]
                matrix = []
                for j in indices[:-1]:
                    d = [0.]*len(state.ids)
                    d[j],d[last] = 1.,-1.
                    h = response(d)
                    h[j] += rows[j][1]
                    h[last] -= rows[last][1]
                    matrix.append([h[i]-h[last] for i in indices[:-1]])
                lower = [[0.]*len(matrix) for _ in matrix]
                for i in range(len(matrix)):
                    for j in range(i+1):
                        value = matrix[j][i]-fsum(lower[i][k]*lower[j][k] for k in range(j))
                        if i == j:
                            if not isfinite(value) or value <= 0:
                                raise ValueError('long-range QEq has no stable charge minimum')
                            lower[i][j] = sqrt(value)
                        else:
                            lower[i][j] = value/lower[j][j]
            cached = key,response
            object.__setattr__(self,'_cache',cached)
        return rows,indices,cached[1]

    def solve(self,state):
        rows,indices,response = self._system(state)
        def measure(q):
            phi = response(q)
            g = [rows[i][0]+rows[i][1]*q[i]+phi[i] for i in indices]
            if response.linear is not None:
                g = [v+response.linear[i] for i,v in zip(indices,g)]
            residual = max(map(abs,_project(g)))
            if not isfinite(residual) or not all(map(isfinite,q)):
                raise ValueError('long-range QEq charges exceed the finite range')
            return g,residual
        q = list(state.charges)
        g,residual = measure(q)
        charge_error = fsum(q[i] for i in indices)-self.total_charge
        exact = 8e-15*max(1.,abs(self.total_charge),fsum(abs(q[i]) for i in indices))
        if abs(charge_error) <= exact and residual <= self.tolerance:
            return ChargeSolution(tuple(q),0,residual,fsum(g)/len(g))
        for i in indices:
            q[i] -= charge_error/len(indices)
        q[indices[-1]] += self.total_charge-fsum(q[i] for i in indices)
        g,residual = measure(q)
        previous,direction = None,None
        for iteration in range(self.max_iterations+1):
            if residual <= self.tolerance:
                return ChargeSolution(tuple(q),iteration,residual,fsum(g)/len(g))
            if iteration == self.max_iterations:
                break
            projected = _project(g)
            z = _project([v/rows[i][1] for i,v in zip(indices,projected)])
            rho = _dot(projected,z)
            direction = [-v for v in z] if previous is None else _project(
                [-v+rho/previous*d for v,d in zip(z,direction)])
            full = [0.]*len(q)
            for i,d in zip(indices,direction):
                full[i] = d
            hd = response(full)
            curvature = _dot(direction,[hd[i]+rows[i][1]*full[i] for i in indices])
            if not isfinite(curvature) or curvature <= 0 or not isfinite(rho) or rho <= 0:
                raise ValueError('long-range QEq has no stable charge minimum')
            scale = -_dot(g,direction)/curvature
            for i,d in zip(indices,direction):
                q[i] += scale*d
            q[indices[-1]] += self.total_charge-fsum(q[i] for i in indices)
            g,residual = measure(q)
            previous = rho
        raise ValueError(f'long-range QEq did not converge in {self.max_iterations} iterations (residual {residual:.6g})')

    def equilibrate(self,state):
        return self.solve(state).charges

    def charge_gradient(self,state):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            rows = tuple(lookup[t] for t in state.types)
        except KeyError as exc:
            raise ValueError('long-range QEq is missing a particle type') from exc
        kernel = self._kernel()
        inner = kernel.pair if type(kernel) is PeriodicImages else kernel
        _ewald_state(_ewald_geometry(state,inner.slab_factor),inner.neutralizing_background)
        polar = type(inner) in (DipoleEwald,DipolePPPM)
        key = (state.ids,state.types,state.positions,state.cell)+((state.quaternions,state.semiaxes) if polar else ())
        cached = self._phase_cache
        if cached is None or cached[0] != key:
            # Keep this cache separate from the equilibrium solver: a
            # physical finite-inertia phase need not certify a minimum,
            # and must not bypass the solver's later stability check.
            response = DipoleChargeResponse(state,kernel) if polar else ChargeResponse(state,kernel)
            cached = key,response
            object.__setattr__(self,'_phase_cache',cached)
        response = cached[1]
        values = response(state.charges)
        result = tuple(chi+eta*q+v+(response.linear[i] if response.linear is not None else 0.)
            for i,((chi,eta),q,v) in enumerate(zip(rows,state.charges,values)))
        if not all(map(isfinite,result)):
            raise ValueError('long-range charge gradient exceeds the finite range')
        return result

    def evaluate_equilibrated(self,state,*,virial=False):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        atomic = fsum(lookup[t][0]*q+.5*lookup[t][1]*q*q for t,q in zip(state.types,state.charges))
        kernel = self._kernel()
        result = kernel.evaluate_with_virial(state) if virial else kernel.evaluate(state)
        return replace(result,energy=result.energy+atomic,charges=state.charges)

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

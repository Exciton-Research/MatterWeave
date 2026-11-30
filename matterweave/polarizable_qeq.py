"""Joint constrained charge equilibration and mutual induced dipoles."""

from dataclasses import dataclass,field,replace
from math import fsum,isfinite,sqrt

from .core import particle_type
from .dipoles import _dot
from .dipoles import DipoleCut
from .dipole_shifted import DipoleShiftedForce,_switches
from .induced_dipoles import InducedDipoles,_state
from .interactions import _number
from .neighbors import neighbor_pairs
from .periodic_images import PeriodicImages,_ImageState
from .qeq import ChargeEquilibration,ChargeSolution,_project
from .special_bonds import _pair_weight


def _charge_potential(state,polarization):
    moments = polarization.solve(state).total_space
    model,view = polarization.electrostatics,state
    if type(model) is PeriodicImages:
        view = _ImageState(state,model.max_images,model.image_special_bonds)
        model = model.pair
    if type(model) not in (DipoleCut,DipoleShiftedForce):
        potential = polarization._longrange_cache[1].potentials(state.charges,moments)
        return [phi-_dot(x,polarization.field) for phi,x in zip(potential,state.positions)]
    potential = [-_dot(x,polarization.field) for x in state.positions]
    for i,j,delta,squared in neighbor_pairs(view,model.cutoff):
        weight = _pair_weight(view,model.special_bonds,i,j,delta,coul=True)
        if type(model) is DipoleShiftedForce:
            cutoff,pair_scale = model._parameters[state.types[i],state.types[j]]
            if squared >= cutoff*cutoff:
                continue
            weight *= pair_scale
        if weight == 0:
            continue
        if squared == 0:
            if any(moments[i]) or any(moments[j]) or (model.include_charge_charge and (state.charges[i] or state.charges[j])):
                raise ValueError('polarizable charge centers overlap')
            continue
        inverse = 1/sqrt(squared)
        scale = weight/model.dielectric
        charge_switch,mixed_switch = 1.,1.
        if type(model) is DipoleShiftedForce:
            charge_switch,mixed_switch,_ = _switches(inverse,cutoff)
        if model.include_charge_charge:
            potential[i] += scale*state.charges[j]*inverse*charge_switch
            potential[j] += scale*state.charges[i]*inverse*charge_switch
        if i != j:
            potential[i] += scale*_dot(moments[j],delta)*inverse**3*mixed_switch
            potential[j] -= scale*_dot(moments[i],delta)*inverse**3*mixed_switch
    return potential


@dataclass(frozen=True)
class PolarizableQEq:
    """Minimize atomic charge energy and the complete polarization functional.

    Eliminating the positive dipole Hessian gives the exact relaxed charge
    response. The complete constrained charge Hessian is then checked and
    solved, retaining charge-dipole cross response rather than alternating
    two independent stationary solves.
    """

    coefficients: tuple
    polarization: InducedDipoles
    total_charge: float = 0.
    particles: tuple = None
    tolerance: float = 1e-10
    _cache: object = field(default=None,init=False,repr=False,compare=False)
    _response: object = field(default=None,init=False,repr=False,compare=False)
    equilibrates_charges = True
    equilibrates_dipoles = True
    uses_charges = True

    def __post_init__(self):
        if type(self.polarization) is not InducedDipoles:
            raise ValueError('polarizable QEq requires an InducedDipoles functional')
        rows,seen = [],set()
        for row in self.coefficients:
            row = tuple(row)
            if len(row) != 3:
                raise ValueError('polarizable QEq coefficients require type, electronegativity and hardness')
            label = particle_type(row[0])
            if label in seen:
                raise ValueError('polarizable QEq requires distinct particle types')
            _number(row[1],'electronegativity')
            _number(row[2],'hardness',positive=True)
            seen.add(label)
            rows.append((label,float(row[1]),float(row[2])))
        if not rows:
            raise ValueError('polarizable QEq requires charge coefficients')
        _number(self.total_charge,'total charge')
        _number(self.tolerance,'polarizable charge residual tolerance',positive=True)
        if self.particles is not None:
            selected = tuple(self.particles)
            if not selected or len(set(selected)) != len(selected) or any(type(i) is not int for i in selected):
                raise ValueError('polarizable QEq particles must be distinct integer IDs')
            object.__setattr__(self,'particles',selected)
        object.__setattr__(self,'coefficients',tuple(sorted(rows)))
        kernel = self.polarization.electrostatics
        inner = kernel.pair if type(kernel) is PeriodicImages else kernel
        zeros = tuple((row[0],0.,0.,0.) for row in inner.dipoles)
        kernel = replace(kernel,pair=replace(inner,dipoles=zeros)) if type(kernel) is PeriodicImages else replace(kernel,dipoles=zeros)
        object.__setattr__(self,'_response',replace(self.polarization,electrostatics=kernel,field=(0.,)*3))

    @property
    def cutoff(self):
        return self.polarization.cutoff

    validate_companions = ChargeEquilibration.validate_companions

    @classmethod
    def from_file(cls,path,*,type_count=None,**params):
        charge = ChargeEquilibration.from_file(path,type_count=type_count)
        return cls(charge.coefficients,**params)

    def solve(self,state):
        state = _state(state)
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            rows = tuple(lookup[t] for t in state.types)
        except KeyError as exc:
            raise ValueError('polarizable QEq is missing a particle type') from exc
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('polarizable QEq contains unknown particle IDs')
        indices = tuple(i for i,pid in enumerate(state.ids) if pid in selected)
        fixed = tuple(0. if pid in selected else q for pid,q in zip(state.ids,state.charges))
        key = (state.ids,state.types,state.positions,state.cell,state.quaternions,fixed)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        last = indices[-1]
        baseline = list(fixed)
        baseline[last] = self.total_charge

        def gradient(charges):
            potential = _charge_potential(replace(state,charges=charges),self.polarization)
            return [chi+eta*q+phi for (chi,eta),q,phi in zip(rows,charges,potential)]

        initial = gradient(baseline)
        columns = []
        for j in indices[:-1]:
            direction = [0.]*len(state.ids)
            direction[j],direction[last] = 1.,-1.
            potential = _charge_potential(replace(state,charges=direction),self._response)
            response = [eta*q+phi for (_,eta),q,phi in zip(rows,direction,potential)]
            columns.append([response[i]-response[last] for i in indices[:-1]])
        count = len(columns)
        # The exact relaxed Hessian is symmetric; average the roundoff of
        # independently applied basis columns before its positivity check.
        matrix = [[.5*(columns[i][j]+columns[j][i]) for j in range(count)] for i in range(count)]
        lower = [[0.]*count for _ in range(count)]
        for i in range(count):
            for j in range(i+1):
                value = matrix[i][j]-fsum(lower[i][k]*lower[j][k] for k in range(j))
                if i == j:
                    if value <= 0 or not isfinite(value):
                        raise ValueError('polarizable QEq has no stable joint charge-dipole minimum')
                    lower[i][j] = sqrt(value)
                else:
                    lower[i][j] = value/lower[j][j]
        rhs = [initial[last]-initial[i] for i in indices[:-1]]
        forward = []
        for i in range(count):
            forward.append((rhs[i]-fsum(lower[i][j]*forward[j] for j in range(i)))/lower[i][i])
        values = [0.]*count
        for i in reversed(range(count)):
            values[i] = (forward[i]-fsum(lower[j][i]*values[j] for j in range(i+1,count)))/lower[i][i]
        charges = list(baseline)
        for i,q in zip(indices[:-1],values):
            charges[i] = q
        charges[last] = self.total_charge-fsum(values)
        final = gradient(charges)
        active = [final[i] for i in indices]
        residual = max(map(abs,_project(active)))
        if not all(map(isfinite,charges)) or not isfinite(residual) or residual > self.tolerance:
            raise ValueError('polarizable QEq exceeds its finite charge residual tolerance')
        solution = ChargeSolution(tuple(charges),1 if count else 0,residual,fsum(active)/len(active))
        object.__setattr__(self,'_cache',(key,solution))
        return solution

    def equilibrate(self,state):
        return self.solve(state).charges

    def dipole_solution(self,state):
        state = _state(state)
        return self.polarization.solve(replace(state,charges=self.equilibrate(state)))

    def space_dipoles(self,state):
        return self.dipole_solution(state).total_space

    def charge_gradient(self,state,charges=None):
        state=_state(state)
        if charges is not None:state=replace(state,charges=charges)
        lookup={row[0]:row[1:] for row in self.coefficients}
        polar=_charge_potential(state,self.polarization)
        try:return tuple(lookup[t][0]+lookup[t][1]*q+phi for t,q,phi in zip(state.types,state.charges,polar))
        except KeyError as exc:raise ValueError('polarizable QEq is missing a particle type') from exc

    def evaluate_equilibrated(self,state,*,virial=False):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        atomic = fsum(lookup[t][0]*q+.5*lookup[t][1]*q*q for t,q in zip(state.types,state.charges))
        result = (self.polarization.evaluate_with_virial(state) if virial else self.polarization.evaluate(state))
        return replace(result,energy=result.energy+atomic,charges=state.charges)

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

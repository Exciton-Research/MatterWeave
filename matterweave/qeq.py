"""Conservative point and shielded charge equilibration in reduced units."""

from dataclasses import dataclass, replace
from math import fsum, isfinite, sqrt
from pathlib import Path

from .core import Evaluation, particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .pressure import _add_outer
from .special_bonds import SpecialBonds


@dataclass(frozen=True)
class ChargeSolution:
    charges: tuple
    iterations: int
    residual: float
    chemical_potential: float


def _project(values):
    mean = fsum(values)/len(values)
    return [v-mean for v in values]


def _dot(a, b):
    return fsum(x*y for x,y in zip(a,b))


@dataclass(frozen=True)
class ChargeEquilibration:
    """Minimize chi*q + eta*q*q/2 plus this model's pair electrostatics.

    Coefficients are (type, chi, eta), or (type, chi, eta, gamma) for shielded.
    particles selects IDs whose sum is total_charge; other charges stay fixed.
    No additional Coulomb potential may be combined with this complete model.
    """

    coefficients: tuple
    cutoff: float = 2.5
    method: str = 'point'
    coupling: float = 1.
    total_charge: float = 0.
    tolerance: float = 1e-10
    max_iterations: int = 200
    particles: tuple = None
    special_bonds: SpecialBonds = None
    equilibrates_charges = True
    uses_charges = True

    def __post_init__(self):
        if self.method not in ('point','shielded'):
            raise ValueError('QEq method must be point or shielded')
        for name in ('cutoff','coupling','tolerance'):
            _number(getattr(self,name),name,positive=True)
        _number(self.total_charge,'total_charge')
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('QEq max_iterations must be a positive integer')
        rows, seen = [], set()
        for row in self.coefficients:
            row = tuple(row)
            if len(row) != (3 if self.method == 'point' else 4):
                raise ValueError('QEq coefficients require type, chi, eta and shielded gamma')
            label = particle_type(row[0])
            if label in seen:
                raise ValueError('QEq coefficients repeat a particle type')
            seen.add(label)
            _number(row[1],'chi')
            _number(row[2],'eta',positive=True)
            if self.method == 'shielded':
                _number(row[3],'gamma',positive=True)
            rows.append((label,)+tuple(map(float,row[1:])))
        if not rows:
            raise ValueError('QEq needs at least one coefficient row')
        object.__setattr__(self,'coefficients',tuple(rows))
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('QEq particles must be nonempty unique integer IDs')
            object.__setattr__(self,'particles',ids)
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('QEq requires a SpecialBonds topology')

    @classmethod
    def from_file(cls, path, *, type_count=None, **params):
        """Read explicit types or LAMMPS type ranges; later rows override earlier."""
        if type_count is not None and (type(type_count) is not int or type_count < 1):
            raise ValueError('type_count must be a positive integer')
        shielded = params.get('method','point') == 'shielded'
        count = 4 if shielded else 3
        rows = {}
        for line in Path(path).read_text(encoding='ascii').splitlines():
            words = line.split('#',1)[0].split()
            if not words:
                continue
            if len(words) not in (count,6):
                raise ValueError('QEq file needs type chi eta [gamma] or six LAMMPS columns')
            pattern = words[0]
            if '*' in pattern:
                if type_count is None or pattern.count('*') != 1:
                    raise ValueError('QEq wildcard types require type_count')
                low,high = pattern.split('*')
                low,high = int(low or 1),int(high or type_count)
            else:
                low = high = int(pattern)
            if low < 1 or high < low or (type_count is not None and high > type_count):
                raise ValueError('QEq file type range is outside type_count')
            values = tuple(map(float,words[1:count]))
            for label in range(low,high+1):
                rows[label] = (label,)+values
        if type_count is not None and set(rows) != set(range(1,type_count+1)):
            raise ValueError('QEq file is missing particle types')
        return cls(tuple(rows[k] for k in sorted(rows)),**params)

    def validate_companions(self, potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('QEq already includes its electrostatic energy; remove other charge-dependent potentials')

    def _system(self, state):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            rows = [lookup[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('QEq is missing coefficients for a particle type') from exc
        active = set(state.ids if self.particles is None else self.particles)
        if not active.issubset(state.ids):
            raise ValueError('QEq particles contains unknown particle IDs')
        indices = [i for i,pid in enumerate(state.ids) if pid in active]
        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
        pairs = []
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            weight = special._coul_weights.get((state.ids[i],state.ids[j]),1.) if special else 1.
            if not weight:
                continue
            r = sqrt(squared)
            if self.method == 'point':
                if r == 0:
                    raise ValueError('point QEq particles overlap')
                value,force = self.coupling/r,self.coupling/r**3
            else:
                shield = (rows[i][2]*rows[j][2])**-1.5
                distance = (r**3+shield)**(1./3.)
                t = r/self.cutoff
                taper = (1-t)**4*(1+4*t+10*t*t+20*t**3)
                value = self.coupling*taper/distance
                force = self.coupling*(taper*r/distance**4+
                    140*r*r*(1-t)**3/(self.cutoff**4*distance))
            if not isfinite(value) or not isfinite(force):
                raise ValueError('QEq interaction exceeds the finite range')
            pairs.append((i,j,delta,weight*value,weight*force))
        return rows,indices,pairs

    @staticmethod
    def _check_stability(rows, indices, pairs):
        # A zero residual at a saddle is not a physical charge minimum. Check
        # the full constrained Hessian for small systems, including dimers.
        n = len(indices)
        if n <= 1 or n > 64:
            return
        local = {i:k for k,i in enumerate(indices)}
        h = [[0.]*n for _ in indices]
        for k,i in enumerate(indices):
            h[k][k] = rows[i][1]
        for i,j,_,value,_ in pairs:
            if i in local and j in local:
                a,b = local[i],local[j]
                h[a][b] = h[b][a] = value
        last = n-1
        lower = [[0.]*last for _ in range(last)]
        for i in range(last):
            for j in range(i+1):
                value = h[i][j]-h[i][last]-h[last][j]+h[last][last]
                value -= fsum(lower[i][k]*lower[j][k] for k in range(j))
                if i == j:
                    if not isfinite(value) or value <= 0:
                        raise ValueError('QEq parameters do not give a stable charge minimum')
                    lower[i][j] = sqrt(value)
                else:
                    lower[i][j] = value/lower[j][j]

    def _solve(self, state, rows, indices, pairs):
        self._check_stability(rows,indices,pairs)
        def gradient(q):
            values = [chi+eta*v for (chi,eta,*_),v in zip(rows,q)]
            for i,j,_,value,_ in pairs:
                values[i] += value*q[j]
                values[j] += value*q[i]
            return [values[i] for i in indices]
        def measure(q):
            g = gradient(q)
            residual = max(map(abs,_project(g)))
            if not isfinite(residual) or not all(map(isfinite,q)) or not all(map(isfinite,g)):
                raise ValueError('QEq charges exceed the finite range')
            return g,residual
        q = list(state.charges)
        charge_error = fsum(q[i] for i in indices)-self.total_charge
        # Preserve an already converged saved solution exactly on restart.
        charge_tolerance = 8e-15*max(1.,abs(self.total_charge),fsum(abs(q[i]) for i in indices))
        g,residual = measure(q)
        if abs(charge_error) <= charge_tolerance and residual <= self.tolerance:
            return ChargeSolution(tuple(q),0,residual,fsum(g)/len(g))
        correction = charge_error/len(indices)
        for i in indices:
            q[i] -= correction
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
            if previous is None:
                direction = [-v for v in z]
            else:
                direction = _project([-v+(rho/previous)*d for v,d in zip(z,direction)])
            full = [0.]*len(q)
            for i,d in zip(indices,direction):
                full[i] = d
            hd = [rows[i][1]*d for i,d in enumerate(full)]
            for i,j,_,value,_ in pairs:
                hd[i] += value*full[j]
                hd[j] += value*full[i]
            curvature = _dot(direction,[hd[i] for i in indices])
            if not isfinite(curvature) or curvature <= 0 or not isfinite(rho) or rho <= 0:
                raise ValueError('QEq parameters do not give a stable charge minimum')
            scale = -_dot(g,direction)/curvature
            for i,d in zip(indices,direction):
                q[i] += scale*d
            q[indices[-1]] += self.total_charge-fsum(q[i] for i in indices)
            g,residual = measure(q)
            previous = rho
        raise ValueError(f'QEq did not converge in {self.max_iterations} iterations (residual {residual:.6g})')

    def solve(self, state):
        return self._solve(state,*self._system(state))

    def equilibrate(self, state):
        return self.solve(state).charges

    def charge_gradient(self,state,charges=None):
        rows,_,pairs=self._system(state)
        q=state.charges if charges is None else tuple(charges)
        if len(q)!=len(state.ids):raise ValueError('QEq charges must match the particle count')
        for value in q:_number(value,'QEq charge')
        gradient=[chi+eta*v for (chi,eta,*_),v in zip(rows,q)]
        for i,j,delta,value,scale in pairs:
            gradient[i]+=value*q[j];gradient[j]+=value*q[i]
        return tuple(gradient)

    def evaluate_equilibrated(self, state, *, virial=False):
        rows,_,pairs = self._system(state)
        q = state.charges
        energy = fsum(chi*v+.5*eta*v*v for (chi,eta,*_),v in zip(rows,q))
        forces = [[0.,0.,0.] for _ in q]
        tally = [0.]*6 if virial else None
        for i,j,delta,value,scale in pairs:
            charge = q[i]*q[j]
            energy += charge*value
            addition = tuple(charge*scale*d for d in delta)
            for axis,v in enumerate(addition):
                forces[i][axis] += v
                forces[j][axis] -= v
            if virial:
                _add_outer(tally,delta,addition)
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('QEq energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),tuple(tally) if virial else None,q)

    def evaluate(self, state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self, state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

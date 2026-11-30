"""Native SHAKE position and RATTLE velocity projections for distance constraints."""

from dataclasses import dataclass
from math import isfinite, sqrt

from .interactions import _number
from .pressure import _add_outer


def _delta(x, i, j, cell):
    d = tuple(a-b for a,b in zip(x[i], x[j]))
    return cell.minimum_image(d) if cell is not None else d


def _solve(matrix, rhs):
    """Pivoted elimination; dependent constraints fail explicitly."""
    n = len(rhs)
    rows = [list(row)+[value] for row,value in zip(matrix,rhs)]
    scale = max((abs(value) for row in matrix for value in row), default=1.)
    for k in range(n):
        pivot = max(range(k,n), key=lambda i: abs(rows[i][k]))
        if abs(rows[pivot][k]) <= 1e-13*scale:
            raise ValueError('distance constraints are dependent or geometrically singular')
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(k+1,n):
            factor = rows[i][k]/rows[k][k]
            for j in range(k,n+1):
                rows[i][j] -= factor*rows[k][j]
    result = [0.]*n
    for i in range(n-1,-1,-1):
        result[i] = (rows[i][-1]-sum(rows[i][j]*result[j] for j in range(i+1,n)))/rows[i][i]
    return result


@dataclass(frozen=True)
class Rattle:
    """Independent distances (particle_i, particle_j, length).

    Fixed-cell NVE, Nose-Hoover NVT and Langevin baths. Position tolerance is relative squared
    distance; velocity tolerance is dt*|r.dot(vrel)|/length^2. Both projections
    stop on tolerance, or fail before a completed frame is emitted.
    """
    bonds: tuple
    tolerance: float = 1e-12
    max_iterations: int = 200

    def __post_init__(self):
        rows, seen = [], set()
        for row in self.bonds:
            if len(row) != 3:
                raise ValueError('each constraint requires two particle IDs and a distance')
            i,j,length = row
            if type(i) is not int or type(j) is not int or i == j:
                raise ValueError('constraints require distinct integer particle IDs')
            _number(length, 'constraint distance', positive=True)
            key = tuple(sorted((i,j)))
            if key in seen:
                raise ValueError('duplicate distance constraint')
            seen.add(key)
            rows.append((*key, float(length)))
        if not rows:
            raise ValueError('constraints must contain at least one distance')
        _number(self.tolerance, 'constraint tolerance', positive=True)
        if self.tolerance >= 1:
            raise ValueError('constraint tolerance must be less than one')
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('constraint max_iterations must be a positive integer')
        object.__setattr__(self, 'bonds', tuple(rows))

    def rows(self, ids):
        index = {pid: i for i,pid in enumerate(ids)}
        if any(i not in index or j not in index for i,j,_ in self.bonds):
            raise ValueError('unknown constraint particle ID')
        return tuple((index[i],index[j],length) for i,j,length in self.bonds)

    def positions(self, previous, positions, velocities, masses, cell, dt, ids):
        rows = self.rows(ids)
        x, v = [list(p) for p in positions], [list(p) for p in velocities]
        directions = [_delta(previous,i,j,cell) for i,j,_ in rows]
        for _ in range(self.max_iterations):
            for (i,j,length), old in zip(rows,directions):
                d = _delta(x,i,j,cell)
                error = sum(a*a for a in d)-length*length
                if abs(error) <= self.tolerance*length*length:
                    continue
                denominator = 2*(1/masses[i]+1/masses[j])*sum(a*b for a,b in zip(d,old))
                if denominator == 0 or not isfinite(denominator):
                    raise ValueError('constraint position projection is singular; reduce the timestep')
                multiplier = -error/denominator
                for axis in range(3):
                    di, dj = multiplier*old[axis]/masses[i], -multiplier*old[axis]/masses[j]
                    x[i][axis] += di
                    x[j][axis] += dj
                    v[i][axis] += di/dt
                    v[j][axis] += dj/dt
            if all(abs(sum(a*a for a in _delta(x,i,j,cell))-length*length) <= self.tolerance*length*length
                   for i,j,length in rows):
                return tuple(map(tuple,x)), tuple(map(tuple,v))
        raise ValueError('constraint position projection did not converge; reduce the timestep')

    def velocities(self, positions, velocities, masses, cell, dt, ids):
        rows = self.rows(ids)
        v = [list(row) for row in velocities]
        for _ in range(self.max_iterations):
            for i,j,length in rows:
                d = _delta(positions,i,j,cell)
                dot = sum(a*(b-c) for a,b,c in zip(d,v[i],v[j]))
                if abs(dot)*dt <= self.tolerance*length*length:
                    continue
                denominator = (1/masses[i]+1/masses[j])*sum(a*a for a in d)
                if denominator == 0:
                    raise ValueError('constrained particles overlap')
                multiplier = -dot/denominator
                for axis in range(3):
                    v[i][axis] += multiplier*d[axis]/masses[i]
                    v[j][axis] -= multiplier*d[axis]/masses[j]
            if all(abs(sum(a*(b-c) for a,b,c in zip(_delta(positions,i,j,cell),v[i],v[j])))*dt
                   <= self.tolerance*length*length for i,j,length in rows):
                return tuple(map(tuple,v))
        raise ValueError('constraint velocity projection did not converge; reduce the timestep')

    def forces(self, positions, velocities, conservative, masses, cell, ids):
        """Continuous constraint forces and virial at the completed snapshot.

        Solve J M^-1 J^T lambda = -|v_i-v_j|^2-J M^-1 F.
        Projection impulses perform integration; these forces are diagnostics.
        """
        rows = self.rows(ids)
        gradients, rhs = [], []
        for i,j,_ in rows:
            d = _delta(positions,i,j,cell)
            gradients.append({i:d, j:tuple(-v for v in d)})
            rhs.append(-sum((a-b)**2 for a,b in zip(velocities[i],velocities[j]))-
                       sum(a*(fi/masses[i]-fj/masses[j]) for a,fi,fj in zip(d,conservative[i],conservative[j])))
        # Independent molecules give independent multiplier systems. Solve
        # connected clusters separately rather than forming a global M*M array.
        parent, owners = list(range(len(rows))), {}
        def root(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for k,(i,j,_) in enumerate(rows):
            for atom in (i,j):
                if atom in owners:
                    parent[root(k)] = root(owners[atom])
                owners[atom] = k
        clusters = {}
        for k in range(len(rows)):
            clusters.setdefault(root(k),[]).append(k)
        multipliers = [0.]*len(rows)
        for cluster in clusters.values():
            matrix = [[sum(sum(a*b for a,b in zip(gradients[i][row],gradients[j][row]))/masses[row]
                           for row in gradients[i].keys() & gradients[j].keys()) for j in cluster] for i in cluster]
            for i,value in zip(cluster,_solve(matrix,[rhs[k] for k in cluster])):
                multipliers[i] = value
        forces, virial = [[0.,0.,0.] for _ in positions], [0.]*6
        for gradient,multiplier,(i,j,_) in zip(gradients,multipliers,rows):
            for row,values in gradient.items():
                for axis in range(3):
                    forces[row][axis] += multiplier*values[axis]
            _add_outer(virial, gradient[i], tuple(multiplier*d for d in gradient[i]))
        if not all(isfinite(f) for row in forces for f in row) or not all(map(isfinite,virial)):
            raise ValueError('constraint force or virial exceeds the finite range')
        return tuple(map(tuple,forces)), tuple(virial)

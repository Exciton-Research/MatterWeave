"""Conservative ACKS2 charge response with finite-range kinetic softness."""

from dataclasses import dataclass,replace
from math import fsum,hypot,isfinite,log10,sqrt
from pathlib import Path

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .qeq import ChargeEquilibration,ChargeSolution,_dot


@dataclass(frozen=True)
class ACKS2Solution(ChargeSolution):
    potentials: tuple = ()


def softness_pair(r,cutoff,softness):
    if r >= cutoff or r == 0.:
        return 0.,0.
    t = r/cutoff
    gap = 1.-t
    return softness*t**3*gap**6,3.*softness/cutoff*t*t*gap**5*(1.-3.*t)


class ACKS2System:
    """Charge Hessian H and kinetic Laplacian L on the included particles."""

    def __init__(self,state,rows,softness,cutoff,start,coupling):
        self.state,self.rows = state,rows
        self.indices = [i for i,row in enumerate(rows) if row is not None]
        self.chi = [row[0] if row is not None else 0. for row in rows]
        self.eta = [row[1] if row is not None else 0. for row in rows]
        self.h,self.x = [],[]
        self.diagonal = [0.]*len(rows)
        parent = list(range(len(rows)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i,j,delta,_ in neighbor_pairs(state,cutoff):
            if rows[i] is None or rows[j] is None:
                continue
            delta = tuple(map(float,delta))
            r = sqrt(_dot(delta,delta))
            shield = (r**3+(rows[i][2]*rows[j][2])**-1.5)**(1./3.)
            t = (r-start)/(cutoff-start)
            taper = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
            dtaper = -140.*t**3*(1.-t)**3/(cutoff-start)
            value = coupling*taper/shield
            derivative = coupling*(dtaper/shield-taper*r*r/shield**4)
            if not isfinite(value) or not isfinite(derivative):
                raise ValueError('ACKS2 Coulomb coefficients exceed the finite range')
            if r == 0. and derivative != 0.:
                raise ValueError('ACKS2 taper has no defined force at overlapping centers')
            self.h.append((i,j,delta,value,derivative/r if r else 0.))
            distance = .5*(rows[i][3]+rows[j][3])
            weight,derivative = softness_pair(r,distance,softness)
            if not isfinite(weight) or not isfinite(derivative):
                raise ValueError('ACKS2 kinetic coefficients exceed the finite range')
            if weight > 0.:
                self.x.append((i,j,delta,weight,derivative/r))
                self.diagonal[i] += weight
                self.diagonal[j] += weight
                first,second = root(i),root(j)
                parent[max(first,second)] = min(first,second)
        groups = {}
        for i in self.indices:
            groups.setdefault(root(i),[]).append(i)
        self.groups = tuple(tuple(group) for group in groups.values())

    def project(self,values):
        result = [0.]*len(self.rows)
        for group in self.groups:
            mean = fsum(values[i] for i in group)/len(group)
            for i in group:
                result[i] = values[i]-mean
        return result

    def hessian(self,values):
        result = [eta*x for eta,x in zip(self.eta,values)]
        for i,j,_,weight,_ in self.h:
            result[i] += weight*values[j]
            result[j] += weight*values[i]
        return result

    def laplacian(self,values):
        result = [0.]*len(self.rows)
        for i,j,_,weight,_ in self.x:
            change = weight*(values[i]-values[j])
            result[i] += change
            result[j] -= change
        return result

    def charge_gradient(self,q):
        return [chi+x for chi,x in zip(self.chi,self.hessian(q))]

    def neutral(self,values):
        result = list(values)
        for group in self.groups:
            anchor = max(group,key=lambda i:self.diagonal[i])
            result[anchor] -= fsum(result[i] for i in group)
        return result

    def neutral_enough(self,charges):
        return all(abs(fsum(charges[i] for i in group)) <=
                   8e-15*max(1.,fsum(abs(charges[i]) for i in group)) for group in self.groups)

    def auxiliary_residual(self,q,u):
        product = self.laplacian(u)
        return max((abs(product[i]-q[i])/self.diagonal[i] for i in self.indices if self.diagonal[i]),default=0.)

    def _cg(self,apply,rhs,initial,diagonal,measure,tolerance,maximum):
        x = self.project(initial)
        product = apply(x)
        residual = self.project([b-a for a,b in zip(product,rhs)])
        z = self.project([r/d if d else 0. for r,d in zip(residual,diagonal)])
        direction = z[:]
        rho = _dot(residual,z)
        for iteration in range(maximum+1):
            error = measure(x,residual)
            if not isfinite(error) or not all(map(isfinite,x)):
                raise ValueError('ACKS2 charges or effective potentials exceed the finite range')
            if error <= tolerance:
                return x,iteration,error
            if iteration == maximum:
                break
            product = apply(direction)
            curvature = _dot(direction,product)
            if not isfinite(curvature) or curvature <= 0. or not isfinite(rho) or rho <= 0.:
                raise ValueError('ACKS2 parameters do not give a stable charge minimum')
            step = rho/curvature
            x = self.project([a+step*d for a,d in zip(x,direction)])
            # Recompute the actual residual rather than trusting cancellation
            # in a long recurrence near dissociation or after a restart.
            residual = self.project([b-a for a,b in zip(apply(x),rhs)])
            z = self.project([r/d if d else 0. for r,d in zip(residual,diagonal)])
            updated = _dot(residual,z)
            direction = self.project([a+updated/rho*d for a,d in zip(z,direction)])
            rho = updated
        raise ValueError(f'ACKS2 did not converge in {maximum} iterations (residual {error:.6g})')

    def _check_stability(self,apply):
        if len(self.indices) > 64:
            return
        # A positive charge Hessian is sufficient independently of how weak
        # the kinetic links become. Avoid forming L*H*L in that common case.
        try:
            ChargeEquilibration._check_stability(self.rows,self.indices,self.h)
        except ValueError:
            pass
        else:
            return
        basis = [(i,group[-1]) for group in self.groups for i in group[:-1]]
        matrix = []
        for i,anchor in basis:
            vector = [0.]*len(self.rows)
            vector[i],vector[anchor] = 1.,-1.
            product = apply(vector)
            matrix.append([product[j]-product[last] for j,last in basis])
        lower = [[0.]*len(basis) for _ in basis]
        for i in range(len(basis)):
            for j in range(i+1):
                value = .5*(matrix[i][j]+matrix[j][i])-fsum(lower[i][k]*lower[j][k] for k in range(j))
                if i == j:
                    if not isfinite(value) or value <= 0.:
                        return self._precise_stability(basis)
                    lower[i][j] = sqrt(value)
                else:
                    lower[i][j] = value/lower[j][j]

    def _precise_stability(self,basis):
        # Weak positive links can be many orders smaller than molecular
        # links. When a float Cholesky cannot distinguish their curvature
        # from zero, verify the structured quadratic form at enough precision
        # to retain those links. This path is restricted to <=64 particles.
        from decimal import Decimal,localcontext
        weights = [row[3] for row in self.x]
        hardness = max([abs(v) for v in self.eta]+[abs(row[3]) for row in self.h])
        spread = max(0.,log10(max(weights))-log10(min(weights)))
        with localcontext() as context:
            context.prec = max(80,int(2.*spread+max(0.,log10(hardness)))+64)
            zero,one = Decimal(0),Decimal(1)
            def laplacian(vector):
                result = [zero]*len(self.rows)
                for i,j,_,w,_ in self.x:
                    change = Decimal.from_float(w)*(vector[i]-vector[j])
                    result[i] += change
                    result[j] -= change
                return result
            qvectors,hvectors = [],[]
            for i,last in basis:
                vector = [zero]*len(self.rows)
                vector[i],vector[last] = one,-one
                q = laplacian(vector)
                hq = [Decimal.from_float(eta)*v for eta,v in zip(self.eta,q)]
                for a,b,_,w,_ in self.h:
                    w = Decimal.from_float(w)
                    hq[a] += w*q[b]
                    hq[b] += w*q[a]
                qvectors.append(q)
                hvectors.append(hq)
            matrix = [[sum((a*b for a,b in zip(qvectors[i],hvectors[j])),zero)+qvectors[j][first]-qvectors[j][last]
                       for j in range(len(basis))] for i,(first,last) in enumerate(basis)]
            lower = [[zero]*len(basis) for _ in basis]
            for i in range(len(basis)):
                for j in range(i+1):
                    value = (matrix[i][j]+matrix[j][i])/2-sum((lower[i][k]*lower[j][k] for k in range(j)),zero)
                    if i == j:
                        if not value.is_finite() or value <= zero:
                            raise ValueError('ACKS2 parameters do not give a stable charge minimum')
                        lower[i][j] = value.sqrt()
                    else:
                        lower[i][j] = value/lower[j][j]

    def _gmres(self,apply,rhs,initial,diagonal,tolerance,maximum):
        # Solve P*(I+H*L)*u=-P*chi directly. Multiplying this equation
        # by L would produce an SPD system, but also square the effect of
        # weak kinetic links and destroy conditioning near dissociation.
        x = self.project(initial)
        count = 0
        while True:
            residual = self.project([b-a for a,b in zip(apply(x),rhs)])
            error = max(map(abs,residual),default=0.)
            if not isfinite(error) or not all(map(isfinite,x)):
                raise ValueError('ACKS2 effective potentials exceed the finite range')
            if error <= tolerance:
                return x,count,error
            if count >= maximum:
                raise ValueError(f'ACKS2 did not converge in {maximum} iterations (residual {error:.6g})')
            width = min(40,maximum-count)
            norm = sqrt(_dot(residual,residual))
            basis = [[r/norm for r in residual]]
            directions,cosines,sines = [],[],[]
            h = [[0.]*width for _ in range(width+1)]
            g = [norm]+[0.]*width
            for j in range(width):
                direction = self.project([v/d for v,d in zip(basis[j],diagonal)])
                directions.append(direction)
                work = apply(direction)
                # A second modified Gram-Schmidt pass prevents loss of
                # orthogonality from acting like false convergence.
                for _ in range(2):
                    for i in range(j+1):
                        projection = _dot(basis[i],work)
                        h[i][j] += projection
                        work = [a-projection*b for a,b in zip(work,basis[i])]
                following = sqrt(_dot(work,work))
                h[j+1][j] = following
                if following:
                    basis.append([v/following for v in work])
                for i,(c,s) in enumerate(zip(cosines,sines)):
                    first,second = h[i][j],h[i+1][j]
                    h[i][j],h[i+1][j] = c*first+s*second,-s*first+c*second
                norm = hypot(h[j][j],h[j+1][j])
                if not norm:
                    raise ValueError('ACKS2 charge equations are singular')
                c,s = h[j][j]/norm,h[j+1][j]/norm
                cosines.append(c)
                sines.append(s)
                h[j][j],h[j+1][j] = norm,0.
                g[j+1],g[j] = -s*g[j],c*g[j]
                count += 1
                if abs(g[j+1]) <= tolerance or not following or j+1 == width:
                    coefficients = g[:j+1]
                    for i in range(j,-1,-1):
                        coefficients[i] = (coefficients[i]-fsum(h[i][k]*coefficients[k] for k in range(i+1,j+1)))/h[i][i]
                    x = self.project([v+fsum(a*d[i] for a,d in zip(coefficients,directions)) for i,v in enumerate(x)])
                    # The next outer iteration checks the actual residual,
                    # including the final projection and floating-point sum.
                    break

    def solve(self,tolerance,maximum):
        if not self.indices:
            return ACKS2Solution(self.state.charges,0,0.,0.,(0.,)*len(self.rows))
        def apply(u):
            q = self.laplacian(u)
            hq = self.hessian(q)
            response = [a+b for a,b in zip(hq,u)]
            curvature = _dot(q,hq)+fsum(w*(u[i]-u[j])**2 for i,j,_,w,_ in self.x)
            if len(self.indices) > 64 and any(q) and (not isfinite(curvature) or curvature <= 0.):
                raise ValueError('ACKS2 parameters do not give a stable charge minimum')
            return self.project(response)
        self._check_stability(lambda u:self.laplacian(apply(u)))
        q = self.state.charges
        gradient = self.charge_gradient(q)
        initial = [-x for x in self.project(gradient)]
        residual = self.auxiliary_residual(q,initial)
        if self.neutral_enough(q) and residual <= tolerance:
            return ACKS2Solution(tuple(q),0,residual,fsum(gradient[i] for i in self.indices)/len(self.indices),tuple(initial))
        diagonal = [1.+eta*l for eta,l in zip(self.eta,self.diagonal)]
        rhs = [-x for x in self.project(self.chi)]
        u,iterations,_ = self._gmres(apply,rhs,initial,diagonal,tolerance/8.,maximum)
        included = self.neutral(self.laplacian(u))
        q = list(self.state.charges)
        for i in self.indices:
            q[i] = included[i]
        gradient = self.charge_gradient(q)
        u = [-x for x in self.project(gradient)]
        residual = self.auxiliary_residual(q,u)
        if residual > tolerance:
            raise ValueError(f'ACKS2 charge residual {residual:.6g} exceeds tolerance')
        return ACKS2Solution(tuple(q),iterations,residual,fsum(gradient[i] for i in self.indices)/len(self.indices),tuple(u))

    def auxiliary(self,charges,tolerance,maximum):
        if not self.neutral_enough(charges):
            raise ValueError('ACKS2 charges must sum to zero on each disconnected kinetic component')
        initial = [-x for x in self.project(self.charge_gradient(charges))]
        if self.auxiliary_residual(charges,initial) <= tolerance:
            return tuple(initial)
        measure = lambda u,_:self.auxiliary_residual(charges,u)
        u,_,_ = self._cg(self.laplacian,charges,initial,self.diagonal,measure,tolerance,maximum)
        return tuple(u)

    def evaluate(self,charges,potentials,tally,scale=1.):
        forces = [[0.,0.,0.] for _ in self.rows]
        energies = [self.chi[i]*charges[i]+.5*self.eta[i]*charges[i]**2+charges[i]*potentials[i] for i in self.indices]
        for pairs,kinetic in ((self.h,False),(self.x,True)):
            for i,j,delta,weight,derivative in pairs:
                if kinetic:
                    difference = (potentials[i]-potentials[j])**2
                    energies.append(-.5*weight*difference)
                    factor = .5*derivative*difference
                else:
                    energies.append(weight*charges[i]*charges[j])
                    factor = -derivative*charges[i]*charges[j]
                force = tuple(scale*factor*d for d in delta)
                for axis in range(3):
                    forces[i][axis] += force[axis]
                    forces[j][axis] -= force[axis]
                if tally is not None:
                    _add_outer(tally,delta,force)
        energy = scale*fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):
            raise ValueError('ACKS2 energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),charges=tuple(charges))


@dataclass(frozen=True)
class ACKS2(_VirialPotential):
    """Neutral-component ACKS2 in the units of chi and eta (normally eV).

    Coefficients contain type,chi,eta,gamma,bcut. Coupling defaults to the
    reference 14.4 eV Angstrom; eta is already doubled from ReaxFF files.
    """

    coefficients: tuple
    bond_softness: float
    cutoff: float = 10.
    taper_start: float = 0.
    coupling: float = 14.4
    tolerance: float = 1e-11
    max_iterations: int = 1000
    energy_scale: float = 1.
    equilibrates_charges = True
    uses_charges = True

    def __post_init__(self):
        normalized = []
        labels = set()
        for row in self.coefficients:
            if len(row) != 5:
                raise ValueError('ACKS2 coefficients require type,chi,eta,gamma,bcut rows')
            label = particle_type(row[0])
            if label in labels:
                raise ValueError('ACKS2 coefficients require distinct particle types')
            labels.add(label)
            for i,x in enumerate(row[1:]):
                _number(x,'ACKS2 atomic coefficient',positive=i in (1,2))
            if row[4] < 0.:
                raise ValueError('ACKS2 kinetic cutoffs must be nonnegative')
            normalized.append((label,)+tuple(map(float,row[1:])))
        if not normalized:
            raise ValueError('ACKS2 requires at least one particle type')
        object.__setattr__(self,'coefficients',tuple(sorted(normalized)))
        for name in ('cutoff','coupling','tolerance','energy_scale'):
            _number(getattr(self,name),name,positive=True)
            object.__setattr__(self,name,float(getattr(self,name)))
        _number(self.bond_softness,'ACKS2 bond softness')
        if self.bond_softness < 0.:
            raise ValueError('ACKS2 bond softness must be nonnegative')
        object.__setattr__(self,'bond_softness',float(self.bond_softness))
        if any(row[4] > self.cutoff for row in self.coefficients):
            raise ValueError('ACKS2 kinetic cutoffs must not exceed the Coulomb cutoff')
        _number(self.taper_start,'ACKS2 taper start')
        object.__setattr__(self,'taper_start',float(self.taper_start))
        if not 0. <= self.taper_start < self.cutoff:
            raise ValueError('ACKS2 taper start must be nonnegative and below cutoff')
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('ACKS2 max_iterations must be a positive integer')

    @classmethod
    def from_file(cls,path,**options):
        rows = []
        for raw in Path(path).read_text(encoding='ascii').splitlines():
            row = raw.split('!',1)[0].split('#',1)[0].split()
            if row:
                rows.append(row)
        if not rows or len(rows[0]) != 1:
            raise ValueError('ACKS2 parameter files start with bond softness')
        def number(x):
            return float(x.replace('D','e').replace('d','e'))
        coefficients = []
        for row in rows[1:]:
            if len(row) != 5:
                raise ValueError('ACKS2 parameter files need type,chi,eta,gamma,bcut rows')
            coefficients.append((int(row[0]),)+tuple(number(x) for x in row[1:]))
        return cls(tuple(coefficients),number(rows[0][0]),**options)

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('ACKS2 includes its complete charge energy; remove other charge-dependent models')

    def _system(self,state):
        lookup = {row[0]:row[1:] for row in self.coefficients}
        try:
            rows = [lookup[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('ACKS2 is missing coefficients for a particle type') from exc
        return ACKS2System(state,rows,self.bond_softness,self.cutoff,self.taper_start,self.coupling)

    def solve(self,state):
        return self._system(state).solve(self.tolerance,self.max_iterations)

    def equilibrate(self,state):
        return self.solve(state).charges

    def effective_potentials(self,state):
        system = self._system(state)
        solution = system.solve(self.tolerance,self.max_iterations)
        return solution.potentials

    def evaluate_equilibrated(self,state,*,virial=False):
        system = self._system(state)
        potentials = system.auxiliary(state.charges,self.tolerance,self.max_iterations)
        tally = [0.]*6 if virial else None
        result = system.evaluate(state.charges,potentials,tally,self.energy_scale)
        return replace(result,virial=tuple(tally)) if virial else result

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

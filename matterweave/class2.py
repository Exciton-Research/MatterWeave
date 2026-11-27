"""Native Class II bonded energies and analytic Cartesian forces.

Coefficients follow LAMMPS class2 without a one-half factor. All angles and
phases in the Python/JSON API are radians. Topology preserves endpoint order.
"""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import acos,asin,cos,pi,sin,sqrt
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import VerletList,neighbor_pairs
from .potentials import _VirialPotential,_cross,_dot,_torsion,_geometric_mean,_mix_distance
from .pressure import _add_outer
from .special_bonds import SpecialBonds


@dataclass(frozen=True)
class Class2LennardJones(_VirialPotential):
    """Typed 9-6 LJ; rows (i,j,epsilon,sigma,cutoff), sigma at the minimum.

    Sixth-power epsilon/sigma mixing is fixed; mix selects only cutoff mixing.
    """
    coefficients: tuple
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    skin: float = 0.
    special_bonds: object = None
    cutoff: float = field(init=False)
    _neighbors: object = field(default=None,init=False,repr=False,compare=False)

    def __post_init__(self):
        if self.mix not in ('geometric','arithmetic','sixthpower'):
            raise ValueError('cutoff mix must be geometric, arithmetic or sixthpower')
        if self.cutoff_mode not in ('none','energy_shift','force_shift'):
            raise ValueError('cutoff_mode must be none, energy_shift or force_shift')
        if self.search not in ('auto','all','cell'):
            raise ValueError('search must be auto, all or cell')
        _number(self.skin,'skin',nonnegative=True)
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')
        explicit = {}
        for row in self.coefficients:
            if len(row) != 5:
                raise ValueError('Class II LJ rows require two types, epsilon, sigma and cutoff')
            a,b,epsilon,sigma,cutoff = row
            key = tuple(sorted((particle_type(a),particle_type(b))))
            if key in explicit:
                raise ValueError('duplicate Class II LJ coefficients')
            _number(epsilon,'epsilon',nonnegative=True)
            _positive((sigma,cutoff),'sigma and cutoff')
            explicit[key] = tuple(map(float,(epsilon,sigma,cutoff)))
        labels = sorted({t for pair in explicit for t in pair})
        if not labels or any((t,t) not in explicit for t in labels):
            raise ValueError('each type requires like-pair Class II LJ coefficients')
        params = {}
        for a,b in combinations_with_replacement(labels,2):
            if (a,b) in explicit:
                values = explicit[a,b]
            else:
                ea,sa,ca = explicit[a,a]
                eb,sb,cb = explicit[b,b]
                ratio = (min(sa,sb)/max(sa,sb))**3
                epsilon = _geometric_mean(ea,eb)*(2*ratio/(1+ratio*ratio))
                values = epsilon,_mix_distance(sa,sb,'sixthpower'),_mix_distance(ca,cb,self.mix)
            params[a,b] = params[b,a] = values
        cutoff = max(row[2] for row in params.values())
        object.__setattr__(self,'coefficients',tuple((*key,*values) for key,values in sorted(explicit.items())))
        object.__setattr__(self,'_parameters',MappingProxyType(params))
        object.__setattr__(self,'cutoff',cutoff)
        if self.skin:
            object.__setattr__(self,'_neighbors',VerletList(cutoff,self.skin,self.search))

    @staticmethod
    def _radial(epsilon,sigma,radius):
        try:
            t = (sigma/radius)**3
            value = epsilon*t*t*(2*t-3)
            force = 18*epsilon*t*t*(t-1)/radius
        except OverflowError as exc:
            raise ValueError('Class II LJ interaction exceeds the finite range') from exc
        return value,force

    def _evaluate(self,state,tally):
        for t in set(state.types):
            if (t,t) not in self._parameters:
                raise ValueError(f'missing Class II LJ coefficients for type {t}')
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        energy,forces = 0.,[[0.,0.,0.] for _ in state.ids]
        pairs = (self._neighbors.pairs(state) if self._neighbors is not None else
                 neighbor_pairs(state,self.cutoff,self.search))
        for i,j,delta,squared in pairs:
            epsilon,sigma,cutoff = self._parameters[state.types[i],state.types[j]]
            weight = self.special_bonds._weights.get((state.ids[i],state.ids[j]),1.) if self.special_bonds else 1.
            if epsilon == 0 or weight == 0 or squared >= cutoff*cutoff:
                continue
            radius = sqrt(squared)
            if radius == 0:
                raise ValueError('Class II LJ particles overlap')
            value,radial = self._radial(epsilon,sigma,radius)
            if self.cutoff_mode != 'none':
                edge,edge_force = self._radial(epsilon,sigma,cutoff)
                value -= edge
                if self.cutoff_mode == 'force_shift':
                    value += (radius-cutoff)*edge_force
                    radial -= edge_force
            addition = tuple(weight*radial*d/radius for d in delta)
            energy += weight*value
            if i != j:
                _add(forces,i,addition)
                _add(forces,j,addition,-1.)
            if tally is not None:
                _add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))


def _rows(rows,size,name):
    result = {}
    for row in rows:
        if len(row) != size+1:
            raise ValueError(f'{name} rows require a type and {size} coefficients')
        label = particle_type(row[0])
        if label in result:
            raise ValueError(f'duplicate {name} type')
        for value in row[1:]:
            _number(value,name)
        result[label] = tuple(map(float,row[1:]))
    return result


def _positive(values,name):
    for value in values:
        _number(value,name,positive=True)


def _angles(values,name):
    for value in values:
        if not 0 < value < pi:
            raise ValueError(f'{name} must be between zero and pi radians')


def _length(v):
    radius = sqrt(_dot(v,v))
    if radius == 0:
        raise ValueError('Class II bonded particles overlap')
    return radius


def _add(forces,i,vector,scale=1.):
    for axis in range(3):
        forces[i][axis] += scale*vector[axis]


def _bond(forces,i,j,vector,radius,derivative):
    _add(forces,i,vector,-derivative/radius)
    _add(forces,j,vector,derivative/radius)


def _angle(left,right):
    """Angle and endpoint forces per unit energy derivative dE/dtheta."""
    r1,r2 = _length(left),_length(right)
    cosine = max(-1.,min(1.,_dot(left,right)/(r1*r2)))
    sine = sqrt(max(0.,1-cosine*cosine))
    if sine == 0:
        raise ValueError('Class II angle requires noncollinear bonds')
    first = tuple((b/(r1*r2)-cosine*a/r1**2)/sine for a,b in zip(left,right))
    last = tuple((a/(r1*r2)-cosine*b/r2**2)/sine for a,b in zip(left,right))
    return acos(cosine),first,last


def _angle_force(forces,indices,geometry,derivative):
    i,j,k = indices
    _,first,last = geometry
    _add(forces,i,first,derivative)
    _add(forces,k,last,derivative)
    _add(forces,j,tuple(a+b for a,b in zip(first,last)),-derivative)


def _out_of_plane(a,b,c):
    """asin(a dot (b cross c)/(|a| |b cross c|)) and three gradients."""
    normal = _cross(b,c)
    ra,rn = _length(a),sqrt(_dot(normal,normal))
    if rn == 0:
        raise ValueError('Class II out-of-plane angle requires a defined plane')
    q = max(-1.,min(1.,_dot(a,normal)/(ra*rn)))
    cosine = sqrt(max(0.,1-q*q))
    if cosine == 0:
        raise ValueError('Class II out-of-plane angle is singular at pi/2')
    ga = tuple((n/(ra*rn)-q*x/ra**2)/cosine for x,n in zip(a,normal))
    gn = tuple((x/(ra*rn)-q*n/rn**2)/cosine for x,n in zip(a,normal))
    return asin(q),(ga,_cross(c,gn),_cross(gn,b))


class _Class2(_VirialPotential):
    def _initialize(self,kind,arity,schemas):
        params = {}
        for name,size in schemas:
            values = _rows(getattr(self,name),size,name)
            object.__setattr__(self,name,tuple((label,*row) for label,row in values.items()))
            params[name] = values
        main = params['coefficients']
        if not main:
            raise ValueError('Class II requires coefficient rows')
        for name,values in params.items():
            if values.keys()-main.keys():
                raise ValueError(f'{name} refers to an unknown Class II type')
        topology,seen = [],set()
        for row in getattr(self,kind):
            if len(row) != arity+1:
                raise ValueError(f'Class II {kind} require {arity} particle IDs and a type')
            ids,label = tuple(row[:-1]),particle_type(row[-1])
            if any(isinstance(i,bool) or not isinstance(i,Integral) for i in ids) or len(set(ids)) != arity:
                raise ValueError('Class II topology requires distinct integer particle IDs')
            ids = tuple(map(int,ids))
            if label not in main:
                raise ValueError(f'missing Class II coefficients for type {label}')
            key = ((ids[1],tuple(sorted((ids[0],ids[2],ids[3])))) if kind == 'impropers'
                   else min(ids,ids[::-1]))
            if key in seen:
                raise ValueError('duplicate Class II topology')
            seen.add(key)
            topology.append((*ids,label))
        object.__setattr__(self,kind,tuple(topology))
        object.__setattr__(self,'_params',params)
        object.__setattr__(self,'_kind',kind)

    def _evaluate(self,state,tally):
        index = {pid:i for i,pid in enumerate(state.ids)}
        energy,forces = 0.,[[0.,0.,0.] for _ in state.ids]
        for *ids,label in getattr(self,self._kind):
            try:
                rows = [index[pid] for pid in ids]
            except KeyError as exc:
                raise ValueError('unknown Class II particle ID') from exc
            positions = [state.displacement(i,rows[1]) for i in rows]
            if self._kind == 'dihedrals':
                right = state.displacement(rows[3],rows[2])
                positions[3] = tuple(a+b for a,b in zip(positions[2],right))
            local = [[0.,0.,0.] for _ in rows]
            energy += self._interaction(positions,local,label)
            for row,position,addition in zip(rows,positions,local):
                _add(forces,row,addition)
                if tally is not None:
                    _add_outer(tally,position,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class Class2Bonds(_Class2):
    """Rows (i,j,type); coefficients (type,r0,K2,K3,K4)."""
    bonds: tuple
    coefficients: tuple

    def __post_init__(self):
        self._initialize('bonds',2,(('coefficients',4),))
        for r0,*_ in self._params['coefficients'].values():
            _positive((r0,),'equilibrium length')

    def _interaction(self,x,forces,label):
        r0,k2,k3,k4 = self._params['coefficients'][label]
        r = _length(x[0])
        d = r-r0
        _bond(forces,0,1,x[0],r,d*(2*k2+d*(3*k3+4*k4*d)))
        return d*d*(k2+d*(k3+k4*d))


@dataclass(frozen=True)
class Class2Angles(_Class2):
    """Typed angles, quartic bending and bond-bond/bond-angle cross terms.

    coefficients: (type,theta0,K2,K3,K4); bond_bond: (type,M,r1,r2);
    bond_angle: (type,N1,N2,r1,r2). Omitted cross terms are zero.
    """
    angles: tuple
    coefficients: tuple
    bond_bond: tuple = ()
    bond_angle: tuple = ()

    def __post_init__(self):
        self._initialize('angles',3,(('coefficients',4),('bond_bond',3),('bond_angle',4)))
        for theta,*_ in self._params['coefficients'].values():
            _angles((theta,),'equilibrium angle')
        for name in ('bond_bond','bond_angle'):
            for row in self._params[name].values():
                _positive(row[-2:],'equilibrium length')

    def _interaction(self,x,forces,label):
        theta0,k2,k3,k4 = self._params['coefficients'][label]
        geometry = _angle(x[0],x[2])
        d = geometry[0]-theta0
        energy = d*d*(k2+d*(k3+k4*d))
        angular = d*(2*k2+d*(3*k3+4*k4*d))
        radii = _length(x[0]),_length(x[2])
        radial = [0.,0.]
        if label in self._params['bond_bond']:
            m,r1,r2 = self._params['bond_bond'][label]
            a,b = radii[0]-r1,radii[1]-r2
            energy += m*a*b
            radial[0] += m*b
            radial[1] += m*a
        if label in self._params['bond_angle']:
            n1,n2,r1,r2 = self._params['bond_angle'][label]
            coupling = n1*(radii[0]-r1)+n2*(radii[1]-r2)
            energy += coupling*d
            angular += coupling
            radial[0] += n1*d
            radial[1] += n2*d
        _angle_force(forces,(0,1,2),geometry,angular)
        for i,r,derivative in zip((0,2),radii,radial):
            _bond(forces,i,1,x[i],r,derivative)
        return energy


@dataclass(frozen=True)
class Class2Dihedrals(_Class2):
    """Typed Class II torsions with all five cross-term families.

    Each row starts with its type. Remaining fields are the LAMMPS class2
    coefficient order, with phases and equilibrium angles in radians.
    """
    dihedrals: tuple
    coefficients: tuple
    middle_bond_torsion: tuple = ()
    end_bond_torsion: tuple = ()
    angle_torsion: tuple = ()
    angle_angle_torsion: tuple = ()
    bond_bond13: tuple = ()

    def __post_init__(self):
        self._initialize('dihedrals',4,(('coefficients',6),('middle_bond_torsion',4),
            ('end_bond_torsion',8),('angle_torsion',8),('angle_angle_torsion',3),('bond_bond13',3)))
        for name,count in (('middle_bond_torsion',1),('end_bond_torsion',2),('bond_bond13',2)):
            for row in self._params[name].values():
                _positive(row[-count:],'equilibrium length')
        for name in ('angle_torsion','angle_angle_torsion'):
            for row in self._params[name].values():
                _angles(row[-2:],'equilibrium angle')

    def _interaction(self,x,forces,label):
        left,axis = x[0],x[2]
        right = tuple(a-b for a,b in zip(x[3],axis))
        radii = tuple(_length(v) for v in (left,axis,right))
        geometries = (_angle(left,axis),_angle(tuple(-a for a in axis),right))
        angular,radial = [0.,0.],[0.,0.,0.]

        def law(phi):
            energy,derivative = 0.,0.
            coeffs = self._params['coefficients'][label]
            for n,(k,phase) in enumerate(zip(coeffs[::2],coeffs[1::2]),1):
                energy += k*(1-cos(n*phi-phase))
                derivative += n*k*sin(n*phi-phase)
            cosines = tuple(cos(n*phi) for n in (1,2,3))
            derivatives = tuple(-n*sin(n*phi) for n in (1,2,3))
            def coupling(name,coordinates,targets,offset):
                nonlocal energy,derivative
                row = self._params[name].get(label)
                if row is None:
                    return
                for a,coordinate in enumerate(coordinates):
                    coefficients = row[3*a:3*a+3]
                    polynomial = _dot(coefficients,cosines)
                    delta = coordinate-row[offset+a]
                    energy += delta*polynomial
                    derivative += delta*_dot(coefficients,derivatives)
                    targets[a] += polynomial
            middle = [0.]
            coupling('middle_bond_torsion',(radii[1],),middle,3)
            radial[1] += middle[0]
            ends = [0.,0.]
            coupling('end_bond_torsion',(radii[0],radii[2]),ends,6)
            radial[0] += ends[0]
            radial[2] += ends[1]
            coupling('angle_torsion',(geometries[0][0],geometries[1][0]),angular,6)
            if label in self._params['angle_angle_torsion']:
                m,t1,t2 = self._params['angle_angle_torsion'][label]
                a,b = geometries[0][0]-t1,geometries[1][0]-t2
                energy += m*a*b*cos(phi)
                derivative -= m*a*b*sin(phi)
                angular[0] += m*b*cos(phi)
                angular[1] += m*a*cos(phi)
            if label in self._params['bond_bond13']:
                n,r1,r3 = self._params['bond_bond13'][label]
                a,b = radii[0]-r1,radii[2]-r3
                energy += n*a*b
                radial[0] += n*b
                radial[2] += n*a
            return energy,-derivative

        energy,additions = _torsion(left,axis,right,(),law=law)
        for i,addition in enumerate(additions):
            _add(forces,i,addition)
        for i,j,vector,r,d in zip((0,2,3),(1,1,2),(left,axis,right),radii,radial):
            _bond(forces,i,j,vector,r,d)
        for indices,geometry,derivative in zip(((0,1,2),(1,2,3)),geometries,angular):
            _angle_force(forces,indices,geometry,derivative)
        return energy


@dataclass(frozen=True)
class Class2Impropers(_Class2):
    """Second atom is the center; mean signed out-of-plane angle plus cross terms.

    coefficients: (type,K,chi0); angle_angle: (type,M1,M2,M3,theta1,theta2,theta3).
    """
    impropers: tuple
    coefficients: tuple
    angle_angle: tuple = ()

    def __post_init__(self):
        self._initialize('impropers',4,(('coefficients',2),('angle_angle',6)))
        for k,chi0 in self._params['coefficients'].values():
            if not -pi/2 < chi0 < pi/2:
                raise ValueError('equilibrium out-of-plane angle must be between -pi/2 and pi/2')
        for row in self._params['angle_angle'].values():
            _angles(row[-3:],'equilibrium angle')

    def _interaction(self,x,forces,label):
        k,chi0 = self._params['coefficients'][label]
        energy = 0.
        if k:
            cycles = ((0,2,3),(2,3,0),(3,0,2))
            out = [_out_of_plane(*(x[i] for i in order)) for order in cycles]
            delta = sum(value for value,_ in out)/3-chi0
            energy += k*delta*delta
            for indices,(_,gradients) in zip(cycles,out):
                for i,gradient in zip(indices,gradients):
                    _add(forces,i,gradient,-2*k*delta/3)
                    _add(forces,1,gradient,2*k*delta/3)
        if label in self._params['angle_angle']:
            m1,m2,m3,t1,t2,t3 = self._params['angle_angle'][label]
            if m1 or m2 or m3:
                indices = ((0,1,2),(0,1,3),(2,1,3))
                geometries = [_angle(x[i],x[j]) for i,_,j in indices]
                a,b,c = (geometry[0]-target for geometry,target in zip(geometries,(t1,t2,t3)))
                energy += m1*a*c+m2*a*b+m3*b*c
                for group,geometry,d in zip(indices,geometries,(m1*c+m2*b,m2*a+m3*c,m1*a+m3*b)):
                    _angle_force(forces,group,geometry,d)
        return energy

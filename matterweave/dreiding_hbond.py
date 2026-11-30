"""Directed Dreiding hydrogen bonds with switched radial and angular forces."""

from dataclasses import dataclass,field
from math import atan2,cos,exp,fsum,hypot,isfinite,pi,sin
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential,_cross
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


@dataclass(frozen=True)
class DreidingHydrogenBonds(_VirialPotential):
    """Directed donor/acceptor/H type rows and permanent molecular bonds.

    LJ rows: D,A,H,epsilon,sigma,power,inner,outer,angle_cut[,equilibrium].
    Morse rows replace epsilon,sigma with depth,alpha,length. Angles are
    radians. The optional equilibrium angle defaults to pi (no offset).
    """
    bonds: tuple
    coefficients: tuple
    method: str = 'lj'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _parameters: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if self.method not in ('lj','morse'):raise ValueError('Dreiding hydrogen bond method must be lj or morse')
        if self.search not in ('auto','all','cell'):raise ValueError('invalid hydrogen bond neighbor search')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('hydrogen bond weights require SpecialBonds')
        topology=SpecialBonds(self.bonds,(1.,)*3);table={};rows=[];count=9 if self.method=='lj' else 10
        for row in self.coefficients:
            if len(row) not in (count,count+1):raise ValueError('invalid Dreiding hydrogen bond coefficient count')
            key=tuple(map(particle_type,row[:3]))
            if key in table:raise ValueError('duplicate directed donor/acceptor/hydrogen types')
            radial=tuple(row[3:5 if self.method=='lj' else 6]);rest=row[5 if self.method=='lj' else 6:]
            power,inner,outer,angle=rest[:4];equilibrium=rest[4] if len(rest)>4 else pi
            for name,value in zip(('strength','sigma') if self.method=='lj' else ('depth','alpha','length'),radial):
                _number(value,'hydrogen bond '+name,nonnegative=name in ('strength','depth'),positive=name not in ('strength','depth'))
            if isinstance(power,bool) or not isinstance(power,Integral) or power<1:raise ValueError('hydrogen bond power must be a positive integer')
            _number(inner,'hydrogen bond inner cutoff',nonnegative=True);_number(outer,'hydrogen bond outer cutoff',positive=True)
            _number(angle,'hydrogen bond angle cutoff');_number(equilibrium,'hydrogen bond equilibrium angle')
            if inner>outer or not 0.<=angle<pi or not pi/2<=equilibrium<=pi:raise ValueError('invalid hydrogen bond cutoff or equilibrium angle range')
            radial=tuple(map(float,radial));params=(*radial,int(power),float(inner),float(outer),float(angle),pi-float(equilibrium))
            table[key]=params;rows.append((*key,*radial,int(power),float(inner),float(outer),float(angle),float(equilibrium)))
        if not table:raise ValueError('hydrogen bonds require at least one directed type assignment')
        object.__setattr__(self,'bonds',topology.bonds);object.__setattr__(self,'coefficients',tuple(rows))
        object.__setattr__(self,'_parameters',MappingProxyType(table));object.__setattr__(self,'cutoff',max(row[-3] for row in rows))

    def _radial(self,r,parameters):
        if self.method=='lj':
            epsilon,sigma=parameters[:2];power=(sigma/r)**2;fifth=power**5
            energy=epsilon*fifth*(5*power-6);derivative=60*epsilon*fifth*(1.-power)/r
        else:
            depth,alpha,length=parameters[:3];x=exp(-alpha*(r-length))
            energy=depth*x*(x-2.);derivative=2*depth*alpha*x*(1.-x)
        inner,outer=parameters[-4:-2]
        if r>inner:
            width=(outer-inner)*(outer+inner);t=(outer-r)*(outer+r)/width
            switch=t*t*(3.-2*t);slope=-12*r*t*(1.-t)/width
            derivative=derivative*switch+energy*slope;energy*=switch
        return energy,derivative

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)};adjacent=[[] for i in state.ids]
        for first,second in self.bonds:
            if first not in index or second not in index:raise ValueError('unknown hydrogen bond particle ID')
            i,j=index[first],index[second];adjacent[i].append(j);adjacent[j].append(i)
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        forces=[[0.,0.,0.] for i in state.ids];energies=[]
        try:
            for i,j,delta,squared in neighbor_pairs(state,self.cutoff,self.search):
                weight=_pair_weight(state,self.special_bonds,i,j,delta)
                if not weight:continue
                for donor,acceptor,arm in ((i,j,delta),(j,i,tuple(-x for x in delta))):
                    for hydrogen in adjacent[donor]:
                        if hydrogen==acceptor:continue
                        parameters=self._parameters.get((state.types[donor],state.types[acceptor],state.types[hydrogen]))
                        if parameters is None:continue
                        power,inner,outer,angle_cut,offset=parameters[-5:]
                        if not parameters[0] or squared>=outer*outer:continue
                        u,v=state.displacement(donor,hydrogen),state.displacement(acceptor,hydrogen)
                        ru,rv=hypot(*u),hypot(*v)
                        if not ru or not rv:raise ValueError('hydrogen bond angular arms must be nonzero')
                        eu,ev=tuple(x/ru for x in u),tuple(x/rv for x in v)
                        normal=_cross(eu,ev);sine=hypot(*normal);cosine=max(-1.,min(1.,fsum(a*b for a,b in zip(eu,ev))))
                        angle=atan2(sine,cosine)+offset
                        if not angle_cut<angle<2*pi-angle_cut:continue
                        radius=hypot(*arm)
                        if not radius:raise ValueError('hydrogen bond donor and acceptor overlap')
                        value,derivative=self._radial(radius,parameters)
                        c,s=(cos(angle),sin(angle)) if offset else (cosine,sine)
                        angular=c**power;dtheta=-value*power*c**(power-1)*s
                        if not sine:
                            if offset==pi/2 and power>=2:dtheta=0.
                            if dtheta:raise ValueError('offset hydrogen bond gradient is undefined at collinear arms')
                            fd=fa=(0.,)*3
                        else:
                            unit=tuple(x/sine for x in normal)
                            fd=tuple(-weight*dtheta*x/ru for x in _cross(eu,unit))
                            fa=tuple(-weight*dtheta*x/rv for x in _cross(unit,ev))
                        radial=tuple(-weight*derivative*angular*x/radius for x in arm)
                        energies.append(weight*value*angular)
                        for axis in range(3):
                            forces[donor][axis]+=fd[axis]+radial[axis]
                            forces[acceptor][axis]+=fa[axis]-radial[axis]
                            forces[hydrogen][axis]-=fd[axis]+fa[axis]
                        if tally is not None:
                            _add_outer(tally,u,fd);_add_outer(tally,v,fa);_add_outer(tally,arm,radial)
        except OverflowError as exc:raise ValueError('hydrogen bond energy or force exceeds the finite range') from exc
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):raise ValueError('hydrogen bond energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))

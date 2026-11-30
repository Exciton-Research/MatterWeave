"""Explicit three-water corrections with molecular periodic image stars."""

from dataclasses import dataclass
from itertools import combinations,product
from math import fsum,hypot,isfinite,log
from numbers import Integral

from .core import Evaluation,State,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs,image_pairs,_check_search
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_radial import _from_log


@dataclass(frozen=True)
class E3B(_VirialPotential):
    """E3B correction; each water row contains oxygen and two hydrogen IDs.

    Explicit parameters use the caller's consistent energy/length units.
    Defaults are the 2015 coefficients in kJ/mol and Angstrom. This correction
    must be combined with a base water force field for a complete water model.
    """
    waters: tuple
    ea: float = 150.
    eb: float = -1005.
    ec: float = 1880.
    e2: float = .453e6
    k3: float = 1.907
    k2: float = 4.872
    switch: float = 5.
    cutoff3: float = 5.2
    cutoff2: float = 5.2
    images: bool = False
    search: str = 'auto'
    max_images: int = 100000
    max_terms: int = 10000000

    def __post_init__(self):
        rows=tuple(tuple(row) for row in self.waters);ids=[]
        for row in rows:
            if len(row)!=3 or any(isinstance(i,bool) or not isinstance(i,Integral) or i<0 for i in row):
                raise ValueError('E3B waters require oxygen and two nonnegative integer hydrogen IDs')
            ids.extend(row)
        if len(ids)!=len(set(ids)):raise ValueError('E3B water rows must contain distinct particle IDs')
        object.__setattr__(self,'waters',tuple(tuple(map(int,row)) for row in rows))
        for name in ('ea','eb','ec','e2','k3','k2','switch','cutoff3','cutoff2'):
            _number(getattr(self,name),'E3B '+name,positive=name in ('cutoff3','cutoff2'),nonnegative=name in ('k3','k2','switch'))
            object.__setattr__(self,name,float(getattr(self,name)))
        if self.switch>self.cutoff3:raise ValueError('E3B switch must not exceed its three-body cutoff')
        if type(self.images) is not bool:raise ValueError('E3B images must be true or false')
        for name in ('max_images','max_terms'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,Integral) or value<=0:raise ValueError('E3B '+name+' must be a positive integer')
            object.__setattr__(self,name,int(value))
        _check_search(max(self.cutoff2,self.cutoff3),self.search)

    @staticmethod
    def waters_from_state(state,oxygen_type=1):
        """Infer source-style O, O+1, O+2 ID triples and validate their atoms."""
        oxygen_type=particle_type(oxygen_type)
        rows=tuple((i,i+1,i+2) for i,t in zip(state.ids,state.types) if t==oxygen_type)
        model=E3B(rows)
        model._indices(state)
        return model.waters

    @classmethod
    def from_preset(cls,waters,preset=2015,units='real',**overrides):
        """Use the literal LAMMPS 2011/2015 preset unit multipliers."""
        if isinstance(preset,bool) or not isinstance(preset,Integral) or preset not in (2011,2015):
            raise ValueError('E3B preset must be 2011 or 2015')
        scales={'real':(1/4.184,1.),'metal':(.103653271,1.),'si':(1.660578e-21,1e-10),'cgs':(1.660578e-14,1e-8)}
        if not isinstance(units,str) or units not in scales:raise ValueError('E3B preset units must be real, metal, si or cgs')
        energy,length=scales[units]
        strengths=(1745.7,-4565.,7606.8,2.349e6) if preset==2011 else (150.,-1005.,1880.,.453e6)
        params=dict(zip(('ea','eb','ec','e2'),(v*energy for v in strengths)))
        params.update(k3=1.907/length,k2=4.872/length,switch=5.*length,cutoff3=5.2*length,cutoff2=5.2*length)
        params.update(overrides)
        return cls(waters,**params)

    def _indices(self,state):
        lookup={i:k for k,i in enumerate(state.ids)}
        try:return tuple(tuple(lookup[i] for i in row) for row in self.waters)
        except KeyError as exc:raise ValueError('E3B water ID is absent from the system') from exc

    def _kernel(self,r):
        if r>=self.cutoff3:return None
        decay=-self.k3*r
        if r<=self.switch:return decay,decay+log(self.k3) if self.k3 else -float('inf')
        width=self.cutoff3-self.switch;u=(self.cutoff3-r)/width
        # Store logarithms so a small kernel multiplied by a large coefficient
        # does not vanish before the physical energy/force is formed.
        log_s=2*log(u)+log(3-2*u)
        slope=self.k3*u*(3-2*u)+6*(1-u)/width
        return decay+log_s,decay+log(u)+log(slope)

    def components(self,state):
        """Return the two-body, A, B and C energy contributions."""
        return dict(zip(('e2','ea','eb','ec'),self._compute(state,None)[1]))

    def _evaluate(self,state,tally):return self._compute(state,tally)[0]

    def _compute(self,state,tally):
        rows=self._indices(state);forces=[[0.,0.,0.] for _ in state.ids];energies=[[],[],[],[]]
        if not rows or not any((self.e2,self.ea,self.eb,self.ec)):
            return Evaluation(0.,tuple(map(tuple,forces))),(0.,)*4
        oxygens=State(tuple(range(len(rows))),(1.,)*len(rows),tuple(state.positions[row[0]] for row in rows),((0.,)*3,)*len(rows),state.cell)
        offsets=tuple(tuple(state.displacement(h,row[0]) for h in row[1:]) for row in rows)
        bound=max(self.cutoff2,self.cutoff3+max(hypot(*v) for pair in offsets for v in pair))
        if not isfinite(bound):raise ValueError('E3B molecular neighbor range exceeds the finite range')
        complete=self.images or getattr(state,'_sum_periodic_images',False)
        limit=min(self.max_images,getattr(state,'_image_limit',self.max_images))
        if complete:pairs=image_pairs(oxygens,bound,limit=limit,with_shifts=True)
        else:
            def nearest():
                for i,j,delta,squared in neighbor_pairs(oxygens,bound,self.search):
                    difference=tuple(a-b-d for a,b,d in zip(oxygens.positions[i],oxygens.positions[j],delta))
                    shift=tuple(round(v) for v in state.cell.fractional(difference)) if state.cell else (0,0,0)
                    yield i,j,delta,squared,shift
            pairs=nearest()
        acceptors=[[] for _ in rows];donors=[[[],[]] for _ in rows]

        def apply(i,j,delta,r,force):
            if not force:return
            if not r:raise ValueError('active E3B radial force is undefined at overlapping sites')
            addition=tuple(force*(d/r) for d in delta)
            if i!=j:
                for axis,value in enumerate(addition):forces[i][axis]+=value;forces[j][axis]-=value
            if tally is not None:_add_outer(tally,delta,addition)

        for i,j,delta,squared,shift in pairs:
            r=hypot(*delta)
            if self.e2 and r<self.cutoff2:
                sign=1 if self.e2>0 else -1;value=log(abs(self.e2))-self.k2*r
                energies[0].append(_from_log(sign,value))
                if self.k2:apply(rows[i][0],rows[j][0],delta,r,_from_log(sign,value+log(self.k2)))
            if not any((self.ea,self.eb,self.ec)):continue
            reverse=tuple(-v for v in shift)
            for a,b,d,n in ((i,j,delta,shift),(j,i,tuple(-v for v in delta),reverse)):
                for h,offset in enumerate(offsets[b]):
                    leg=tuple(x-y for x,y in zip(d,offset));distance=hypot(*leg);kernel=self._kernel(distance)
                    if kernel is None:continue
                    edge=(rows[a][0],rows[b][h+1],leg,distance,*kernel)
                    acceptors[a].append(((b,n),edge))
                    donors[b][h].append(((a,tuple(-v for v in n)),edge))
        count=0

        def term(first,second,coefficient,component):
            nonlocal count
            count+=1
            if count>self.max_terms:raise ValueError('E3B term count exceeds max_terms; increase it explicitly')
            sign=1 if coefficient>0 else -1;scale=log(abs(coefficient))
            energies[component].append(_from_log(sign,scale+first[4]+second[4]))
            apply(*first[:4],_from_log(sign,scale+first[5]+second[4]))
            apply(*second[:4],_from_log(sign,scale+first[4]+second[5]))

        # Different neighbor tokens mean different physical waters, including
        # translated copies. Products avoid subtracting nearly equal star sums.
        for i in range(len(rows)):
            if self.ea:
                for (a,first),(b,second) in product(*donors[i]):
                    if a!=b:term(first,second,self.ea,1)
            if self.eb:
                for (a,first),(b,second) in product(acceptors[i],donors[i][0]+donors[i][1]):
                    if a!=b:term(first,second,self.eb,2)
            if self.ec:
                for (a,first),(b,second) in combinations(acceptors[i],2):
                    if a!=b:term(first,second,self.ec,3)
        values=tuple(fsum(part) for part in energies)
        return Evaluation(fsum(values),tuple(map(tuple,forces))),values

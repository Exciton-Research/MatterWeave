"""Minimum-based N-M wells and conservative split-core LJ tails."""

from dataclasses import dataclass,field

from .interactions import _RadialPair,_number
from .special_radial import Pirani,_normalize


@dataclass(frozen=True)
class NMPair(_RadialPair):
    """epsilon/(n-m)*(m*(length/r)^n-n*(length/r)^m).

    The equal-power limit is retained. Length locates the minimum, unlike
    the zero-crossing sigma of Mie. Molecular weights use the LJ channel.
    """
    epsilon: float = .2
    length: float = 1.1
    repulsive: float = 12.
    attractive: float = 6.
    cutoff: float = 3.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    _kernel: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self._validate();_number(self.epsilon,'N-M well depth',nonnegative=True)
        for name in ('length','repulsive','attractive'):_number(getattr(self,name),'N-M '+name,positive=True)
        _normalize(self,('epsilon','length','repulsive','attractive','cutoff'))
        object.__setattr__(self,'_kernel',Pirani(0.,self.repulsive,self.attractive,self.length,self.epsilon,self.cutoff))

    def radial(self,r):return self._kernel.radial(r)


@dataclass(frozen=True)
class SplitNMPair(NMPair):
    """N-M below the common minimum, normalized 12-6 LJ above it.

    Both pieces have value -epsilon and zero slope at length. Cutoff
    shifts apply to this entire continuous potential.
    """
    length: float = 2**(1/6)
    _tail: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self,'_tail',Pirani(0.,12.,6.,self.length,self.epsilon,self.cutoff))

    def radial(self,r):return (self._kernel if r<self.length else self._tail).radial(r)

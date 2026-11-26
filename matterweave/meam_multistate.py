"""Native multi-state MEAM with additional subtractive angular-density channels."""

from dataclasses import dataclass
from math import exp

from .meam import MEAM,_library,_number
from .meam_reference import _Parameters


def _conventional(row):
    return row[:10]+row[13:20]+row[23:25]


def _multistate_library(rows):
    normalized = []
    for row in rows:
        if len(row) != 25:
            raise ValueError('MS-MEAM library entries require 25 columns')
        entry = tuple(row[:2])+tuple(_number(v) for v in row[2:])
        if any(v < 0. for v in entry[10:13]):
            raise ValueError('MS-MEAM secondary beta values must be nonnegative')
        normalized.append(entry)
    _library(tuple(_conventional(row) for row in normalized))
    return tuple(normalized)


class _MultistateParameters(_Parameters):
    multistate = True

    def __init__(self,library,records):
        self.beta_m = [row[10:13] for row in library]
        self.t_m = [row[20:23] for row in library]
        super().__init__(tuple(_conventional(row) for row in library),records)

    def radial(self,r,a):
        values = super().radial(r,a)
        scaled = r/self.p('re',a,a)-1.
        return values+[self.rho0[a]*exp(-beta*scaled) for beta in self.beta_m[a]]

    def decay(self,a,k):
        beta = self.beta[a][k] if k < 4 else self.beta_m[a][k-4]
        return beta/self.p('re',a,a)

    def reference_radial(self,r,a):
        values = super().radial(r,a)
        return values[:1]+[t*x for t,x in zip(self.t[a],values[1:])]

    def densities(self,r,a,b):
        first,second,ra,rb = super().densities(r,a,b)
        # These reference presets in the conventional MS-MEAM parameter
        # convention retain only their primary angular channels. Actual
        # atomic densities always include both channels for every geometry.
        if self.p('lattce',a,b) in ('ch4','lin','zig','tri'):
            return first+[0.,0.,0.],second+[0.,0.,0.],ra,rb
        ma = [0.]+[t*x for t,x in zip(self.t_m[a],self.radial(r,a)[4:])]
        mb = [0.]+[t*x for t,x in zip(self.t_m[b],self.radial(r,b)[4:])]
        minus_a,minus_b = self.density_moments(a,b,ma,mb,weighted=True)
        return first+minus_a[1:],second+minus_b[1:],ra,rb

    def reference_gamma(self,density,t):
        return (sum(density[1:4])-sum(density[4:7]))/density[0]**2 if density[0] >= 1e-14 else 0.


@dataclass(frozen=True)
class MSMEAM(MEAM):
    """MS-MEAM using conventional parameter records and 25-column libraries.

    The primary and secondary density amplitudes carry their own t weights;
    the angular invariants enter as a difference of squared moment norms.
    """

    _columns = 25
    _read_library = staticmethod(_multistate_library)
    _parameter_class = _MultistateParameters

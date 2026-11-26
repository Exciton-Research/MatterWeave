"""Hydrocarbon bond-order spline knots and stable tensor-Hermite evaluation."""

from itertools import product
from math import floor

from .differentiation import compose,value


class _Hermite:
    """Unit-grid cubic patches with prescribed first and zero mixed derivatives."""

    def __init__(self,dimensions,values,derivatives=None):
        self.dimensions = dimensions
        self.values = values
        self.derivatives = derivatives or [{} for _ in dimensions]

    def at(self,coordinates,domain):
        v = [min(max(value(x),lo),hi) for x,(lo,hi) in zip(coordinates,domain)]
        cells = [min(floor(x),n-2) for x,n in zip(v,self.dimensions)]
        basis = []
        for x,cell in zip(v,cells):
            t = x-cell
            basis.append((((1.-t)**2*(1.+2.*t),t*t*(3.-2.*t)),
                          (t*(1.-t)**2,t*t*(t-1.)),
                          (6.*t*(t-1.),6.*t*(1.-t)),
                          (1.-4.*t+3.*t*t,3.*t*t-2.*t)))
        result,gradient = 0.,[0.]*len(v)
        for corner in product((0,1),repeat=len(v)):
            knot = tuple(c+b for c,b in zip(cells,corner))
            amplitudes = [self.values.get(knot,0.)]+[d.get(knot,0.) for d in self.derivatives]
            for term,amplitude in enumerate(amplitudes):
                if amplitude == 0.:
                    continue
                factors = [basis[a][1 if term == a+1 else 0][b] for a,b in enumerate(corner)]
                multiplier = amplitude
                for f in factors:
                    multiplier *= f
                result += multiplier
                for axis in range(len(v)):
                    d = amplitude*basis[axis][3 if term == axis+1 else 2][corner[axis]]
                    for a,f in enumerate(factors):
                        if a != axis:
                            d *= f
                    gradient[axis] += d
        for axis,(x,(lo,hi)) in enumerate(zip(coordinates,domain)):
            if value(x) < lo or value(x) > hi:
                gradient[axis] = 0.
        return compose(result,coordinates,gradient)


def _flatten(values):
    for j in range(4):
        for k in range(1,10):
            values[4,j,k] = values.get((3,j,k),0.)
    for i in range(4):
        for j in range(i+1,5):
            for k in range(1,10):
                values[i,j,k] = values.get((j,i,k),0.)
    for k in range(1,10):
        values[4,4,k] = values.get((3,4,k),0.)


def presets(rebo=True):
    pcc = {(0,2):-.00050,(0,3):.0161253646,(1,1):-.010960,(1,2):.00632624824,
           (2,0):-.0276030,(2,1):.00317953083}
    if rebo:
        pcc.update({(0,2):.007860700254745,(0,3):.016125364564267,(1,1):.003026697473481,
                    (1,2):.006326248241119,(2,0):0.,(2,1):.003179530830731})
    pch = {(0,1):.209336732825038,(0,2):-.064449615432525,(0,3):-.303927546346162,
           (1,0):.010,(1,1):-.125123400628709,(1,2):-.298905245783,
           (2,0):-.1220421462782555,(2,1):-.3005291724067579,(3,0):-.307584705066}
    cc = {}
    for k in range(3,10):
        cc[0,0,k] = .0049586079
    for i,j in ((1,0),(0,1)):
        cc[i,j,1] = .021693495
        for k in range(2,10):
            cc[i,j,k] = .0049586079
    cc.update({(1,1,1):.05250,(1,1,2):-.002088750})
    for k in range(3,10):
        cc[1,1,k] = -.00804280
    for i,j in ((2,0),(0,2)):
        cc[i,j,1],cc[i,j,2] = .024698831850,-.00597133450
        for k in range(3,10):
            cc[i,j,k] = .0049586079
    for i,j in ((2,1),(1,2)):
        for k,f in enumerate((.00482478490,.015,-.010,-.01168893870,-.013377877400,-.015066816000),1):
            cc[i,j,k] = f
        for k in range(7,10):
            cc[i,j,k] = -.015066816000
    for k,f in enumerate((.047224785,.011,.019852935,.0165441125,.013235290,.00992646749999,.006617644999,.0033088225),1):
        cc[2,2,k] = f
    for i,j in ((3,0),(0,3)):
        cc[i,j,1] = cc[i,j,2] = -.05989946750
        for k in range(3,10):
            cc[i,j,k] = .0049586079
    for i,j in ((3,1),(1,3)):
        for k in range(2,10):
            cc[i,j,k] = -.0624183760
    for i,j in ((3,2),(2,3)):
        for k in range(1,10):
            cc[i,j,k] = -.02235469150
    dx,dy,dz = {},{},{}
    for k in (1,5,6,7,8,9):
        dx[2,1,k] = dy[1,2,k] = -.026250 if k == 1 else -.0271880
    dx[1,3,2] = dy[3,1,2] = .0187723882
    for k in range(2,10):
        dx[2,3,k] = dy[3,2,k] = .031209
    dz[1,1,2] = -.0302715
    for k in (4,5):
        dz[2,1,k] = dz[1,2,k] = -.0100220
    for k in range(4,9):
        dz[2,2,k] = -.0033090
    _flatten(cc)
    ch = {(1,1,1):-.05,(1,1,2):-.05,(1,1,3):-.30}
    for k in range(4,10):
        ch[1,1,k] = -.05
    for k in range(5,10):
        ch[2,0,k] = ch[0,2,k] = -.004523893758064
    for k in (2,3):
        ch[2,1,k] = ch[1,2,k] = -.25
    for i,j in ((3,1),(1,3)):
        ch[i,j,1] = -.10
        ch[i,j,2] = ch[i,j,3] = -.125
        for k in range(4,10):
            ch[i,j,k] = -.10
    _flatten(ch)
    torsion = {(2,2,1):-.035140}
    torsion.update({(2,2,k):-.0040480 for k in range(2,10)})
    return (_Hermite((5,5),pcc),_Hermite((5,5),pch),
            _Hermite((5,5,10),cc,[dx,dy,dz]),_Hermite((5,5,10),ch),
            _Hermite((5,5,10),{(1,1,1):.124915958}),_Hermite((5,5,10),torsion))

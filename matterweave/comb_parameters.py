"""Second-generation COMB element-triplet records and derived charge factors."""

from math import isfinite,log,sqrt
from pathlib import Path

from .interactions import _number


FIELDS=tuple(('powerm c d h powern beta lam21 lam22 bigb1 bigb2 bigr bigd lam11 lam12 biga1 biga2 '
    'plp1 plp3 plp6 a123 aconf addrep romigb romigc romigd romiga QL1 QU1 DL1 DU1 QL2 QU2 DL2 DU2 '
    'chi dj dk dl dm esm1 cmn1 cml1 cmn2 cml2 coulcut hfocor').split())


def read_records(path):
    words=[word for line in Path(path).read_text(encoding='ascii').splitlines()
           for word in line.partition('#')[0].split()]
    if not words or len(words)%49:
        raise ValueError('COMB files require three elements and 46 coefficients per record')
    records=[]
    for i in range(0,len(words),49):
        records.append(tuple(words[i:i+3])+tuple(float(x.replace('D','e').replace('d','e')) for x in words[i+3:i+49]))
    return tuple(records)


class Parameters:
    def __init__(self,key,row,reduced):
        if len(row)!=46:
            raise ValueError('COMB triplets require 46 numerical coefficients')
        for name,x in zip(FIELDS,row):
            _number(x,'COMB '+name)
            setattr(self,name,float(x))
        if self.powerm not in (1.,3.) or self.powern<=0:
            raise ValueError('COMB requires m equal to 1 or 3 and a positive bond exponent')
        for name in ('c','d','beta','lam11','lam12','lam21','lam22','biga1','biga2','bigb1','bigb2',
            'bigr','bigd','plp1','plp3','plp6','aconf','addrep','romigb','romigc','romigd','romiga','chi'):
            _number(getattr(self,name),'COMB '+name,nonnegative=True)
        if self.c and not self.d:
            raise ValueError('COMB nonzero angular c requires positive d')
        if self.bigd>self.bigr or self.a123>360 or self.esm1<=0 or self.coulcut<=0:
            raise ValueError('COMB requires valid cutoff widths, angle, Slater exponent and Coulomb cutoff')
        if self.lam11<self.lam21 or self.lam12<self.lam22 or self.biga1<self.bigb1 or self.biga2<self.bigb2:
            raise ValueError('COMB repulsive exponents/amplitudes must not be below their attractive values')
        self.short=self.bigr+self.bigd
        self.bound=self.short*(sqrt(.65) if key[0]==key[1]==key[2] and key[0] in reduced else 1.)
        self.rlm1=.5*(self.lam11+self.lam12)*self.romigc
        self.rlm2=.5*(self.lam21+self.lam22)*self.romigd
        self.lc1=-log(2*self.powern*1e-16)/self.powern
        self.lc2=-log(2*self.powern*1e-8)/self.powern
        for side in (1,2):
            low,high,dl,du=(getattr(self,name+str(side)) for name in ('QL','QU','DL','DU'))
            if not low<0<high or not du<0<dl:
                raise ValueError('COMB charge-shape bounds require QL<0<QU and DU<0<DL')
            q0=.5*(high+low);width=.5*(high-low)
            aB=1/(1-abs(q0/width)**10)
            nD=log(du/(du-dl))/log(high/(high-low))
            bD=(dl-du)**(1/nD)/(high-low)
            for name,x in (('Qo',q0),('aB',aB),('bB',abs(aB)**.1/width),('nD',nD),('bD',bD)):
                if not isfinite(x):raise ValueError('COMB charge-shape factors exceed the finite range')
                setattr(self,name+str(side),x)

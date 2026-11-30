"""Third-generation COMB element-triplet coefficients and charge factors."""

from math import isfinite,log
from pathlib import Path

from .interactions import _number


FIELDS=tuple(('ielementgp jelementgp kelementgp ang_flag pcn_flag rad_flag tor_flag vdwflag powerm '
    'veps vsig paaa pbbb lami alfi powern QL QU DL DU qmin qmax chi dj dk dl esm cmn1 cmn2 pcmn1 pcmn2 '
    'coulcut polz curl curlcut1 curlcut2 curl0 alpha1 bigB1 alpha2 bigB2 alpha3 bigB3 lambda bigA beta '
    'bigr bigd pcos6 pcos5 pcos4 pcos3 pcos2 pcos1 pcos0 pcna pcnb pcnc pcnd p6p0 p6p1 p6p2 p6p3 '
    'p6p4 p6p5 p6p6 ptork1 ptork2 addrepr addrep pcross').split())


def read_records(path):
    words=[word for line in Path(path).read_text(encoding='ascii').splitlines()
           for word in line.partition('#')[0].split()]
    if not words or len(words)%74:raise ValueError('COMB3 files require three elements and 71 coefficients per record')
    return tuple(tuple(words[i:i+3])+tuple(float(v.replace('D','e').replace('d','e')) for v in words[i+3:i+74])
                 for i in range(0,len(words),74))


class Parameters:
    def __init__(self,key,row):
        if len(row)!=len(FIELDS):raise ValueError('COMB3 triplets require 71 numerical coefficients')
        for name,x in zip(FIELDS,row):
            _number(x,'COMB3 '+name);setattr(self,name,float(x))
        for name in ('ielementgp','jelementgp','kelementgp'):
            if getattr(self,name) not in (1.,2.,3.):raise ValueError('COMB3 element groups must be 1, 2 or 3')
        for name,allowed in (('ang_flag',(0.,1.,2.)),('pcn_flag',tuple(map(float,range(5)))),
                ('rad_flag',tuple(map(float,range(4)))),('tor_flag',(-1.,0.,1.))):
            if getattr(self,name) not in allowed:raise ValueError('unsupported COMB3 '+name)
        if self.powerm<1 or self.powerm!=int(self.powerm) or self.powern<=0:
            raise ValueError('COMB3 requires positive bond exponents and a positive integer radial power')
        for name in ('veps','vsig','bigA','bigB1','bigB2','bigB3','lambda','alpha1','alpha2','alpha3',
                'beta','bigr','bigd','vdwflag','addrepr','pcross','pcmn1','pcmn2'):
            _number(getattr(self,name),'COMB3 '+name,nonnegative=True)
        if self.bigd>self.bigr or self.bigr+self.bigd<=0 or self.coulcut<=0 or self.esm<=0:
            raise ValueError('COMB3 requires valid short/Coulomb cutoffs and a positive Slater exponent')
        if self.qmin>self.qmax:raise ValueError('COMB3 soft charge bounds must be ordered')
        if not self.QL<0<self.QU or not self.DU<0<self.DL:
            raise ValueError('COMB3 charge shapes require QL<0<QU and DU<0<DL')
        self.short=self.bigr+self.bigd
        self.Qo=.5*(self.QU+self.QL);width=.5*(self.QU-self.QL)
        self.aB=1/(1-abs(self.Qo/width)**10)
        self.bB=abs(self.aB)**.1/width
        self.nD=log(self.DU/(self.DU-self.DL))/log(self.QU/(self.QU-self.QL))
        self.bD=(self.DL-self.DU)**(1/self.nD)/(self.QU-self.QL)
        if not all(isfinite(v) for v in (self.aB,self.bB,self.nD,self.bD)):
            raise ValueError('COMB3 charge-shape factors exceed the finite range')
        self.key=key

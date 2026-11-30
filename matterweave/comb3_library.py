"""Embedded C/O/H angular and tricubic library records for pinned COMB3."""

from itertools import product
from math import floor,fsum,isfinite
from pathlib import Path
from types import MappingProxyType

from .differentiation import compose,value


def read_library(path):
    return tuple(tuple(float(x.replace('D','e').replace('d','e')) for x in line.partition('#')[0].split())
        for line in Path(path).read_text(encoding='ascii').splitlines() if line.partition('#')[0].strip())


class Library:
    def __init__(self,records):
        records=tuple(tuple(row) for row in records)
        if any(isinstance(x,bool) for row in records for x in row):
            raise ValueError('COMB3 library records require numbers rather than true/false values')
        self.records=tuple(tuple(map(float,row)) for row in records)
        if not all(isfinite(x) for row in self.records for x in row):
            raise ValueError('COMB3 library requires finite numerical records')
        rows=iter(self.records)
        def take(n):
            try:row=next(rows)
            except StopIteration as exc:raise ValueError('incomplete COMB3 library') from exc
            if len(row)!=n:raise ValueError('invalid COMB3 library record length')
            return row
        self.cutoffs=take(6);self.ch=take(7)
        if take(3)!=(4.,3.,1.) or take(3)!=(4.,4.,4.) or take(3)!=(4.,4.,11.):
            raise ValueError('COMB3 library requires the pinned 4/3/1 spline families and 4/4/11 grid')
        limits=[]
        for i in range(4):
            row=take(4)
            if row[0]!=i+1 or row[1]<0:raise ValueError('invalid COMB3 coordination limit record')
            limits.append(row[1:])
        self.limits=tuple(limits)
        count=take(1)[0]
        if count!=int(count) or not 2<=count<=100000:
            raise ValueError('COMB3 angular library requires a bounded positive grid count')
        self.ntab=int(count);angular=[]
        for i in range(self.ntab+1):
            row=take(4)
            if row[0]!=i+1:raise ValueError('COMB3 angular library indices must be complete and ordered')
            angular.append(row[1:])
        self.angular=tuple(angular)
        tables={};nodes={}
        for name,families,maximum,origin in (('coord',4,(4,4,4),0),('radical',3,(4,4,11),1),('torsion',1,(4,4,11),1)):
            nodal={};cubic={}
            shape=tuple(n+1 if a<2 or not origin else n for a,n in enumerate(maximum))
            for _ in range(families*shape[0]*shape[1]*shape[2]):
                row=take(8);key=tuple(int(x) for x in row[:4])
                if tuple(map(float,key))!=row[:4] or key in nodal:
                    raise ValueError('invalid or duplicate COMB3 '+name+' node')
                f,x,y,z=key
                if not (1<=f<=families and 0<=x<=4 and 0<=y<=4 and origin<=z<=maximum[2]):
                    raise ValueError('COMB3 '+name+' node lies outside its grid')
                nodal[key]=row[4:]
            nz=maximum[2]-origin
            for _ in range(families*4*4*nz):
                row=take(4);key=tuple(int(x) for x in row)
                if tuple(map(float,key))!=row or key in cubic:
                    raise ValueError('invalid or duplicate COMB3 '+name+' cubic cell')
                f,x,y,z=key
                if not (1<=f<=families and 0<=x<4 and 0<=y<4 and origin<=z<maximum[2]):
                    raise ValueError('COMB3 '+name+' cubic cell lies outside its grid')
                cubic[key]=take(32)+take(32)
            nodes[name]=MappingProxyType(nodal);tables[name]=MappingProxyType(cubic)
        if next(rows,None) is not None:raise ValueError('unexpected data after COMB3 library')
        self.nodes=MappingProxyType(nodes);self.tables=MappingProxyType(tables)
        for lo,hi in zip(self.cutoffs[::2],self.cutoffs[1::2]):
            if not lo<hi:raise ValueError('COMB3 coordination cutoff windows must increase')

    def angle(self,cosine):
        position=(value(cosine)+1)*self.ntab/2
        k=max(0,min(self.ntab-1,floor(position)));fraction=position-k
        first,last=self.angular[k][0],self.angular[k+1][0]
        return compose(first+fraction*(last-first),(cosine,),((last-first)*self.ntab/2,))

    def cubic(self,name,family,x,y,z):
        values=tuple(map(value,(x,y,z)));origin=0 if name=='coord' else 1
        upper=(3,3,3 if not origin else 10)
        indices=tuple(max(0 if a<2 else origin,min(upper[a],floor(v+1e-12))) for a,v in enumerate(values))
        coefficients=self.tables[name][(int(family),*indices)]
        powers=tuple((1.,v,v*v,v*v*v) for v in values)
        terms=[];partials=[[],[],[]]
        for c,exponents in zip(coefficients,product(range(4),repeat=3)):
            if not c:continue
            terms.append(c*powers[0][exponents[0]]*powers[1][exponents[1]]*powers[2][exponents[2]])
            for axis,p in enumerate(exponents):
                if p:
                    e=list(exponents);e[axis]-=1
                    partials[axis].append(c*p*powers[0][e[0]]*powers[1][e[1]]*powers[2][e[2]])
        return compose(fsum(terms),(x,y,z),tuple(map(fsum,partials)))

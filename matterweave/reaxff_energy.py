"""ReaxFF corrected bond orders and complete geometry-dependent energy terms."""

from itertools import combinations
from math import acos,exp as real_exp,fsum,sqrt as real_sqrt

from .differentiation import Scalar,clamp,compose,cross,dot,exp,reverse,sqrt,value
from .neighbors import neighbor_pairs
from .acks2 import softness_pair


COULOMB = 332.06371
POLARIZATION = 23.02


def _sum(terms):
    return compose(fsum(value(x) for x in terms),terms,(1. for _ in terms))


def _log(x):
    from math import log
    return compose(log(value(x)),(x,),(1./value(x),))


def _angle(cosine):
    x = clamp(cosine,-1.,1.)
    return compose(acos(value(x)),(x,),(-1./max(1e-5,real_sqrt(max(0.,1.-value(x)**2))),))


def taper(p,r):
    lo,hi = p.g[11:13]
    t = (r-lo)/(hi-lo)
    # The seventh-order reference taper is evaluated as its polynomial,
    # including below a nonzero lower taper radius.
    result = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
    derivative = -140.*t**3*(1.-t)**3/(hi-lo)
    return result,derivative


def nonbonded(p,r,a,b,qi,qj):
    pair = p.pairs[a][b]
    if p.vdw_type in (1,3):
        exponent = p.g[28]
        f = (r**exponent+pair['gamma_w']**-exponent)**(1./exponent)
        df = r**(exponent-1.)*f**(1.-exponent)
    else:
        f,df = r,1.
    x = real_exp(.5*pair['alpha']*(1.-f/pair['r_vdW']))
    vdw = pair['D']*x*(x-2.)
    derivative = pair['D']*pair['alpha']/pair['r_vdW']*(x-x*x)*df
    if p.vdw_type in (2,3):
        core = pair['ecore']*real_exp(pair['acore']*(1.-r/pair['rcore']))
        vdw += core
        derivative -= pair['acore']/pair['rcore']*core
        if p.lgvdw:
            denominator = r**6+pair['lgre']**6
            vdw -= pair['lgcij']/denominator
            derivative += 6.*pair['lgcij']*r**5/denominator**2
    fc,dfc = taper(p,r)
    shield = (r**3+pair['gamma'])**(1./3.)
    coupling = COULOMB*qi*qj
    return (fc*vdw,dfc*vdw+fc*derivative,
            coupling*fc/shield,coupling*(dfc/shield-fc*r*r/shield**4))


class Environment:
    def __init__(self,state,labels,parameters,effective_potentials=None):
        self.state,self.labels,self.p = state,labels,parameters
        self.effective_potentials = effective_potentials
        self.tape,self.leaves,self.pairs = [],[],[]
        self.vectors,self.radii,self.bonds = {},{},{}
        self.neighbors = [[] for _ in state.ids]
        self.active = [i for i,a in enumerate(labels) if a is not None]
        prime = [0. for _ in state.ids]
        cut = self.bo_cut = .01*parameters.g[29]
        for i,j,delta,squared in neighbor_pairs(state,parameters.g[12]):
            a,b = labels[i],labels[j]
            if a is None or b is None:
                continue
            if squared == 0.:
                raise ValueError('ReaxFF does not allow overlapping included atoms')
            vector = tuple(Scalar(x,self.tape) for x in delta)
            distance = real_sqrt(squared)
            r = compose(distance,vector,tuple(x/distance for x in delta))
            self.leaves.append((i,j,delta,vector))
            self.vectors[i,j],self.radii[i,j],self.radii[j,i] = vector,r,r
            self.pairs.append((i,j,r))
            if distance > parameters.bond_cutoff:
                continue
            ai,aj,pair = parameters.atoms[a],parameters.atoms[b],parameters.pairs[a][b]
            sigma = (1.+cut)*exp(pair['p_bo1']*(r/pair['r_s'])**pair['p_bo2']) if ai['r_s'] > 0. and aj['r_s'] > 0. else 0.
            first = exp(pair['p_bo3']*(r/pair['r_p'])**pair['p_bo4']) if ai['r_pi'] > 0. and aj['r_pi'] > 0. else 0.
            second = exp(pair['p_bo5']*(r/pair['r_pp'])**pair['p_bo6']) if ai['r_pi_pi'] > 0. and aj['r_pi_pi'] > 0. else 0.
            raw = sigma+first+second
            if value(raw) >= cut:
                total,sigma = raw-cut,sigma-cut
                self.bonds[i,j] = (total,sigma,first,second)
                prime[i] += total
                prime[j] += total
                self.neighbors[i].append(j)
                self.neighbors[j].append(i)
        delta_prime = [prime[i]-parameters.atoms[labels[i]]['valency'] if labels[i] is not None else 0. for i in range(len(state.ids))]
        delta_prime_boc = [prime[i]-parameters.atoms[labels[i]]['valency_val'] if labels[i] is not None else 0. for i in range(len(state.ids))]
        self.total = [0. for _ in state.ids]
        for (i,j),raw in tuple(self.bonds.items()):
            a,b = parameters.atoms[labels[i]],parameters.atoms[labels[j]]
            pair = parameters.pairs[labels[i]][labels[j]]
            total,sigma,first,second = raw
            if pair['ovc'] >= .001 or pair['v13cor'] >= .001:
                f1 = 1.
                if pair['ovc'] >= .001:
                    e1i,e1j = exp(-parameters.g[0]*delta_prime[i]),exp(-parameters.g[0]*delta_prime[j])
                    e2i,e2j = exp(-parameters.g[1]*delta_prime[i]),exp(-parameters.g[1]*delta_prime[j])
                    f2 = e1i+e1j
                    f3 = -_log(.5*(e2i+e2j))/parameters.g[1]
                    f1 = .5*((a['valency']+f2)/(a['valency']+f2+f3)+(b['valency']+f2)/(b['valency']+f2+f3))
                f4,f5 = 1.,1.
                if pair['v13cor'] >= .001:
                    f4 = 1./(1.+exp(-(pair['p_boc4']*total*total-delta_prime_boc[i])*pair['p_boc3']+pair['p_boc5']))
                    f5 = 1./(1.+exp(-(pair['p_boc4']*total*total-delta_prime_boc[j])*pair['p_boc3']+pair['p_boc5']))
                correction = f1*f4*f5
                total,first,second = total*correction,first*correction*f1,second*correction*f1
                sigma = total-first-second
            corrected = tuple(x if value(x) >= 1e-10 else 0. for x in (total,sigma,first,second))
            self.bonds[i,j] = self.bonds[j,i] = corrected
            self.total[i] += corrected[0]
            self.total[j] += corrected[0]
        self.delta,self.delta_boc,self.delta_val,self.lone,self.lone_temp,self.vlpex = ([] for _ in range(6))
        for i in range(len(state.ids)):
            if labels[i] is None:
                for array in (self.delta,self.delta_boc,self.delta_val,self.lone,self.lone_temp,self.vlpex):
                    array.append(0.)
                continue
            a = parameters.atoms[labels[i]]
            total = self.total[i]
            self.delta.append(total-a['valency'])
            self.delta_boc.append(total-a['valency_boc'])
            self.delta_val.append(total-a['valency_val'])
            electrons = total-a['valency_e']
            integer = int(value(electrons)/2.)
            remainder = electrons-2.*integer
            lone = exp(-parameters.g[15]*(2.+remainder)**2)-integer
            self.vlpex.append(remainder)
            self.lone.append(lone)
            self.lone_temp.append(a['nlp_opt'] if a['mass'] > 21. else lone)

    def vector(self,i,j):
        if (i,j) not in self.vectors:
            self.vectors[i,j] = tuple(-x for x in self.vectors[j,i])
        return self.vectors[i,j]

    def bond_energy(self):
        terms = []
        p,g = self.p,self.p.g
        for i,j in tuple(self.bonds):
            if i > j:
                continue
            a,b = p.atoms[self.labels[i]],p.atoms[self.labels[j]]
            pair = p.pairs[self.labels[i]][self.labels[j]]
            bo,sigma,first,second = self.bonds[i,j]
            power = sigma**pair['p_be2'] if value(sigma) != 0. else 0.
            terms.append(-pair['De_s']*sigma*exp(pair['p_be1']*(1.-power))-pair['De_p']*first-pair['De_pp']*second)
            if value(bo) >= 1. and (int(g[37]) == 2 or {a['mass'],b['mass']} == {12.,15.999}):
                triple = g[10]*exp(-g[7]*(bo-2.5)**2)/(1.+25.*exp(g[4]*(self.delta[i]+self.delta[j])))
                triple *= exp(-g[3]*(self.total[i]-bo))+exp(-g[3]*(self.total[j]-bo))
                terms.append(triple)
        return _sum(terms)

    def atomic_energy(self):
        p,g = self.p,self.p.g
        lone_energy,over_energy,under_energy = [],[],[]
        for i in self.active:
            a = p.atoms[self.labels[i]]
            deficit = a['nlp_opt']-self.lone[i]
            if self.neighbors[i] or p.enobonds:
                lone_energy.append(a['p_lp2']*deficit/(1.+exp(-75.*deficit)))
            if g[5] > .001 and a['name'] == 'C':
                for j in self.neighbors[i]:
                    if p.atoms[self.labels[j]]['name'] == 'C':
                        excess = self.bonds[i,j][0]-self.delta[i]-.04*self.delta[i]**4
                        if value(excess) > 3.:
                            lone_energy.append(g[5]*(excess-3.)**2)
            first_row = 0. if a['mass'] > 21. else 1.
            weighted,pi_weighted = 0.,0.
            for j in self.neighbors[i]:
                pair = p.pairs[self.labels[i]][self.labels[j]]
                b = p.atoms[self.labels[j]]
                bo,_,first,second = self.bonds[i,j]
                weighted += pair['p_ovun1']*pair['De_s']*bo
                pi_weighted += (self.delta[j]-first_row*(b['nlp_opt']-self.lone_temp[j]))*(first+second)
            corrected = self.delta[i]-first_row*(a['nlp_opt']-self.lone_temp[i])/(1.+g[32]*exp(g[31]*pi_weighted))
            over_energy.append(weighted*corrected/(corrected+a['valency']+1e-8)/(1.+exp(a['p_ovun2']*corrected)))
            if self.neighbors[i] or p.enobonds:
                under_energy.append(-a['p_ovun5']*(1.-exp(g[6]*corrected))/(1.+exp(-a['p_ovun2']*corrected))/(1.+g[8]*exp(g[9]*pi_weighted)))
        return _sum(lone_energy),_sum(over_energy),_sum(under_energy)

    def angle_energy(self):
        p,g = self.p,self.p.g
        angle_energy,penalty,conjugation = [],[],[]
        for j in self.active:
            a = p.atoms[self.labels[j]]
            pi_sum,product = 0.,1.
            for neighbor in self.neighbors[j]:
                bo,_,first,second = self.bonds[j,neighbor]
                pi_sum += first+second
                product *= exp(-bo**8)
            adjusted_lone = 0. if value(self.vlpex[j]) >= 0. else self.lone[j]
            sbo = pi_sum+(1.-product)*(-self.delta_boc[j]-g[33]*adjusted_lone)
            x = value(sbo)
            sbo2 = 0. if x <= 0. else sbo**g[16] if x <= 1. else 2.-(2.-sbo)**g[16] if x < 2. else 2.
            for i,k in combinations(self.neighbors[j],2):
                first,second = self.bonds[j,i][0],self.bonds[j,k][0]
                if min(value(first),value(second)) <= p.angle_cutoff or value(first*second) <= p.angle_product_cutoff:
                    continue
                first,second = first-p.angle_cutoff,second-p.angle_cutoff
                entries = p.angles.get((self.labels[i],self.labels[j],self.labels[k]),())
                if not entries:
                    continue
                cosine = clamp(dot(self.vector(j,i),self.vector(j,k))/(self.radii[j,i]*self.radii[j,k]),-1.,1.)
                theta = _angle(cosine)
                for theta0,pval1,pval2,pcoa1,pval7,ppen1,pval4 in entries:
                    if abs(pval1) <= .001:
                        continue
                    f1 = 1.-exp(-a['p_val3']*first**pval4)
                    f2 = 1.-exp(-a['p_val3']*second**pval4)
                    e6,e7 = exp(g[14]*self.delta_boc[j]),exp(-pval7*self.delta_boc[j])
                    coordination = a['p_val5']-(a['p_val5']-1.)*(2.+e6)/(1.+e6+e7)
                    equilibrium = (180.-theta0*(1.-exp(-g[17]*(2.-sbo2))))*3.14159265/180.
                    shape = exp(-pval2*(equilibrium-theta)**2)
                    angle_energy.append(f1*f2*coordination*pval1*((1.-shape) if pval1 >= 0. else -shape))
                    em,ep = exp(-g[20]*self.delta[j]),exp(g[21]*self.delta[j])
                    penalty.append(ppen1*(2.+em)/(1.+em+ep)*exp(-g[19]*(first-2.)**2)*exp(-g[19]*(second-2.)**2))
                    conjugation.append(pcoa1/(1.+exp(g[2]*self.delta_val[j]))*exp(-g[38]*(self.total[i]-first)**2)*exp(-g[38]*(self.total[k]-second)**2)*exp(-g[30]*(first-1.5)**2)*exp(-g[30]*(second-1.5)**2))
        return _sum(angle_energy),_sum(penalty),_sum(conjugation)

    def torsion_energy(self):
        p,g = self.p,self.p.g
        torsion,conjugation = [],[]
        for j,k in tuple(self.bonds):
            if j > k or value(self.bonds[j,k][0]) <= p.angle_cutoff:
                continue
            central = self.bonds[j,k][0]-p.angle_cutoff
            delta = self.delta_boc[j]+self.delta_boc[k]
            e3,e4 = exp(-g[24]*delta),exp(g[25]*delta)
            f11 = (2.+e3)/(1.+e3+e4)
            middle = self.vector(j,k)
            for i in self.neighbors[j]:
                if i == k or value(self.bonds[j,i][0]) <= p.angle_cutoff:
                    continue
                for l in self.neighbors[k]:
                    if l == j or l == i or value(self.bonds[k,l][0]) <= p.angle_cutoff:
                        continue
                    if value(self.bonds[j,i][0]*self.bonds[j,k][0]*self.bonds[k,l][0]) <= p.angle_cutoff:
                        continue
                    entry = p.torsions.get((self.labels[i],self.labels[j],self.labels[k],self.labels[l]))
                    if entry is None:
                        continue
                    left,right = self.vector(j,i),self.vector(k,l)
                    ci = clamp(dot(left,middle)/(self.radii[j,i]*self.radii[j,k]),-1.,1.)
                    ck = clamp(-dot(middle,right)/(self.radii[j,k]*self.radii[k,l]),-1.,1.)
                    normal1,normal2 = cross(left,middle),cross(middle,right)
                    norm = dot(normal1,normal1)*dot(normal2,normal2)
                    if value(norm) <= 0.:
                        sine_product,cosine = 0.,1.
                    else:
                        cosine = clamp(-dot(normal1,normal2)/sqrt(norm),-1.,1.)
                        sine_product = sqrt((1.-ci*ci)*(1.-ck*ck))
                    first,last = self.bonds[j,i][0]-p.angle_cutoff,self.bonds[k,l][0]-p.angle_cutoff
                    v1,v2,v3,ptor1,pcot1 = entry
                    e1 = exp(ptor1*(2.-self.bonds[j,k][2]-f11)**2)
                    amplitude = .5*(v1*(1.+cosine)+v2*e1*(2.-2.*cosine*cosine)+v3*(1.+4.*cosine**3-3.*cosine))
                    torsion.append((1.-exp(-g[23]*first))*(1.-exp(-g[23]*central))*(1.-exp(-g[23]*last))*sine_product*amplitude)
                    conjugation.append(pcot1*exp(-g[27]*((first-1.5)**2+(central-1.5)**2+(last-1.5)**2))*(1.+(cosine*cosine-1.)*sine_product))
        return _sum(torsion),_sum(conjugation)

    def hydrogen_energy(self):
        p = self.p
        terms = []
        if p.hbond_cutoff <= 0.:
            return 0.
        for j in self.active:
            if p.atoms[self.labels[j]]['p_hbond'] != 1.:
                continue
            donors = [i for i in self.neighbors[j] if p.atoms[self.labels[i]]['p_hbond'] == 2. and value(self.bonds[j,i][0]) >= .01]
            for k in self.active:
                if k == j or (j,k) not in self.radii or value(self.radii[j,k]) > p.hbond_cutoff or p.atoms[self.labels[k]]['p_hbond'] != 2.:
                    continue
                for i in donors:
                    if i == k:
                        continue
                    entry = p.hydrogen.get((self.labels[i],self.labels[j],self.labels[k]))
                    if entry is None or entry[0] <= 0.:
                        continue
                    r0,p1,p2,p3 = entry
                    r = self.radii[j,k]
                    cosine = clamp(dot(self.vector(j,i),self.vector(j,k))/(self.radii[j,i]*r),-1.,1.)
                    terms.append(p1*(1.-exp(-p2*self.bonds[j,i][0]))*exp(-p3*(r0/r+r/r0-2.))*(.5*(1.-cosine))**2)
        return _sum(terms)

    def energy(self):
        components = dict(bond=self.bond_energy())
        components['lone_pair'],components['overcoordination'],components['undercoordination'] = self.atomic_energy()
        components['valence'],components['penalty'],components['conjugation3'] = self.angle_energy()
        components['torsion'],components['conjugation4'] = self.torsion_energy()
        components['hydrogen_bond'] = self.hydrogen_energy()
        vdw,coulomb,polarization = [],[],[]
        for i,j,r in self.pairs:
            ev,dv,ec,dc = nonbonded(self.p,value(r),self.labels[i],self.labels[j],self.state.charges[i],self.state.charges[j])
            vdw.append(compose(ev,(r,),(dv,)))
            if self.state.charges[i]*self.state.charges[j]:
                coulomb.append(compose(ec,(r,),(dc,)))
        for i in self.active:
            a,q = self.p.atoms[self.labels[i]],self.state.charges[i]
            polarization.append(POLARIZATION*(a['chi']*q+.5*a['eta']*q*q))
        components.update(vdw=_sum(vdw),coulomb=_sum(coulomb),polarization=fsum(polarization))
        if self.effective_potentials is not None:
            potentials = self.effective_potentials
            kinetic = []
            for i,j,r in self.pairs:
                cutoff = .5*(self.p.atoms[self.labels[i]]['bcut_acks2']+self.p.atoms[self.labels[j]]['bcut_acks2'])
                weight,derivative = softness_pair(value(r),cutoff,self.p.g[34])
                difference = (potentials[i]-potentials[j])**2
                kinetic.append(compose(-.5*POLARIZATION*weight*difference,(r,),(-.5*POLARIZATION*derivative*difference,)))
            components['acks2_kinetic'] = _sum(kinetic)
            components['acks2_coupling'] = POLARIZATION*fsum(self.state.charges[i]*potentials[i] for i in self.active)
        self.components = {name:value(x)*self.p.energy_scale for name,x in components.items()}
        return _sum(tuple(components.values()))*self.p.energy_scale

"""Batched distance constraints for independent molecular clusters.

The constraint equations and Gauss-Seidel dependency order match Rattle.
Operations across independent particles/clusters are evaluated together.
Explicit three-component sums and pivoted elimination retain the scalar
array backend's floating-point operation order.
"""

import numpy as np

from .pressure import _COMPONENTS


def _dot(a,b):
    return (a[:,0]*b[:,0]+a[:,1]*b[:,1])+a[:,2]*b[:,2]


def _clusters(left,right):
    parent,owners = list(range(len(left))),{}
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for k,(i,j) in enumerate(zip(left,right)):
        for atom in (int(i),int(j)):
            if atom in owners:
                parent[root(k)] = root(owners[atom])
            owners[atom] = k
    result = {}
    for k in range(len(left)):
        result.setdefault(root(k),[]).append(k)
    return tuple(result.values())


def _solve_batches(matrix,rhs):
    """Same pivot choices and arithmetic order as constraints._solve."""
    count,n = rhs.shape
    rows = np.concatenate((matrix,rhs[:,:,None]),axis=2)
    scale = np.max(abs(matrix),axis=(1,2))
    batch = np.arange(count)
    for k in range(n):
        pivot = k+np.argmax(abs(rows[:,k:,k]),axis=1)
        if np.any(abs(rows[batch,pivot,k]) <= 1e-13*scale):
            raise ValueError('distance constraints are dependent or geometrically singular')
        saved = rows[:,k].copy()
        rows[:,k] = rows[batch,pivot]
        rows[batch,pivot] = saved
        for i in range(k+1,n):
            factor = rows[:,i,k]/rows[:,k,k]
            rows[:,i,k:] -= factor[:,None]*rows[:,k,k:]
    result = np.zeros((count,n))
    for i in range(n-1,-1,-1):
        total = np.zeros(count)
        for j in range(i+1,n):
            total = total+rows[:,i,j]*result[:,j]
        result[:,i] = (rows[:,i,-1]-total)/rows[:,i,i]
    return result


class _ArrayRattle:
    def __init__(self,spec,masses,cell,dt,ids):
        self.spec,self.masses,self.cell,self.dt,self.ids = spec,np.asarray(masses),cell,dt,ids
        rows = spec.rows(ids)
        self.left = np.array([i for i,_,_ in rows],dtype=np.intp)
        self.right = np.array([j for _,j,_ in rows],dtype=np.intp)
        self.squared = np.array([length*length for _,_,length in rows])
        self.tolerance = spec.tolerance*self.squared
        self.inverse_mass = 1/self.masses
        self.box = None if cell is None else np.array(cell.lengths)
        self.periodic = None if cell is None else np.array(cell.periodic)
        # A layer runs after all earlier constraints touching either endpoint.
        # Edges in the same layer share no particles, so they commute exactly.
        last,layers = {},{}
        for k,(i,j) in enumerate(zip(self.left,self.right)):
            level = 1+max(last.get(i,-1),last.get(j,-1))
            layers.setdefault(level,[]).append(k)
            last[i] = last[j] = level
        self.layers = tuple(np.array(layer,dtype=np.intp) for layer in layers.values())
        clusters = _clusters(self.left,self.right)
        groups = {}
        for cluster in clusters:
            groups.setdefault(len(cluster),[]).append(cluster)
        self.groups = tuple(np.array(group,dtype=np.intp) for group in groups.values())
        # Small systems, long coupled chains and tilted cells keep the scalar
        # solver. This avoids tiny batches and unbounded dense batch matrices.
        self.fast = ((cell is None or not any(cell.tilts)) and len(rows) >= 32
                     and len(layers) <= len(rows)//4 and max(groups) <= 32)

    def _delta(self,x,selection=None):
        i,j = self.left,self.right
        if selection is not None:
            i,j = i[selection],j[selection]
        delta = x[i]-x[j]
        if self.box is not None:
            wrapped = delta-self.box*np.rint(delta/self.box)
            delta = np.where(self.periodic,wrapped,delta)
        return delta

    def positions(self,previous,positions,velocities):
        if not self.fast:
            x,v = self.spec.positions(previous,positions,velocities,self.masses,self.cell,self.dt,self.ids)
            return np.array(x),np.array(v)
        x,v = np.array(positions,copy=True),np.array(velocities,copy=True)
        directions = self._delta(previous)
        for _ in range(self.spec.max_iterations):
            for layer in self.layers:
                delta = self._delta(x,layer)
                error = _dot(delta,delta)-self.squared[layer]
                active = ~(abs(error) <= self.tolerance[layer])
                if not np.any(active):
                    continue
                selection = layer[active]
                i,j = self.left[selection],self.right[selection]
                old = directions[selection]
                denominator = 2*(self.inverse_mass[i]+self.inverse_mass[j])*_dot(delta[active],old)
                if np.any((denominator == 0) | ~np.isfinite(denominator)):
                    raise ValueError('constraint position projection is singular; reduce the timestep')
                multiplier = -error[active]/denominator
                first = multiplier[:,None]*old/self.masses[i,None]
                second = -multiplier[:,None]*old/self.masses[j,None]
                x[i] += first
                x[j] += second
                v[i] += first/self.dt
                v[j] += second/self.dt
            delta = self._delta(x)
            if np.all(abs(_dot(delta,delta)-self.squared) <= self.tolerance):
                return x,v
        raise ValueError('constraint position projection did not converge; reduce the timestep')

    def velocities(self,positions,velocities):
        if not self.fast:
            return np.array(self.spec.velocities(positions,velocities,self.masses,self.cell,self.dt,self.ids))
        v = np.array(velocities,copy=True)
        directions = self._delta(positions)
        denominator = (self.inverse_mass[self.left]+self.inverse_mass[self.right])*_dot(directions,directions)
        for _ in range(self.spec.max_iterations):
            for layer in self.layers:
                i,j = self.left[layer],self.right[layer]
                delta = directions[layer]
                dot = _dot(delta,v[i]-v[j])
                active = ~(abs(dot)*self.dt <= self.tolerance[layer])
                if not np.any(active):
                    continue
                selection = layer[active]
                i,j = i[active],j[active]
                if np.any(denominator[selection] == 0):
                    raise ValueError('constrained particles overlap')
                multiplier = -dot[active]/denominator[selection]
                delta = delta[active]
                v[i] += multiplier[:,None]*delta/self.masses[i,None]
                v[j] -= multiplier[:,None]*delta/self.masses[j,None]
            dot = _dot(directions,v[self.left]-v[self.right])
            if np.all(abs(dot)*self.dt <= self.tolerance):
                return v
        raise ValueError('constraint velocity projection did not converge; reduce the timestep')

    def forces(self,positions,velocities,conservative):
        if not self.fast:
            forces,virial = self.spec.forces(positions,velocities,conservative,self.masses,self.cell,self.ids)
            return np.array(forces),np.array(virial)
        delta = self._delta(positions)
        relative = velocities[self.left]-velocities[self.right]
        # NumPy scalar **2 uses floating power, while array **2 can use a
        # multiply shortcut with different rounding. Match the scalar solver.
        square = np.float_power(relative,2.)
        acceleration = conservative[self.left]/self.masses[self.left,None]-conservative[self.right]/self.masses[self.right,None]
        rhs = -((square[:,0]+square[:,1])+square[:,2])-_dot(delta,acceleration)
        multipliers = np.zeros(len(delta))
        for group in self.groups:
            left,right = self.left[group],self.right[group]
            directions = delta[group]
            count,n = group.shape
            matrix = np.zeros((count,n,n))
            for a in range(n):
                for b in range(n):
                    dot = _dot(directions[:,a],directions[:,b])
                    value = matrix[:,a,b]
                    value += np.where(left[:,a] == left[:,b],dot/self.masses[left[:,a]],0.)
                    value += np.where(left[:,a] == right[:,b],-dot/self.masses[left[:,a]],0.)
                    value += np.where(right[:,a] == left[:,b],-dot/self.masses[right[:,a]],0.)
                    value += np.where(right[:,a] == right[:,b],dot/self.masses[right[:,a]],0.)
            multipliers[group] = _solve_batches(matrix,rhs[group])
        addition = multipliers[:,None]*delta
        indices = np.stack((self.left,self.right),axis=1).reshape(-1)
        values = np.stack((addition,-addition),axis=1).reshape(-1,3)
        forces = np.zeros_like(positions)
        np.add.at(forces,indices,values)
        components = np.stack([delta[:,i]*addition[:,j] for i,j in _COMPONENTS],axis=1)
        # Accumulate in original constraint order, without a pairwise reduction.
        virial = np.add.accumulate(components,axis=0)[-1]
        if not np.isfinite(forces).all() or not np.isfinite(virial).all():
            raise ValueError('constraint force or virial exceeds the finite range')
        return forces,virial

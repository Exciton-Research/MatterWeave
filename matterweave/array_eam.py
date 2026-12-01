"""Optional NumPy EAM force evaluation with per-run Verlet candidates.

The ordinary State evaluator remains the independent scalar implementation.
Periodic cutoffs must fit inside half the corresponding cell face heights.
"""

import numpy as np

from .core import Evaluation


class _ArrayTable:
    def __init__(self, table):
        self.values = np.asarray(table.values)
        self.slopes = np.asarray(table.slopes)
        self.h = table.spacing
        change = self.values[1:]-self.values[:-1]
        self.c = 3*change-2*self.slopes[:-1]-self.slopes[1:]
        self.d = self.slopes[:-1]+self.slopes[1:]-2*change

    def at(self, x):
        maximum = self.h*(len(self.values)-1)
        bounded = np.clip(x, 0., maximum)
        index = np.minimum(len(self.values)-2, np.floor(bounded/self.h).astype(np.intp))
        t = bounded/self.h-index
        b, c, d = self.slopes[index], self.c[index], self.d[index]
        value = self.values[index]+t*(b+t*(c+t*d))
        derivative = (b+t*(2*c+3*t*d))/self.h
        for mask, endpoint in ((x < 0, 0), (x > maximum, -1)):
            slope = self.slopes[endpoint]/self.h
            value[mask] = self.values[endpoint]+self.slopes[endpoint]*(x[mask]-(0. if endpoint == 0 else maximum))/self.h
            derivative[mask] = slope
        return value, derivative


def _values(tables, labels, x):
    values, derivatives = np.empty(len(x)), np.empty(len(x))
    for label in np.unique(labels):
        mask = labels == label
        values[mask], derivatives[mask] = tables[label].at(x[mask])
    return values, derivatives


class _ArrayEAM:
    def __init__(self, model, types):
        if any(t not in model._labels for t in types):
            raise ValueError('particle type has no EAM element mapping; use an explicit NULL mapping to exclude it')
        self.model = model
        self.active = np.array([i for i, t in enumerate(types) if model._labels[t] is not None], dtype=np.intp)
        self.types = np.array([model._labels[types[i]] for i in self.active], dtype=np.intp)
        self.embedding, self.density, self.pair = (
            tuple(_ArrayTable(t) for t in tables) for tables in (model._embedding, model._density, model._pair))
        self.reference = None
        self.rebuilt = False

    @staticmethod
    def _displacements(positions, i, j, matrix, periodic):
        delta = positions[i]-positions[j]
        if np.count_nonzero(matrix-np.diag(np.diag(matrix))) == 0:
            lengths = np.diag(matrix)
            delta[:, periodic] -= lengths[periodic]*np.rint(delta[:, periodic]/lengths[periodic])
        else:
            fractional = delta@np.linalg.inv(matrix)
            fractional[:, periodic] -= np.rint(fractional[:, periodic])
            delta = fractional@matrix
        return delta

    def __call__(self, positions, cell, virial):
        forces, tally = np.zeros_like(positions), np.zeros(6)
        if not len(self.active):
            return Evaluation(0., forces, tuple(tally) if virial else None)
        x = positions[self.active]
        matrix = np.asarray(cell.vectors)
        periodic = np.asarray(cell.periodic)
        widths = [height for height, selected in zip(cell.face_heights, periodic) if selected]
        if widths and self.model.cutoff > min(widths)/2:
            raise ValueError('cutoff exceeds half the shortest cell height')
        orthogonal = not any(cell.tilts)
        rebuild = self.reference is None or self.model.skin == 0
        if not rebuild:
            if np.array_equal(matrix, self.reference_matrix) and np.array_equal(periodic, self.reference_periodic):
                moved, margin = x-self.reference, self.radius-self.model.cutoff
            elif orthogonal and self.reference_orthogonal and np.array_equal(periodic, self.reference_periodic):
                dilation = np.diag(matrix)/np.diag(self.reference_matrix)
                moved = x-self.reference*dilation
                margin = min(dilation)*self.radius-self.model.cutoff
            else:
                moved, margin = None, 0.
            rebuild = margin <= 0 or np.max(np.linalg.norm(moved, axis=1)) > margin/2
        self.rebuilt = bool(rebuild)
        if rebuild:
            self.radius = min(self.model.cutoff+self.model.skin, min(widths)/2) if widths else self.model.cutoff+self.model.skin
            if orthogonal and all(periodic):
                from .array_md import _Bins
                self.i, self.j = _Bins(x, np.diag(matrix), self.radius).neighbors(
                    x, np.arange(len(x)), self.radius, half=True)
            else:
                i, j = np.triu_indices(len(x), 1)
                delta = self._displacements(x, i, j, matrix, periodic)
                squared = np.einsum('ij,ij->i', delta, delta)
                keep = squared < self.radius**2
                self.i, self.j = i[keep], j[keep]
            self.reference, self.reference_matrix = x.copy(), matrix.copy()
            self.reference_periodic, self.reference_orthogonal = periodic.copy(), orthogonal
        delta = self._displacements(x, self.i, self.j, matrix, periodic)
        squared = np.einsum('ij,ij->i', delta, delta)
        if not np.isfinite(squared).all():
            raise ValueError('EAM pair distances exceed the finite range')
        keep = squared < self.model.cutoff**2
        i, j, delta, squared = self.i[keep], self.j[keep], delta[keep], squared[keep]
        if np.any(squared == 0):
            raise ValueError('EAM particles overlap')
        # Fractional wrapping is sufficient only for this cutoff filter:
        # any image inside r has |fractional_i| < r/height_i <= 1/2.
        # It is not a replacement for the general closest-vector search.
        r = np.sqrt(squared)
        a, b = self.types[i], self.types[j]
        n = len(self.model.elements)
        first, second = (a, b) if len(self.density) == n else (a*n+b, b*n+a)
        fi, dfi = _values(self.density, first, r)
        fj, dfj = _values(self.density, second, r)
        indices = np.column_stack((i, j)).ravel()
        density = np.zeros(len(x))
        np.add.at(density, indices, np.column_stack((fj, fi)).ravel())
        embedding, derivative = _values(self.embedding, self.types, density)
        upper, lower = np.maximum(a, b), np.minimum(a, b)
        value, radial = _values(self.pair, upper*(upper+1)//2+lower, r)
        phi = value/r
        radial = -(derivative[i]*dfj+derivative[j]*dfi+(radial-phi)/r)
        additions = radial[:, None]*delta/r[:, None]
        local = np.zeros_like(x)
        np.add.at(local, indices, np.stack((additions, -additions), axis=1).reshape(-1, 3))
        forces[self.active] = local
        energy = float(np.cumsum(np.concatenate((embedding, phi)))[-1])
        if virial and len(i):
            outer = np.column_stack(tuple(delta[:, u]*additions[:, v] for u, v in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))))
            tally = np.cumsum(outer, axis=0)[-1]
        if not np.isfinite(energy) or not np.isfinite(forces).all() or not np.isfinite(tally).all():
            raise ValueError('EAM force or potential energy exceeds the finite range')
        return Evaluation(energy, forces, tuple(tally) if virial else None)

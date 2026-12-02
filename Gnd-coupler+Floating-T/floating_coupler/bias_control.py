"""B-pair tuning at a specified bare common frequency and isolated splitting."""

from dataclasses import replace
from functools import lru_cache

from scipy.optimize import brentq, minimize_scalar

from .design import ej_for_frequency
from .pairs import pair_spectrum


class SplitControl:
    def __init__(self, model, basis, differential_bounds=(-.12, .12)):
        self.model, self.basis = model, basis
        self.bounds = differential_bounds

    @lru_cache(maxsize=8192)
    def pair(self, mean, delta):
        ej = self.model.ej.copy()
        for i, sign in ((3, 1), (4, -1)):
            ej[i] = ej_for_frequency(mean + sign * delta / 2, self.model.ec[i], self.basis['ncut'])
        split = pair_spectrum(replace(self.model, ej=ej), (3, 4),
                              self.basis['local_levels'], self.basis['ncut'])['splitting_mhz']
        return split, tuple(ej[3:5])

    @lru_cache(maxsize=8192)
    def minimum(self, mean):
        low, high = self.bounds
        candidates = [(bound, self.pair(mean, bound)[0]) for bound in {low, high}]
        if low < high:
            fit = minimize_scalar(lambda delta: self.pair(mean, delta)[0], bounds=self.bounds,
                                  method='bounded', options={'xatol': 1e-8})
            candidates.append((fit.x, fit.fun))
        return min(candidates, key=lambda point: point[1])

    @lru_cache(maxsize=8192)
    def solve(self, mean, target, sign):
        delta, minimum = self.minimum(mean)
        if target < minimum - 1e-7:
            raise ValueError('Requested splitting below local avoided-crossing minimum')
        if abs(target - minimum) <= 1e-7:
            return self.pair(mean, delta)[1], delta
        edge = self.bounds[0 if sign < 0 else 1]

        def equation(differential):
            return self.pair(mean, differential)[0] - target

        if equation(edge) < 0:
            raise ValueError('Splitting outside differential search bracket')
        root = brentq(equation, *sorted((delta, edge)), xtol=1e-10)
        return self.pair(mean, root)[1], root

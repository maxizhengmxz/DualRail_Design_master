"""Regression coverage for geometry ranking and frozen-hardware map statuses."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from geometry_search import GeometrySearch, run


def witness(gate=None):
    return dict(gate=gate or dict(fc_ghz=7., fb_ghz=5., raw_cz_fidelity=.99,
                                 b_isolated_split_at_on_mhz=80.),
                off_ghz=9., off_residual_hz=0.)


class GeometrySearchTests(unittest.TestCase):
    def test_failed_bridge_leaves_two_ranked_regions(self):
        def output(point):
            return dict(controls=list(point), status='passing' if point[0] in (1., 2.) else 'below fidelity floor',
                        audit=witness(), physical={'links': []}, loaded_ec_ghz=[.2] * 5, charge_ghz=[])
        implementation = SimpleNamespace(
            geometry_bounds=np.array([[1., 2.], [1., 1.], [1., 1.], [.2, .2]]),
            samples=0, shortlist=3, neighbors=4, objective='raw_cz_fidelity',
            guard=lambda: None, candidate=output, selection_record={},
            circuit=SimpleNamespace(frequencies={'A1': 4.8, 'A2': 4.8}),
        )
        seeds = [[1., 1., 1., .2, 7., 9., 5.], [2., 1., 1., .2, 7., 9., 5.]]
        with TemporaryDirectory() as directory, patch('geometry_search.GeometrySearch', return_value=implementation):
            destination = Path(directory)
            result = run({}, {'neighbor_radius': 1.01}, seeds, destination)
            self.assertTrue((destination / 'selected-five-gate.json').is_file())
            self.assertTrue((destination / 'selected-five-request.json').is_file())
        self.assertEqual([r['size'] for r in result['regions']], [1, 1])
        self.assertFalse(result['bridges'][0]['passed'])

    def test_advisory_curve_preserves_calibration_attempts_and_nominal(self):
        search = GeometrySearch.__new__(GeometrySearch)
        search.circuit = SimpleNamespace(frequencies={'A1': 4.8, 'A2': 4.8})
        search.split_bounds = (70., 100.)
        search.model = lambda *args: None
        search.equal_b_trace = lambda *args: {'b_split_mhz': 99.}
        search.off = lambda *args: (9., 0.)
        calls = []

        def best_gate(model, off, hint, target):
            calls.append(target)
            return None

        search.best_gate = best_gate
        snapshots = []
        candidate = dict(loaded_ec_ghz=[.2] * 5, charge_ghz=[], audit=witness())
        search.operating_map(candidate, [0.], [0., 1., 100.], snapshots.append)
        self.assertEqual(calls, [81.])
        self.assertEqual([r['status'] for r in snapshots[-1]['cells']],
                         ['passing', 'no calibrated gate in finite search', 'outside prescribed ON splitting window'])
        self.assertEqual(snapshots[-1]['passing_nominal_component'], [(0, 0)])

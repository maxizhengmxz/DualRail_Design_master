"""Tests for ranking and campaign completion without a numerical search."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from studies import speed_sweep


class SpeedSweepTests(unittest.TestCase):
    def test_both_objectives_rank_valid_endpoints_from_either_search(self):
        def gate(raw, selected, fb_ghz=4.86):
            return dict(
                raw_cz_fidelity=raw, postselected_cz_fidelity=selected,
                fb_ghz=fb_ghz, fc_ghz=6.8, time_ns=60, phase_error_rad=0.,
                minimum_dressed_reference_overlap=.95,
                midpoint_selected_auxiliary_from_selected_source=.8,
                actual_bias_score_diagnostics=dict(maximum_logical_ratio=.1,
                                                   maximum_auxiliary_ratio=.1),
            )

        root = gate(.97, .996)
        selected_start = gate(.991, .999, 4.87)
        balanced_start = gate(.98, .998, 4.88)
        endpoints = ([SimpleNamespace(x=[1., 0.])] * 2
                     + [SimpleNamespace(x=[2., 0.])] * 2)
        with (
            patch.object(speed_sweep, 'build_gate_model'),
            patch.object(speed_sweep.PhaseCalibration, '__init__', return_value=None),
            patch.object(speed_sweep.PhaseCalibration, 'phase_root', return_value=root),
            patch.object(speed_sweep.PhaseCalibration, 'at',
                         side_effect=lambda fb, _: selected_start if fb < 4.875 else balanced_start),
            patch.object(speed_sweep, 'minimize', side_effect=endpoints) as minimize,
        ):
            candidate = {'x': [10., 20., 1., .2, 6.8, 9.9, 4.86]}
            result = speed_sweep.calibrate_exact(None, None, candidate, 60, float('inf'))
        self.assertEqual(minimize.call_count, 4)
        self.assertEqual(result['policies']['selected']['best'], selected_start)
        self.assertEqual(result['policies']['balanced']['best'], selected_start)

    def test_search_checkpoints_count_even_after_cutoff_and_pending_audits_are_partial(self):
        config = dict(template_request={}, durations_ns=[60],
                      search_deadline_epoch=0, deadline_epoch=1)
        family = dict(name='fixture', idle_isolated_splittings_mhz=[150, 90])
        record = dict(complete=True, selection={'fixture': True}, duration_ns=60,
                      target_g_mhz=8.333, best={
                          'selected': {'candidate': {'x': []}, 'gate': {},
                                       'audit': {'status': 'Complete'}},
                          'balanced': {'candidate': {'x': []}, 'gate': {}},
                      })
        with (
            TemporaryDirectory() as directory,
            patch.object(speed_sweep, 'speed_source_signature', return_value='fixture'),
            patch.object(speed_sweep, 'prepare_family'),
            patch.object(speed_sweep, 'audit_policy') as audit,
        ):
            checkpoint = Path(directory) / 'fixture/060ns/result.json'
            speed_sweep.write_json(checkpoint, record)
            status = speed_sweep.family_worker(config, family, directory)
        audit.assert_not_called()
        self.assertEqual(status['points'], 1)
        self.assertEqual(status['audits_pending'], 1)
        self.assertTrue(status['budget_exhausted'])

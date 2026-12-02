"""Tests for shared coupling provenance and optional idle control limits."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np

import calibrate_idle
import search_correct_channel_caps as cap_search
from core.cz_channel_policy import ChannelSelection, off_target_definition
from floating_coupler.calibrate_on import PhaseCalibration
from floating_coupler.off_search import exchange_roots


class CouplerDesignInputTests(unittest.TestCase):
    def test_on_equality_uses_the_supplied_coupling(self):
        row = dict(
            metrics=dict(g_on_mhz=-12.5, detuning_on_mhz=0., g_off_mhz=0.,
                         own_coupler_fraction=.8, on_maximum_unintended_ratio=.1,
                         on_minimum_overlap=.99, off_minimum_overlap=.99),
            x=[10., 12., .9, .3, 7.1, 9.8, 5.09],
            physical={"full_branch_budget": {p: {"specified_links_loading_fraction": .025} for p in ("A2", "B1")}},
        )
        np.testing.assert_array_equal(cap_search.constraints(row, "cancel", 12.5)[0], [0., 0., 0.])
        self.assertNotEqual(cap_search.constraints(row, "cancel")[0][0], 0.)

    def test_selected_coupling_reaches_coarse_workers_and_fine_pass(self):
        selection = ChannelSelection("10", "B20", "B", 5.09, .006, 12.5, 12.5,
                                     .12, "test-basis", "test-comparison").to_dict()
        extra_start = [11., 12., .9, .3, 7.1, 9.8, 5.09]
        request = {"seed_grounded_three_body": {"parameters": [10., 12., .9, .3, 9.8, 7.1]},
                   "additional_refinement_starts": [extra_start]}
        expected_start = [10., 12., .9, .3, 7.1, 9.8, 5.09]

        def optimize(evaluator, start, mode, output, **settings):
            self.assertEqual(settings["target_g_mhz"], 12.5)
            row = dict(x=start, metrics={"rail_loading_sum": .05})
            return dict(feasible=True, off_definition=off_target_definition("five"),
                        target_g_mhz=settings["target_g_mhz"], result=row)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            input_path, selection_path, out = root/"request.json", root/"selection.json", root/"run"
            input_path.write_text(json.dumps(request))
            selection_path.write_text(json.dumps(selection))
            with (
                patch.object(cap_search, "construct", return_value=(None, None)),
                patch.object(cap_search, "CompensatedCircuit"),
                patch.object(cap_search, "DesignEvaluator"),
                patch.object(cap_search, "optimize", side_effect=optimize) as passed,
            ):
                cap_search.run(input_path, selection_path, out, workers=1)
                self.assertEqual(passed.call_args.args[1], extra_start)
                self.assertEqual(passed.call_args.kwargs["maxiter"], 70)
                cap_search.run(input_path, selection_path, out, stage="fine", target_g_mhz=12.5)
                self.assertEqual(passed.call_args_list[0].args[1], expected_start)
                self.assertEqual(passed.call_args.args[1], expected_start)
                self.assertEqual(passed.call_args.kwargs["maxiter"], 40)
                cap_search.run(input_path, selection_path, out, stage="fine", maxiter=23)
                self.assertEqual(passed.call_args.kwargs["maxiter"], 23)
                self.assertEqual(json.loads((out/"fine-inputs.json").read_text())["optimizer_maxiter"], 23)
                self.assertEqual(json.loads((out/"inputs.json").read_text())["target_g_mhz"], 12.5)
                coarse = out/"cancel-coarse.json"
                stale = json.loads(coarse.read_text()) | {"target_g_mhz": 5.}
                coarse.write_text(json.dumps(stale))
                with self.assertRaisesRegex(ValueError, "Coarse checkpoint coupling"):
                    cap_search.run(input_path, selection_path, out, stage="fine")
                with self.assertRaisesRegex(ValueError, "12.5 MHz"):
                    cap_search.prepare(input_path, selection_path, target_g_mhz=5.)
                request["gate_target"] = {"S1_selection": {"target_g_mhz": 11.}}
                input_path.write_text(json.dumps(request))
                with self.assertRaisesRegex(ValueError, "12.5 MHz"):
                    cap_search.prepare(input_path, selection_path)
                request["additional_refinement_starts"] = [[1., 2.]]
                with self.assertRaisesRegex(ValueError, "seven finite coordinates"):
                    cap_search.capacitor_starts(request, selection)

    def test_failed_time_sample_does_not_erase_valid_gate(self):
        calibration = PhaseCalibration.__new__(PhaseCalibration)

        def phase_root(time_ns):
            if 44.5 < time_ns < 45.5:
                raise ValueError("no phase-pi root in this interval")
            return dict(time_ns=time_ns, raw_cz_fidelity=.99 if time_ns >= 46. else .97)

        calibration.phase_root = phase_root
        result = calibration.optimize_time((44., 46.), points=3)
        self.assertEqual(result["failed_duration_samples_ns"], [45.])
        self.assertEqual(result["best"]["time_ns"], 46.)

    def test_off_search_finds_tangent_near_edge_of_monotonic_samples(self):
        def residual(frequency):
            x = frequency - 6.
            return (x-.2)**2 * np.exp(-3*x)

        np.testing.assert_allclose(exchange_roots(residual, [6., 7., 8.]), [6.2], atol=1e-6)

    def test_tight_common_window_allows_differential_bias_at_shared_off(self):
        bare = dict(A1=4.8, A2=4.80002, C=9.5, B1=5., B2=5.)
        model = SimpleNamespace(ec=np.array([.2] * 5), basis=None)
        cell = {"physical": {"bare_frequencies_ghz": bare}, "off_ghz": 9.5,
                "request": {"on_lower_exclusive_ghz": 7., "off_upper_exclusive_ghz": 10.}}
        cases = {"A": {"bare_frequency_guide_ghz": 4.8, "bare_common_half_window_ghz": 1e-6,
                       "readout_recalibration_bare_bounds_ghz": [[4.79, 4.801], [4.799, 4.81]]},
                 "B": {"bare_frequency_guide_ghz": 5.}}
        system = SimpleNamespace()
        system.solve = lambda: system
        system.readout = lambda pair: [dict(ratio=.005, operating_frequency_ghz=cases[pair]["bare_frequency_guide_ghz"],
                                            chi_p_ghz=.001, chi_m_ghz=.001)]
        system.physical_off_detail = lambda: {"physical_exchange": {"g_mhz": 0.}}

        def move(objective, start, **kwargs):
            tuned = np.array([4.79999, 4.80001])
            self.assertGreater(min(kwargs["constraints"][0]["fun"](tuned)), 0.)
            return SimpleNamespace(x=tuned, success=True)

        with (
            TemporaryDirectory() as folder,
            patch.object(calibrate_idle, "frozen_model", return_value=model),
            patch.object(calibrate_idle, "replace", return_value=model),
            patch.object(calibrate_idle, "ej_for_frequency", side_effect=lambda f, *_: f),
            patch.object(calibrate_idle, "local_spectrum", side_effect=lambda ej, *_: [[0., 4. if ej < 15 else 6.]]),
            patch.object(calibrate_idle, "constraint_values", return_value=np.array([.5])),
            patch.object(calibrate_idle, "SevenReadout", return_value=system),
            patch.object(calibrate_idle, "minimize", side_effect=move) as recenter,
            patch.object(calibrate_idle, "retune_off", return_value=(9.7, {})) as off,
        ):
            result = calibrate_idle.calibrate(cell, cases, folder, cycles=1)
        recenter.assert_called_once()
        np.testing.assert_allclose(off.call_args.args[2], (7.00001, 9.99999))
        self.assertTrue(result["nominal_readout_passed"])
        final = result["calibrated_cell"]["physical"]["bare_frequencies_ghz"]
        self.assertNotEqual(final["A1"], final["A2"])
        self.assertEqual(final["C"], 9.7)
        self.assertGreater(min(result["history"][-1]["joint_readout"]["A"]["bare_frequency_window_slacks_mhz"]), 0.)

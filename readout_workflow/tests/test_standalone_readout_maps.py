"""Scope and metadata checks for the final two-rail map stage."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from readout_workflow.readout_maps_report import map_ranges
from readout_workflow.readout_shift_map import paired_inputs


def fit(rail):
    return {"case": {"nodes": [f"{rail}1", f"{rail}2"]}, "nominal": {}, "physical": {}}


class StandaloneReadoutMapTests(unittest.TestCase):
    def test_paired_inputs_require_both_fits_and_preserve_order(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fits.json"
            args = Namespace(input=path, readout_a=None, readout_b=None)
            path.write_text(json.dumps({"readouts": {"A": fit("A"), "B": fit("B")}}))
            self.assertEqual(paired_inputs(args), {"A": fit("A"), "B": fit("B")})
            path.write_text(json.dumps(fit("A")))
            with self.assertRaisesRegex(ValueError, "readouts.A"):
                paired_inputs(args)

    def test_swapping_separate_fit_paths_cannot_relabel_a_rail(self):
        with TemporaryDirectory() as folder:
            a, b = (Path(folder) / f"{rail}.json" for rail in "AB")
            a.write_text(json.dumps(fit("A")))
            b.write_text(json.dumps(fit("B")))
            self.assertEqual(paired_inputs(Namespace(input=None, readout_a=a, readout_b=b)),
                             {"A": fit("A"), "B": fit("B")})
            with self.assertRaisesRegex(ValueError, "ordered A1, A2"):
                paired_inputs(Namespace(input=None, readout_a=b, readout_b=a))

    def test_report_handles_independent_and_legacy_ranges(self):
        data = {"frequency_bounds_by_transmon_ghz": [[4.2, 5.2], [4.3, 5.3]]}
        self.assertEqual(map_ranges("A", data), "A1 4.200–5.200 GHz, A2 4.300–5.300 GHz")
        self.assertEqual(map_ranges("B", {"frequency_bounds_ghz": [4.4, 5.8]}),
                         "B1 4.400–5.800 GHz, B2 4.400–5.800 GHz")

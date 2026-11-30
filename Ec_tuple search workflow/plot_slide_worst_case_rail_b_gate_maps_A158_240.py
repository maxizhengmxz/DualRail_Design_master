#!/usr/bin/env python3
"""Render the fixed-A rail-B gate maps from the worst-anchor campaign."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "plot_slide_rail_b_gate_maps_A158_240.py"


def main():
    spec = importlib.util.spec_from_file_location("gate_maps", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DATABASE = (
        HERE / "worst_case_fractional_anchor_corrected_cavities_2026-11-13/split_6p05_5p95"
        / "A_LT_0174_ecA_158_240/gate_output/compact_anchor_results.sqlite"
    )
    module.OUTPUT = HERE.parent / "output/ec_tuple_selection_slides/worst_case_rail_b_gate_maps_A158_240"
    module.ANCHOR_POLICY = "calibrate only the maximum aggregate-S1 anchor; no fidelity fallback"
    module.TITLE_POLICY = "worst-anchor (maximum-S1) diagnostic"
    module.MARKED_ANCHOR_GHZ = 5.0
    module.main()


if __name__ == "__main__":
    main()

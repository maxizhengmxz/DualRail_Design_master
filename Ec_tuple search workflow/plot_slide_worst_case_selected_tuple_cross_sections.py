#!/usr/bin/env python3
"""Render orthogonal selected-tuple slices from the worst-anchor campaign."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    source = HERE / "plot_slide_selected_tuple_cross_sections.py"
    spec = importlib.util.spec_from_file_location("cross_sections", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    campaign = HERE / "worst_case_fractional_anchor_corrected_cavities_2026-11-13"
    module.CAMPAIGN_STATUS = campaign / "campaign_status.json"
    module.OUTPUT = HERE.parent / "output/ec_tuple_selection_slides/worst_case_selected_tuple_cross_sections"
    module.CASE_LABEL = "Worst-anchor"
    module.PROVENANCE_WARNING = "Corrected-cavity 6.05/5.95 GHz worst-anchor campaign records are plotted; hardware reconciliation was excluded by campaign design."
    module.main()


if __name__ == "__main__":
    main()

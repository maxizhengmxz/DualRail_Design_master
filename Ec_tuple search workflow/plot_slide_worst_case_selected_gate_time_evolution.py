#!/usr/bin/env python3
"""Render selected-tuple dynamics using the worst-anchor gate witness."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    source = HERE / "plot_slide_selected_gate_time_evolution.py"
    spec = importlib.util.spec_from_file_location("dynamics", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = HERE.parent / "output/ec_tuple_selection_slides"
    module.RECORD = base / "worst_case_selected_tuple/worst_case_selected_configuration.json"
    module.OUTPUT = base / "worst_case_selected_gate_time_evolution"
    module.main()


if __name__ == "__main__":
    main()

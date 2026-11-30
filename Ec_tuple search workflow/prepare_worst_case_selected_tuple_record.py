#!/usr/bin/env python3
"""Extract the selected worst-anchor gate witness into the plotting record schema."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATABASE = (
    HERE / "worst_case_fractional_anchor_corrected_cavities_2026-11-13/split_6p05_5p95"
    / "A_LT_0174_ecA_158_240/gate_output/compact_anchor_results.sqlite"
)
OUTPUT = HERE.parent / "output/ec_tuple_selection_slides/worst_case_selected_tuple"
READOUT_B = HERE / "cavity_split_campaign_2026-11-09/readout/direct_ec/rail_b_step2_fr5p95/results.json"


def main():
    with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True) as connection:
        row = connection.execute(
            "SELECT result_json FROM gate_results WHERE round(ec_b1_mhz)=158 AND round(ec_b2_mhz)=226"
        ).fetchone()
    if row is None:
        raise RuntimeError("Worst-case selected tuple record is missing")
    raw = json.loads(row[0])
    idle = next(
        item["point"] for item in json.loads(READOUT_B.read_text())
        if round(item["ec1_target_mhz"]) == 158
        and round(item["ec2_target_mhz"]) == 226
        and item["status"] == "validated_pass"
    )
    record = {
        "schema": "worst-case-selected-gate-plot-record-v1",
        "ec_tuple_mhz": [158, 240, 158, 226],
        "selected_anchor_id": raw["selected_anchor"]["anchor_id"],
        "selected_anchor": raw["selected_anchor"],
        "channel_selection": raw["channel_selection"],
        "gate_result": raw["final"],
        "raw_gate_result": raw,
        "rail_b_idle_readout_witness": idle,
        "anchor_ranking": raw.get("anchor_ranking"),
        "cavity_provenance": {"rail_A_ghz": 6.05, "rail_B_ghz": 5.95},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "worst_case_selected_configuration.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()

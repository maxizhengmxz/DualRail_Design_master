"""Compare fixed-A toy CZ resonances at common coupling before capacitor synthesis.

The active 2Q-gate_XM model owns the full-cosine spectra and charge interaction.
This comparison reports standard S1/S2 and an explicitly extended score. Its
output is a resonance comparison, not a capacitor design or calibrated gate.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "2Q-gate_XM")]

from core.cz_channel_policy import interaction_scores, score_with_target_auxiliary
from xm_cz.model import collision_residual, fixed_pair_model, layout, local_model, pair_model


def compare(config):
    ec = config["loaded_ec_ghz"]
    idle_a, idle_b = config["idle_frequencies_ghz"]
    split_a, split_b = config["logical_splittings_ghz"]
    target = 1 / (2 * config["target_time_ns"])
    lower, upper = config["b_frequency_bounds_ghz"]
    base_a = pair_model(*ec[:2], idle_a, split_a)
    base_b = pair_model(*ec[2:], idle_b, split_b)
    grid = np.linspace(lower, upper, 281)
    rows = []
    for rail in ("A", "B"):
        for branch, bare_index in (("20", 8), ("11", 5), ("02", 2)):
            a = fixed_pair_model(*ec[:2], *base_a["EJ"], base_a["J"],
                                 bare_index if rail == "A" else 8)

            def b_at(frequency):
                energies = [local_model(value, frequency)[0] for value in ec[2:]]
                return fixed_pair_model(*ec[2:], *energies, base_b["J"],
                                        bare_index if rail == "B" else 8)

            channel = "0020" if rail == "B" else "0200"
            for source in ("00", "01", "10", "11"):
                def residual(frequency):
                    return collision_residual(a, b_at(frequency), channel,
                                              logical_source=source)

                values = [residual(frequency) for frequency in grid]
                for low, high, left, right in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
                    if left * right >= 0:
                        continue
                    frequency = brentq(residual, low, high, xtol=1e-12)
                    # Obtain the model's complete unit interaction, then evaluate
                    # fresh at the requested g. Record the inherited toy J cap
                    # separately so it cannot hide alternative score candidates.
                    energies, unit, logical, auxiliary, _, _ = layout(
                        a, b_at(frequency), .00001, channel, logical_source=source)
                    index = logical[("00", "01", "10", "11").index(source)]
                    coupling = target / abs(unit[index, auxiliary])
                    scores = interaction_scores(energies, coupling * unit, logical,
                                                index, auxiliary, active_mask=abs(unit) > 1e-10)
                    extended = score_with_target_auxiliary(scores)
                    mask = abs(unit[auxiliary]) > 1e-10
                    mask[logical] = False
                    mask[auxiliary] = False
                    ratios = abs(coupling * unit[auxiliary, mask]) / np.maximum(
                        abs(energies[auxiliary] - energies[mask]), 1e-15)
                    maximum_extra = float(max(ratios, default=0.))
                    rows.append(dict(
                        source=source, auxiliary=rail + branch, fb_ghz=float(frequency),
                        intended_g_mhz=target * 1000, J_ghz=float(coupling),
                        within_existing_toy_J_cap=bool(coupling <= .020),
                        S1=scores["S1"], S2=scores["S2"], extended_score=extended,
                        added_auxiliary_score=None if extended is None else extended - scores["S1"],
                        maximum_logical_ratio=scores["maximum_logical_ratio"],
                        maximum_auxiliary_nonlogical_ratio=maximum_extra,
                        screened=bool(extended is not None and
                                      max(scores["maximum_logical_ratio"], maximum_extra)
                                      < config["mixing_ratio_limit"])))
    eligible = [row for row in rows if row["screened"] and row["within_existing_toy_J_cap"]]
    return dict(
        inputs=config, records=rows,
        scope="Full-cosine four-transmon 2Q-gate_XM toy. Fixed A EJs and both idle-fitted intra-rail J values. Refit inter-rail J at each resonance for equal intended coupling.",
        extended_score_definition="S1 + selected auxiliary to nonlogical unwanted squared-ratio sum / 4. Logical-origin edges retain the original S1 counting; auxiliary-to-logical edges are not added again.",
        limitation="Explicit-coupler-induced intra-rail auxiliary mixing is absent from this toy. Both score ranking and screening require reevaluation when a physical coupler is introduced.",
        original_S1_winner=min(eligible, key=lambda row: row["S1"]) if eligible else None,
        extended_winner=min(eligible, key=lambda row: row["extended_score"]) if eligible else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.config)
    result = compare(json.loads(source.read_text(encoding="utf-8-sig")))
    result["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2))
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(result["records"][0]) if result["records"] else ["source", "auxiliary", "fb_ghz", "screened"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["records"])
    print(json.dumps(result["extended_winner"], indent=2))


if __name__ == "__main__":
    main()

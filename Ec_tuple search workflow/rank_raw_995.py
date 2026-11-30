"""Rank the saved 99.5% candidates by joint hard-valid radius and coupling."""
import csv
import json
import math
from itertools import product
from pathlib import Path

from plot_readout_conditioned_selected_tuple_cross_sections import fixed_a, readout


def main():
    p = Path(__file__).resolve().parent / "readout_conditioned_extremes_5p90_6p10_2026-11-20"
    out = p / "four_dimensional_neighborhoods"
    branches = ("best_case", "worst_case")
    tables = []
    for branch in branches:
        with (out / f"{branch}_4d_centers.csv").open() as stream:
            tables.append({
                tuple(json.loads(row["ec_tuple_mhz"])): row for row in csv.DictReader(stream)
                if float(row["neighborhood_minimum_raw_fidelity"]) > .995
                and float(row["neighborhood_relative_j_req_spread"]) <= .15
            })
    _, _, _, idle = readout(p / "readout/direct_ec/rail_b_step2_fr6p10/results.json")
    jobs = json.loads((p / "paired_gate_campaign/campaign_manifest.json").read_text())["jobs"]
    dirs = {tuple(job["ec_a_mhz"]): Path(job["directory"]) for job in jobs}
    cache = {}
    offsets = sorted((sum(x*x for x in d), d) for d in product(range(-6, 7, 2), repeat=4)
                     if 25 < sum(x*x for x in d) <= 36)
    rows = []
    for center in tables[0].keys() & tables[1].keys():
        for squared, delta in offsets:
            key = tuple(x+y for x, y in zip(center, delta))
            a = key[:2]
            if a not in cache:
                directory = dirs.get(a)
                cache[a] = set()
                if directory and (directory / "gate_output/compact_anchor_results.sqlite").exists():
                    sets = [{r["coordinate"] for r in records if r["raw_percent"] > 99.5}
                            for records in fixed_a(directory, branches, idle).values()]
                    cache[a] = sets[0] & sets[1]
            if key[2:] not in cache[a]:
                break
        else:
            raise ValueError(f"No excluded point within 6 MHz of {center}")
        medians = [float(t[center]["neighborhood_median_j_req_mhz"]) for t in tables]
        rows.append((center, math.sqrt(squared), *medians, max(medians)))
    rows.sort(key=lambda row: (-row[1], row[4], row[0]))
    path = out / "raw_fidelity_cutoffs/ranked_99p5_tuples.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "A1_MHz", "A2_MHz", "B1_MHz", "B2_MHz",
                         "radius_MHz", "median_Jreq_min_S1_MHz", "median_Jreq_max_S1_MHz",
                         "larger_median_Jreq_MHz"])
        for rank, (center, *metrics) in enumerate(rows, 1):
            writer.writerow([rank, *center, *metrics])
    print(*rows[:10], sep="\n")
    print(len(rows), sum(row[1] == 6 for row in rows))


if __name__ == "__main__":
    main()

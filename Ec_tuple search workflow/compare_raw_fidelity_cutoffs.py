"""Compare raw-fidelity floors using saved paired 5 MHz campaign records."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_readout_conditioned_selected_tuple_cross_sections import fixed_a, readout


def main():
    root = Path(__file__).resolve().parent
    campaign = root / "readout_conditioned_extremes_5p90_6p10_2026-11-20"
    out = campaign / "four_dimensional_neighborhoods/raw_fidelity_cutoffs"
    out.mkdir(exist_ok=True)
    thresholds = (95, 98, 99, 99.5, 99.6, 99.9)
    branches = ("best_case", "worst_case")
    current = (240, 158, 172, 242)
    tables = {}
    for branch in branches:
        with (out.parent / f"{branch}_4d_centers.csv").open() as stream:
            tables[branch] = {
                tuple(json.loads(row["ec_tuple_mhz"])): {
                    key.removeprefix("neighborhood_"): float(value)
                    for key, value in row.items()
                    if key.startswith("neighborhood_") and key != "neighborhood_point_count"
                }
                for row in csv.DictReader(stream)
            }
    common = tables[branches[0]].keys() & tables[branches[1]].keys()

    def metrics(key):
        return [tables[branch][key] for branch in branches]

    eligible = [key for key in common
                if max(row["relative_j_req_spread"] for row in metrics(key)) <= .15]
    summary = {}
    selections = {"Current": current}
    for threshold in thresholds:
        passing = [key for key in eligible
                   if min(row["minimum_raw_fidelity"] for row in metrics(key)) > threshold / 100]
        best = min(passing, key=lambda key: (
            max(row["median_j_req_mhz"] for row in metrics(key)),
            max(row["maximum_tuning_mhz"] for row in metrics(key)), key
        ), default=None)
        summary[str(threshold)] = {
            "count": len(passing), "current_passes": current in passing,
            "selected": best, "metrics": metrics(best) if best else None,
        }
        if best and threshold != 95:
            selections[f">{threshold:g}% selection"] = best
    xs, ys, valid, idle = readout(
        campaign / "readout/direct_ec/rail_b_step2_fr6p10/results.json"
    )
    jobs = json.loads((campaign / "paired_gate_campaign/campaign_manifest.json").read_text())["jobs"]
    directories = {tuple(job["ec_a_mhz"]): Path(job["directory"]) for job in jobs}
    grouped = {}
    for label, key in selections.items():
        grouped.setdefault(key, []).append(label)
    colors = ("#dbe3ec", "#91b5d1", "#2471a3", "#259b70", "#dc7629", "#7a216a")
    fig, axes = plt.subplots(len(grouped), 2, squeeze=False, sharex=True, sharey=True,
                             figsize=(10, 4.6 * len(grouped) + 0.5), layout="constrained")
    counts = {}
    for (key, labels), axes_row in zip(grouped.items(), axes):
        records = fixed_a(directories[key[:2]], branches, idle)
        counts[str(key)] = {}
        for ax, branch in zip(axes_row, branches):
            counts[str(key)][branch] = {}
            ax.contour(xs, ys, valid, levels=[.5], colors="#61666b", linewidths=.7)
            for threshold, color in zip(thresholds, colors):
                xy = np.array([r["coordinate"] for r in records[branch]
                               if r["raw_percent"] > threshold]).reshape(-1, 2)
                ax.scatter(*xy.T, marker="s", s=9, color=color, linewidths=0)
                counts[str(key)][branch][str(threshold)] = len(xy)
            ax.scatter(*key[2:], marker="*", s=140, color="#f8d649",
                       edgecolor="#202020", zorder=5)
            title = "Minimum S1 + fallback" if branch == "best_case" else "Maximum S1 diagnostic"
            ax.set(title=f"{', '.join(labels)} | {title}\nA = {key[:2]}, marked B = {key[2:]} MHz",
                   xlabel=r"$E_{C,B1}/h$ (MHz)", ylabel=r"$E_{C,B2}/h$ (MHz)",
                   aspect="equal")
            ax.grid(False)
    fig.legend(handles=[Line2D([], [], marker="s", color=c, linestyle="none",
                               label=f">{t:g}%") for t, c in zip(thresholds, colors)],
               loc="outside lower center", ncol=6, title="Raw CZ fidelity")
    fig.suptitle("Rail-B cross-sections at g/h = 5 MHz\nOther campaign checks applied · gray: independent readout boundary")
    fig.savefig(out / "rail_b_raw_fidelity_cross_sections.png", dpi=220)
    fig.savefig(out / "rail_b_raw_fidelity_cross_sections.svg")
    (out / "summary.json").write_text(json.dumps({
        "g_mhz": 5, "thresholds": summary, "slice_counts": counts,
        "current_metrics": metrics(current),
        "largest_common_ball_min_raw": max(
            min(row["minimum_raw_fidelity"] for row in metrics(key)) for key in eligible
        ),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

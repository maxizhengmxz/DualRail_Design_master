"""Project the full saved minimum-S1 gate campaign onto the two EC planes."""
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def main():
    root = Path(__file__).resolve().parent
    campaign = root / "readout_conditioned_extremes_5p90_6p10_2026-11-20"
    gate = campaign / "paired_gate_campaign"
    jobs = json.loads((gate / "campaign_manifest.json").read_text())["jobs"]
    projections = [{}, {}]
    count = 0
    for job in jobs:
        a = tuple(job["ec_a_mhz"])
        db = Path(job["directory"]) / "gate_output/compact_anchor_results.sqlite"
        if not db.exists():
            continue
        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
            for b1, b2, raw in connection.execute(
                "SELECT ec_b1_mhz, ec_b2_mhz, raw_fidelity FROM gate_results "
                "WHERE status = 'calibrated' AND raw_fidelity IS NOT NULL"
            ):
                b = (round(b1), round(b2))
                count += 1
                for projection, key in zip(projections, (a, b)):
                    if key not in projection or raw > projection[key]["raw_fidelity"]:
                        projection[key] = {"raw_fidelity": raw, "ec_tuple_mhz": a + b}

    maximum = max(projections[0].values(), key=lambda row: row["raw_fidelity"])
    values = [100 * row["raw_fidelity"] for projection in projections
              for row in projection.values()]
    norm = Normalize(min(values), max(values))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    for ax, rail, projection, start in zip(axes, ("A", "B"), projections, (0, 2)):
        x, y = zip(*projection)
        dots = ax.scatter(x, y, c=[100*r["raw_fidelity"] for r in projection.values()],
                          s=15, marker="s", linewidths=0, cmap="viridis", norm=norm)
        ax.scatter(*maximum["ec_tuple_mhz"][start:start+2], marker="*", s=135,
                   facecolor="white", edgecolor="black", zorder=4)
        ax.set(title=f"Rail {rail}", xlabel=rf"$E_{{C,{rail}1}}/h$ (MHz)",
               ylabel=rf"$E_{{C,{rail}2}}/h$ (MHz)", aspect="equal")
        ax.grid(False)
    fig.colorbar(dots, ax=axes, label="Maximum raw CZ fidelity (%)")
    fig.suptitle("Full saved EC campaign · minimum-S1 branch · g/h = 5 MHz\n"
                 "Each point maximizes over the opposite rail · star: global maximum")
    out = campaign / "four_dimensional_neighborhoods/raw_fidelity_cutoffs"
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(out / f"full_best_case_raw_fidelity_projections.{extension}", dpi=220)
    summary = {"calibrated_tuple_count": count, "maximum": maximum,
               "projections": [[{"coordinate_mhz": key, **value}
                                for key, value in sorted(projection.items())]
                               for projection in projections]}
    (out / "full_best_case_raw_fidelity_projections.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(count, [len(projection) for projection in projections], maximum)


if __name__ == "__main__":
    main()

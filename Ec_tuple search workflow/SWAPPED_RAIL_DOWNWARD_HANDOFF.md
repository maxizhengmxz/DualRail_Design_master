# Swapped-rail EC tuple search handoff

Run the readout-conditioned, fixed-A toy CZ campaign. Use model order
`A1,A2,B1,B2` throughout. Keep the stationary rail's complete anchor witness
and tune the other rail into its CZ collision.

| Model rail | Role | Idle logical band | Bare cavity | Reused direct EC map |
|---|---|---|---|---|
| A | Fixed | 80–100 MHz | 6.1 GHz | `rail_b_step2_fr6p10/results.json` |
| B | Tuned | 140–160 MHz | 5.9 GHz | `rail_a_step2_fr5p90/results.json` |

Use either locally generated direct EC maps or Chenlu's saved maps.
Assign them by **logical band and cavity**, regardless of their original
rail labels. Keep the ordered EC coordinates and use only
`validated_pass` rows. Verify each map's `settings.json`, validated
witnesses and saved operating frequencies. Match the readout requirements
to Chenlu's campaign for a like-for-like comparison. For the same 4D
postprocessing geometry, build both maps on the 2 MHz ordered EC lattice.
If generating maps, run the independent fine C1–C2 search separately for
each band and cavity before the direct EC search.

The current launcher expects
`<original-campaign>/readout/direct_ec/` with the two subdirectories in
the table. For local maps with different names, stage copies of each map's
`results.json` and `settings.json` under these launcher names in a fresh
input root, retaining the original files. The names are a launcher
convention. The old `rail_b_step2_fr6p10` slot is model A, and the old
`rail_a_step2_fr5p90` slot is model B. The 3,264 fixed-A repetitions and
593 tuned-B candidates describe Chenlu's input snapshot. Compute the counts
from the validated rows in your own maps.

## Custom cavity frequencies and asymmetric readout coupling

The cavity frequencies in the table reproduce Chenlu's run. Treat your chosen
bare cavity frequency and readout-coupling policy as per-rail inputs. Keep
model A in the lower logical band and model B in the higher logical band.
Use or generate a validated map for each exact combination of logical band,
cavity frequency and coupling policy. Use separate output roots for different
designs. For custom cavities, generalize the launcher to accept explicit
A/B map paths and bare cavity frequencies. Pass A's cavity into the fresh
anchor scan and B's cavity into the readout-witness provenance check.
Record both values and the map paths in the campaign manifest. Renaming a
directory does not change the physics stored in a map.

If asymmetric readout coupling is required, specify whether C1r and C2r are
independent search variables, fixed individually, or constrained by a
specified ratio. The standard map route uses a shared C1r = C2r and the
current anchor preparer exports a single convenience Cg field. Extend or use
an asymmetric-capable solver for map generation **and** the fresh fixed-A
frequency scan. Carry both `device.C1r_fF` and `device.C2r_fF` through warm
starts, validated witnesses and anchor exports. Audit the full readout
constraints at the requested cavity and retain the saved B idle operating
and bare transmon frequencies for the two separate tuning and clearance
checks. Never replace the capacitor pair with its average.

Preserve ordered device roles. Only use rail-internal mirroring if exchanging
the qubits also exchanges their coupling capacitors and remains valid under
the specified hardware constraints. Verify an asymmetric witness end to end
in a smoke run before launching the grid. See `../readout_workflow/README.md`
for the current solver assumptions.

## Source readiness

Read `DEVELOPMENT_MEMORY.md`, `../2Q-gate_XM/AGENTS.md`, and
`../2Q-gate_XM/WORKFLOW.md` from this directory. Start from
`origin/chenlu` containing commit `53d9095222` (the downward-tuning filter),
or a descendant. The swapped launcher changes were local to Chenlu's
checkout when the filter was pushed. Ask Chenlu for the three local files
below or port those changes using this checklist. Preserve the filter from
the commit when merging the preparation file.

- `run_readout_conditioned_extremes_campaign.py` should expose
  `--swapped-readout-root` to reuse the original maps with their roles
  exchanged. Pass A's 80–100 MHz band and 6.1 GHz cavity, and B's 150 MHz
  gate target and expected 5.9 GHz cavity into each repetition. Use the
  paired anchor branches, readout-feasible-only B grid, fixed-A bounds from
  anchors and skip hardware reconciliation for this campaign.
- `run_sampled_anchor_repetition.py` should pass the A band to
  `physical_frequency_bounds` and forward A's band and B's gate target
  to the config preparer. Preserve the fresh rail-A frequency scan and the
  five interior fractional anchors from the largest connected feasible
  interval. Use B's 4.0–5.5 GHz bare-frequency search bounds.
- `prepare_fixed_a_anchor_campaign.py` should use A's 80–100 MHz band in
  the fixed-anchor model bounds and set the B gate splitting to 150 MHz.
  Each readout-conditioned task must carry its own saved B idle operating
  frequency as `rail_B_idle_operating_frequency_GHz`.

Use `g/h = 5 MHz` and auxiliary `0020` on tuned model rail B. Use each
anchor's computed gate-model logical splitting for A. Search allowed
logical sources using the existing aggregate-S1 policy.

## Launch and verify

Use the repository's working numerical Python environment and run from the
repository root. Choose a fresh output directory on your machine. Start
with a small smoke run through the repetition entry point using one
readout-valid A pair and `--only-ec-b-mhz` for a B pair. Check the config's
cavity provenance, logical splittings, stationary anchors and per-task
B idle frequency. Once verified, launch the campaign:

```bash
python "Ec_tuple search workflow/run_readout_conditioned_extremes_campaign.py" \
  --root output/ec_tuple_swapped_downward \
  --swapped-readout-root "/path/to/original-campaign" \
  --parallel-repetitions 4 --gate-workers 4 --background
```

The worker settings permit up to 16 simultaneous gate workers. Adjust to
the laptop's capacity. Monitor `paired_gate_campaign/campaign_status.json`
and the active repetitions' logs. With resume, keep the same source,
settings, input maps and output directory.

## Acceptance and analysis

For each ranked anchor, skip phase-pi calibration if the collision seed
minus 12 MHz is at or above the saved B idle operating frequency. If the
window extends below idle, run calibration and require
`f_B_gate < f_B_idle` at the calibrated point. Check the audit statuses
`no_downward_calibration_window` and `non_downward_tuning` in the result.
Keep ranked fallback for minimum S1. The maximum-S1 diagnostic checks its
highest-S1 eligible anchor once, even if the downward check excludes it.

For final selection use the swapped B readout input in postprocessing.
Verify `f_B_gate > f_A_gate`, successful non-boundary calibration and the
campaign fidelity requirements (raw >95% and post-selected >99.9% for the
baseline gate run). Downward tuning compares operating frequencies.
The separate 200 MHz clearance criterion compares the lower B idle bare
transmon frequency with the highest retained CZ interaction frequency.
Apply the desired 4D neighborhood radius and final fidelity threshold at
selection time. A pointwise gate pass alone gives no neighborhood result.

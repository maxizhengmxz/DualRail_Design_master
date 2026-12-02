# Five-body geometry selection

Run this as [stage 4.1](WORKFLOW.md#41-five-body-geometry-selection-before-readout)
of a new B-moving design. Use the five-body request and standard common-coupling
minimum-S1 channel from stages 2–3. Include the `channel_selection` record
in the request. Use one or more stage-3 fine results as seeds, each with
`result.x` in the order A22–C1, C1–B11, A22–B11 (fF), loaded coupler EC,
ON, OFF, B common (GHz).

```powershell
python "Gnd-coupler+Floating-T/geometry_search.py" --request five-request.json --settings geometry-settings.json --seed cancel-fine.json --output "Gnd-coupler+Floating-T/output/geometry-selection"
```

Fill a copy of the [settings template](configs/geometry-search-template.json)
with the case duration, ranking objective (`raw` or `postselected`),
fidelity floor as a probability, and physical search bounds. Link bounds
follow the seed ordering. Specify B differential as bare B1 minus B2, in
MHz. Use `[0, 0]` if only common tuning is authorized. The optional
`bounds.b_split_mhz` restricts the isolated B splitting at ON. Loading
limits and any stricter exclusive ON/OFF frequency bounds come from the
five-body request. This stage uses the grounded-C2, three-link topology
and the standard five-body compensation.

The runner screens the supplied seeds and a bounded Latin hypercube of
capacitor coordinates. It reconstructs the rail capacitances to preserve
loaded rail ECs and the idle isolated-pair fit. It re-nulls physical
OFF for each geometry, then scans the allowed ON and B controls for an
exact-duration phase-pi gate. Fixed-basis diagnostics are retained for
failures. Passing geometries and bridges get a larger-basis audit of raw
and post-selected fidelities and survival, with local B frequency phase
correction at fixed duration and coupler bias. Component size is a sampled
count using a declared scaled neighborhood and bridges at one-third and
two-thirds. The method does not determine a continuous feasible volume.

If case operating windows are supplied, add an `operating_map` object with
`a_common_shifts_mhz` and `b_on_split_shifts_mhz` arrays. Each must include
zero. Keep the default check to a small grid. Cells use the selected frozen
capacitors, re-null physical OFF for shifted A, and retune B and coupler ON
at fixed duration. The B coordinate is isolated-pair splitting evaluated
with the ON controls, measured from the audited nominal gate. The nominal
cell uses that audited witness. The equal-bare-B trace at nominal ON is
advisory. An out-of-window splitting, failed OFF search, calibration miss,
fidelity miss, and unresolved audit have separate labels. The shortlisted
representatives are ranked by the number of audited passing cells connected
to nominal on the common sampled grid. The capacitor component ranking is
kept in the results.

`geometry-selection.json` records inputs, provenance, attempts, regions,
maps, and the selected audited five-body handoff. A completed selection also
writes `selected-five-request.json` for the existing integration interface
and `selected-five-gate.json` for the seven-mode warm start. The gate record
includes both B bare frequencies and EJs. The existing seven-mode common-B
runner consumes the B mean for its warm start. Differential transfer may
need separate calibration when a case uses a nonzero B differential.

A partial or failed search reports its status and leaves no handoff files.
Use a fresh output folder for each run. The signed-axis and corner capacitor
margin studies remain case-specific diagnostics, as does dense operating
mapping. Stage 5 still performs separate readout design and seven-mode
validation.

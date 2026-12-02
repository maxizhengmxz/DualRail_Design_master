# Static CZ fidelity versus exact gate duration

Run [speed_campaign.py](speed_campaign.py) explicitly from the project
environment. [studies/speed_sweep.py](studies/speed_sweep.py) performs the
search. The [V1 example](configs/speed-sweep-example.json) uses a known
capacitor start for a quick 60 ns reproduction with both objectives. It
contains the input needed to run independently of a saved campaign.

From the repository root, use the following PowerShell commands. The deadlines
are Unix seconds. The example allows 220 s for search and another 80 s for the
basis audit. Single numerical evaluations can finish after a cutoff.

```powershell
$study = 'Gnd-coupler+Floating-T'
$config = Get-Content "$study/configs/speed-sweep-example.json" -Raw | ConvertFrom-Json
$now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$config | Add-Member -NotePropertyName search_deadline_epoch -NotePropertyValue ($now + 220)
$config | Add-Member -NotePropertyName deadline_epoch -NotePropertyValue ($now + 300)
$out = "$study/output/speed-sweep-$now"
New-Item -ItemType Directory -Path $out | Out-Null
$config | ConvertTo-Json -Depth 30 | Set-Content "$out/request.json" -Encoding utf8
python "$study/speed_campaign.py" --config "$out/request.json" --output $out
```

For a new case, supply the three-body seed's physical links in
`template_request.seed_grounded_three_body`. In each family provide
`loaded_ec_ghz` in A1, A2, B1, B2 order and `idle_frequencies_ghz` and
`idle_isolated_splittings_mhz` in A, B order. The splitting pair can also be
shared in the template. `seed_controls` are A2–C, C–B1, and direct A2–B1
capacitances in fF, then loaded coupler EC, coupler ON, coupler OFF, and B
common frequency in GHz. `seed_target_g_mhz` is the coupling scale at which
those controls were obtained. Supply unique positive integer durations
in descending order. Increase the example's one-geometry limit and the
per-duration and overall budgets for a search. The per-duration budget is
selected by whether the hold is at least 50 ns and reserves 45 s for gate
diagnostics. The V1/V3 runs used 150/90 MHz idle splittings. The V4 pilot
used 146/80 MHz and additional ON-splitting screens specific to its saved
experiment runners.

The campaign writes a manifest and progress/status files, a result JSON
per family and duration, and the PDF with CSV/JSON summaries. Keep input
values and source identical to resume in the same folder. The campaign
reports partial status when a cutoff leaves unfinished durations or pending
basis audits. Use a new folder
when changing the inputs or deadlines. To regenerate the report without a
numerical search, run
`python "Gnd-coupler+Floating-T/studies/speed_report.py" --input <run-folder>`.
PDF generation uses the workflow's optional `reportlab` and `pymupdf` dependencies.
The report's four fidelity panels show raw and post-selected infidelity for
each objective. Hollow markers flag a pending or inconclusive audit. Target
screens and search misses remain in the CSV and result JSON.

The result is a best-found, finite-budget envelope. Each duration is fixed.
The toy calculation screens the intended logical transition at common target
coupling. The experimental target ranking adds the selected auxiliary's
unwanted nonlogical contribution to S1. The standard S1 policy remains the
authority for standard design acceptance.

From long to short holds, the runner continues the previous capacitor starts,
tries perturbed links, coupler EC and bias starts, and refits rail capacitances
to hold loaded EC fixed. It restores the physical OFF exchange root on each
accepted geometry. In the earliest search the approximate two-level coupling
1000/(2T) MHz entered the geometry equations. The V1/V3 rerun used it as a seed
scale and ranked candidates by the actual phase-calibrated gate.

For each screened geometry, solve conditional phase pi in the B mean frequency,
then run bounded local SLSQP over B mean and coupler ON at the exact duration.
Selected maximizes post-selected fidelity. Balanced maximizes the equal-weight
mean of raw and post-selected fidelity. The policies share initial spectra,
phase-root starts, and all valid optimization endpoints. They can retain
different geometries. There is no 99.9%
early acceptance cut in this sweep. Finite trial counts, local frequency windows,
and deadlines leave room for other geometries and phase roots. Higher-basis
audits compare identical controls and permit a local B phase correction at fixed
coupler and hold. Audit agreement checks numerical precision only.

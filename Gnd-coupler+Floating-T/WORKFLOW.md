# Tunable-coupler design workflow

## Authority and temporary OFF policy

The neutral shared module `../core/cz_channel_policy.py` owns executable logical
definitions, S1/S2 and ON selection. The written specification remains in
`../2Q-gate_XM/WORKFLOW.md`; the active toy search is `../2Q-gate_XM/`.
Logical 0/1 are the lower/upper isolated-pair one-excitation modes; pair ground
is separate. Logical bit order is A,B. Physical rail order is A1,A2,B1,B2.
Physical auxiliary 0020 means B20; it never determines the logical source.

**Temporary OFF policy, confirmed 2026-10-28:** both five- and seven-mode
optimization null physical `0100 <-> 0010` exchange. Three modes null physical
A2/B1 `01 <-> 10`. Whether logical `01L <-> 10L` is a better isolation objective
remains OPEN; see [OFF_POLICY.md](OFF_POLICY.md) for implementation and reversion.
Logical exchange, CZ-auxiliary exchange and secular ZZ remain separate residuals.
A physical null does not certify a logical null or isolation of every channel.

## 1. Confirm request and constraints

Candidate names must identify the final integrated physical component values.
Standalone precursor capacitances may change during explicitly recorded synthesis
compensation. Record before/after pair capacitances and use the final physical
links for selection, component tables and robustness input. Once selected, freeze
the entire integrated geometry. A precursor readout map must be labeled as such
and cannot certify the selected integrated hardware.

Obtain immutable **loaded** EC tuples for all four rails; idle/gate bare
frequencies; isolated-pair logical splittings and their reference positions;
moved rail and tuning path; target gate speed; desired CZ auxiliary; coupler
and loading constraints; permitted tuning controls; and supplied resonator data.
Confirm defaults for each new case:

- Ground C2, active C1, floating rail transmons. Actual capacitors A22-C1,
  C1-B11, A22-B11 and both intra-rail links. No unspecified parasitics.
  The fourteen explicitly named parasitic links in PARASITICS.md default to zero;
  use actual port-to-port fF values when supplied. Keep them out of circuit
  diagrams unless specifically requested. Defining these inputs does not launch
  a search, retune EJs or silently compensate fixed physical hardware.
- Loaded coupler EC 150-600 MHz. ON >7 GHz, or approximately 1 GHz above a
  supplied relevant resonator frequency. ON < OFF <10 GHz.
- Loading <10% per coupler per rail; prefer <7%, minimize combined loading
  toward 5%. Report the separately reconstructed four-coupler aggregate.
- Coupler own self-capacitance contributes >=55% of the total effective
  capacitance budget. Define all percentages and removal counterfactuals.
- Select the feasible minimum-S1 ON resonance at common intended g and in a
  common score basis. Exclude its intended edge; default unintended |g/delta|
  <0.2; keep S2 and crossing-order diagnostics separate.

The current exploration explicitly permits EC down to **100 MHz**. On
2026-10-29 the user restored the hard **OFF <10 GHz** requirement; the earlier
12 GHz relaxation is superseded and must not seed a claimed accepted OFF bound.
The EC lower limit is a case override, not a replacement for general defaults.
Every geometry change must compensate pad-to-pad/ground capacitances to preserve
loaded rail ECs. Never change rail EJ to conceal EC drift. Idle and nominal gate
rail frequencies stay fixed during design refinement. Do not launch readout now.

## 2. Three-body A2-C-B1 design

Search physical capacitor ratios and the signed physical `01 <-> 10` OFF branch
before increasing coupling scale. Use roots, not extrapolation or same-sign
endpoints alone; inspect interiors and extrema. Verify overlaps and convergence.
Use the active **2Q-gate_XM** toy workflow for the dressed ON strength
and minimum-S1 channel. A reduced physical matrix element is only a strength seed,
not a logical channel definition or gate-fidelity certificate.

Refine capacitors to achieve ON strength, loading and frequency requirements
while retaining the verified OFF branch. Print a successful design in chat and
continue. If none is found, report that and stop; do not silently relax constraints.

## 3. Five-body refinement, no resonators

Restore A1/B2, preserve loaded ECs through self-capacitance compensation, and
fit/retain isolated-pair splitting targets at the supplied reference positions.
Start from the three-body solution. Refine coupler capacitors/geometry within
confirmed limits; keep rail idle and nominal gate positions fixed.

`search_correct_channel_caps.py` uses the intended coupling in the verified
common-coupling channel selection. Supply the same `--selection` and
`--output` for the coarse and fine passes. For example, a channel selected
at 12.5 MHz runs both passes at 12.5 MHz with no extra flag. An explicit
`--target-g-mhz` or request `gate_target.S1_selection.target_g_mhz` must
match that comparison. To change coupling, rerun channel selection at the
new target and start with a fresh refinement output directory. The
capacitor equations in this runner currently support the `10L–B20`
channel. The stage 4 phase calibration still determines actual gate performance.
The optimizer defaults to 70 iterations per coarse start and 40 for the fine
pass. Set `--maxiter` to override the limit for the requested pass. Optional
`additional_refinement_starts` in the five-body request extend the coarse
search with seven coordinates per start. The order is A2–C, C–B1 and direct
A2–B1 in fF, then coupler EC, ON, OFF and B common frequency in GHz.

**Temporary OFF objective:** the `0100 <-> 0010` entry of the canonical effective
**four-physical-single-excitation** Hamiltonian (1000,0100,0010,0001), with C in
its ground reference. Project directly from full dressed eigenstates. Retain
within-rail hybridization and virtual paths; do not eliminate the other two
physical rail references or rotate this observable to logical energy axes.
For a frozen geometry, tune coupler EJ only; freeze all rail EJs and capacitors.

Report all physical capacitances and loading, OFF frequency/EJ, physical-root
residual and overlap, both logical exchanges `01L <-> 10L` and `00L <-> 11L`,
auxiliary exchanges with connected-state detunings and |g/delta|, secular logical
ZZ and basis convergence. Logical residuals use full-eigenstate canonical
four-logical-state projection followed by local single-rail energy-axis alignment.
Logical ZZ is `(E11-E10-E01+E00)/h` for tracked logical eigenbranches.

Plot both logical residual exchanges versus coupler frequency over a sufficiently
wide diagnostic interval to reveal nonmonotonic behavior. Mark the physical null,
allowed OFF interval and all excursions outside it as diagnostic only. An
out-of-range minimum is not an accepted OFF design. Report failure without
calling a finite minimum a zero.

Carry the feasible five-body geometry and its controls forward as a seed for
[geometry selection](#41-five-body-geometry-selection-before-readout).

## 4. Five-body ON gate calibration

Retain the toy S1-selected source/auxiliary. With the stationary rail fixed,
optimize coupler EJ, moved-pair gate frequency and duration; start within 200 MHz
of the preceding solution without inventing another hard tuning box. Hardware
EC/J stay fixed. Unlike the toy's numerical strength fitting, do not refit
physical capacitors during final gate calibration.

Enforce nonlocal conditional phase pi, remove permitted local phases, then
improve return. Use consistently coupler-dressed static ON logical references;
do not introduce a sudden idle/ON jump. Report duration, raw fidelity,
postselected score, mean/worst-input survival and worst nonlogical population
at the SAME operating point. Report actual-bias S1/S2 separately from common-g
toy selection; do not silently rerank or overwrite selection provenance.

**Refinement precision (2026-10-29):** local improvement stops when raw fidelity,
postselected score, survival and per-input leakage all vary by <=1e-4 absolute
probability over three distinct feasible refinement iterates. A plateau is only
an optimizer stop, not a basis-convergence or gate-quality certificate. Retain the
best phase-pi feasible endpoint, record the stop reason and evaluation count, and
use finite budgets (default 12 local iterations / 48 control evaluations).
Local scalar polishing uses 0.02 ns time and 1e-5 GHz coupler-frequency tolerances,
plus the same metric stop, rather than chasing micro-nanosecond or Hz-scale gate
controls. Do not round Hamiltonian inputs or weaken the conditional phase check.

Do NOT restart a frequency-plus-time optimizer in the larger verification basis.
Freeze the selected duration and coupler bias; perform only a bounded local
moved-rail frequency correction to phase pi (<=6 evaluations), then fixed-control
basis checks at the agreed 1e-4 precision. Failure to reach phase pi or basis
agreement must remain explicit; it does not justify unlimited fine optimization.
The same rule applies to seven-mode gate refinement.

Seven-mode ON search starts from the actual five-body solution's coupler bias,
moved-rail frequency AND duration; it must not reset to 100 ns and a broad
three-coupler-frequency grid. Try the exact bias first, transfer its phase locally
if needed, and only then expand initial B-frequency starts within the authorized
200 MHz neighborhood. Exhaustion is an explicit finite-search failure.

At each trial bias, construct one gate spectrum and reuse it for the complete
duration grid and time-root calculations. An offset frequency need not admit a
phase-pi time at all: use its best cached return as a proposal, then correct the
moved-rail frequency and report metrics from that corrected Hamiltonian. Do not
declare the cached proposal phase calibrated or freeze a stale spectrum after
changing frequency. Retain the established S1 channel and unintended-edge screen.
The outer local search now proposes frequency biases; duration is handled by
cached spectral evaluation. Default seven-mode refinement is limited to six
iterations / twelve bias proposals, with the existing metric plateau stop.
Cache actual-bias scores once per spectrum; reuse same-cell/basis gate evaluators
for fixed-control verification. Record spectrum-build counts, cache statistics
and elapsed time. No spectral-input rounding or physics approximation is used.

The user's requested future threshold stop refers to **postselected fidelity
>=99.9%**, not raw fidelity. Implementing that target/full-map search mode is
separate from this precision fix: preserve raw fidelity and survival reporting,
and generate a frequency-duration image whenever an explicit full search runs.

For a comparison across fixed hold durations and rail EC tuples, use the
[optional speed sweep](#static-cz-fidelity-versus-exact-gate-duration).

### 4.1 Five-body geometry selection before readout

Run [geometry_search.py](geometry_search.py) as the default bounded geometry
selection step for a new B-moving design. Stage 3 supplies compensated seeds.
Stage 4 defines the phase-pi calibration and basis checks applied to each
fixed-geometry candidate. Use the selected five-body request and audited gate
files to start stage 5. See the [run guide](GEOMETRY_SEARCH.md) for the input
template, commands and handoff records.

1. **Screen candidate geometries.** Use the case's requested hold, rail ECs,
   specified idle references and splittings, selected minimum-S1 channel,
   and confirmed capacitor, loading and frequency limits. Sample the
   three physical links and the authorized coupler EC or shunt coordinate.
   Refit the compensating capacitances for each proposal, restore the
   physical OFF root with fixed rail idle biases, then calibrate phase pi
   with the authorized ON controls at the requested hold. Keep feasibility,
   raw fidelity, post-selected fidelity, and survival in the same record.
   Use the case's agreed ranking metric and threshold. Record any threshold
   rescue explicitly.
2. **Rank the sampled capacitor regions.** In a declared coordinate scale and
   neighbor rule, test nearby candidates by rebuilding and recalibrating
   intermediate points under the same constraints and fidelity floor.
   Count distinct sampled members and report tested bridges and their
   outcomes. Choose a well-connected tested representative for each
   shortlisted component. A sampled component count measures this search's
   coverage. A signed-axis and corner capacitor-margin check is a separate
   local measurement at the chosen fidelity floor.
3. **Check operating margin on the shortlist.** Freeze all physical
   capacitances for each representative. Sweep A common frequency about
   its case reference and the B logical splitting measured at the **ON**
   controls about the saved nominal ON value. State the splitting convention
   explicitly. The historical V4 mapper uses the isolated-pair spectrum
   evaluated with ON biases. Apply the same reference and definition to
   every map cell and to the saved nominal witness. Re-null physical OFF
   for a changed A bias with the authorized idle B settings held fixed.
   At ON, retune the allowed coupler bias and B mean and differential
   frequencies, keep the hold fixed, and record both fidelities at phase pi.
   Rank the sampled passing operating region connected to nominal separately
   from the capacitor component size. Use a bounded operating check when the
   requisite tuning bounds are supplied. Reserve dense maps for an explicitly
   requested study.

The equal-bare-B resonance trace at a representative's nominal coupler ON
bias is a useful screen. Exclude a cell as unreachable only when the lower
bound holds over the allowed ON controls and splitting definition. Otherwise
label the screen assumption and keep screened cells, unresolved resonance, no
physical OFF root, finite calibration misses, and below-threshold solutions
distinct. Audit nominal and ranking-relevant near-threshold points with the
stage 4 fixed-control precision policy.

Hand off the selected compensated capacitor network, nominal A and B idle
controls, physical OFF bias and residual, and the audited ON biases, duration
and fidelities to stage 5. Carry a ranked shortlist when available. Seven-mode
integration and fabrication tolerance use their own prescribed validation.
If the search exhausts its budget or finds no audited candidate at the agreed
floor, retain the search record and resolve the failure before readout begins.

## 5. Seven-mode validation

First design each rail-pair plus shared resonator independently under the
readout workflow, excluding C and the opposite pair. The standard standalone
optimization uses the prescribed-resonator-range goal from
`../readout_workflow/RESONATOR_ROBUST_DESIGN.md` by default. **When an actual
design is started, prompt for all four bare resonator-frequency bounds in GHz:
A_low, A_high, B_low, B_high.** Leave these inputs unset when updating the
workflow itself. They are independent free parameters: different A/B centers
are expected, and equal interval widths may be convenient but are not enforced.
Do not infer any bound from a nominal frequency, a previous design or an example
range. A common width may be expanded into the four bounds only when explicitly
supplied by the user. Record both intervals before optimization starts.
The default objective for BOTH rails is **minimum physical intra-pair
capacitance**, subject to audited readout feasibility over the entire interval,
including the prescribed chi-strength floor (normally 1 MHz) and **H > 0.96
throughout the range**. Chi is a constraint, not an excess-strength objective.
A nominal-frequency optimum alone does not complete this step. Record both the
intra-pair capacitor and each physical readout link; minimizing one can increase
the other, and no weighted combination of them is imposed by default.
Use one fixed capacitor design across all resonator scenarios; EJs can
recalibrate within the supplied allowed bias bounds. At each scenario change
only the resonator C/L consistently with its impedance and the EJs; do not
re-fit transmon self capacitors to hide changes in loading. Specified loaded
ECs refer to the nominal reference design, while scenario EC changes and all
scenario constraints must be reported. Confirm the nominal reference and
range with the user before numerical optimization. The independent readout
runner's present 6 GHz reference assumption must not silently replace an
explicit-pad case's supplied resonator reference. Use the exact equivalent
circuit and preserve physical-versus-effective capacitor conventions.

`standalone_pad_readout.py` now runs nominal feasibility and then the explicit-pad
prescribed-range adapter in `floating_coupler/readout_range.py`. It uses the
readout workflow's shared acceptance, physical scenario reconstruction, frequency
grid and quantum audit; no effective-capacitor substitution is made. Nominal
feasibility alone is an initialization, not a range-optimized result.
The standalone CLI accepts the four bounds under
`standalone_readout_optimization.bare_resonator_frequency_range_ghz` in the input
request, or each `pairs.A/B.bare_resonator_frequency_range_ghz`. Both rails must
be supplied before either design starts. The Python per-rail `design` interface
requires that rail's range. Conflicting input locations are rejected.
The alternative exploration
goal (maximize resonator tolerance with chi/H as constraints only) is available
only if explicitly selected, not the coupler-design default.
The handoff now rejects new nominal-frequency-only optimization records,
including earlier records identified by their nominal-chi objective. Existing
historical designs without an optimization record remain readable and labelled
legacy; they are not certified by the prescribed-range policy.

Return the optimized **nominal physical pad model**, nominal coordinates and
audited nominal point in the existing readout-result format, plus a
`readout_strength_optimization.range_validation` record. This contains the
requested interval, fitted physical LC reference, sampled per-frequency EJ/EC
witnesses, worst chi/H, selected H floor, fallback flag and numerical basis.
Seven-mode assembly receives this nominal model, not a scenario model or
effective-capacitor design. Default optimization spacing is 0.05 GHz; validate
at half steps, adjacent optimized-frequency midpoints and the nominal reference.
Failed interior samples trigger EJ-only repair; unresolved failures become
explicit optimization scenarios before the H fallback is attempted. Defaults
are 60 optimizer iterations/start, at most four starts, two candidate audits and
two refinement rounds per H tier. Per-case `readout_range_options` can set
`frequency_step_ghz`, `maxiter`, `max_audits`, and `refinement_rounds`.
Scenario bare-frequency coordinates default to the readout operation search
box with 0.2 GHz numerical padding; actual operation/EJ constraints still apply.
Supply `readout_recalibration_bare_bounds_ghz` to restrict either transmon's
allowed EJ-recalibration frequency range explicitly.
Previously evaluated seven-coordinate hardware basins may be retained through
`readout_range_hardware_starts`; these are optimizer starts only and receive the
same complete range audit as every other candidate.

The default `readout_range_options.nominal_calibration_policy = "strict"`
retains the separate nominal equalities and nominal readout acceptance checks.
When explicitly approved, `"range_recalibrated"` removes that additional veto:
the fixed capacitor layout must still pass every optimized and audited resonator
scenario, including its fabricated LC reference, using only the authorized EJ
recalibration. The passing witness at that LC reference becomes the nominal
handoff. Nominal seed targets remain reported diagnostics; this option does not
relax any per-scenario chi, chi-matching, sign-stability, H, dispersive,
assignment, dressed-splitting-window, EC or EJ constraint.

Keep supplied loaded ECs, isolated-pair splitting, idle/readout calibration
targets, physical parameter bounds and every existing readout constraint. Added
loading is compensated by the existing self-capacitance reconstruction.
By default, new and historical cases retain the exact supplied isolated-pair
splitting. An explicit per-rail `logical_splitting_policy` value of
`dressed_nominal_with_range` instead makes the isolated splitting an
initialization/diagnostic: require `nominal_dressed_split_mhz` at the supplied
`nominal_bare_resonator_frequency_ghz`, and require the dressed splitting to
remain inside `dressed_split_window_ghz` at every optimized and audited
resonator scenario. The nominal reference must lie inside the prescribed
resonator interval. This policy uses one fixed physical capacitor layout;
only the already-authorized rail EJs recalibrate across scenarios. It does not
relax H, chi, dispersiveness, assignment, EC or fabrication constraints.
Default `readout_range_options.objective` is `minimize_pair_capacitance`.
The request-level `standalone_readout_optimization.objective` sets the common
policy, with explicit per-pair options taking precedence. Independent calls to
`standalone_pad_readout.design` resolve and save the same default. The explicit
alternatives are `minimize_readout_link` and `maximize_chi` (maximum worst-case
absolute signed-mean chi). Unknown objectives fail instead of falling back.
For capacitance objectives the chi epigraph is fixed at the prescribed floor;
only explicit chi maximization optimizes it. No physical acceptance limit is
changed by selecting an objective.

Historical designs can use different objectives on their two rails, and
integrated compensation can change precursor capacitor values. Preserve those
records without relabeling them as results under the unified new-design default.

Search multiple pad ground-capacitance distributions, including V1-like layouts,
and progressively tighter capacitor bounds. A single local optimizer endpoint
does not establish the smallest feasible capacitance. Choose starts and bounds
from the supplied case; do not inherit a previous case's 20-25 fF search box.
Preserve splitting windows and loaded ECs.

Always retain the best feasible evaluated point. Never overwrite it with a
failed or worse final optimizer iterate. If no feasible point exists, retain
the best diagnostic separately with explicit failed constraints. Candidate
ranking must use the requested optimization objective consistently.

Prefer audited H>96% designs before integration, with the existing H>95%
fallback explicitly reported. Perform a short joint integrated idle-readout
calibration and physical OFF re-null before expensive gate refinement and
report generation. Recheck both pairs at the same OFF bias.

If the bounded search finds no audited design covering the requested interval
at H > 0.96, rerun the selected objective over the **same interval** at
the standard **H > 0.95**. Do not silently shrink the interval. Print a warning and retain
`fallback_used`, the selected H floor, per-tier attempts/audits and the warning
in the saved readout result and integrated-cell metadata. Report the fallback
explicitly in chat and the design report. This is a best-found constrained result,
not a global optimum or proof that H > 0.96 is impossible. If neither tier
passes, retain the diagnostic result as rejected and stop integration; do not
silently accept the original seed. Audit selected candidates, including chi
sign stability, and test the strict H floor at the audited basis. The 96% goal
is standalone design margin; the seven-mode physical H acceptance threshold
remains 95%, and the integrated result must still be checked separately.
These readout acceptance rules apply during integration. The logical contrast
maps are characterized separately in [stage 6](#6-standalone-logical-readout-maps).

Integrate both resonators
and C, compensating self-capacitances to retain loaded rail ECs.

Keep both standalone fit records for the final logical readout maps.

**First retune seven-mode OFF**, varying only coupler EJ. Apply the SAME temporary
physical `0100 <-> 0010` target as five modes, with C ground and both resonators
vacuum reference states. Include their virtual paths and report logical residuals.

**Mandatory dressed-idle calibration (2026-10-29):** adding the coupler generally
shifts the inner and outer transmons differently even at exchange OFF. Retune
the individual rail EJs, with all loaded ECs, capacitors and resonator components
fixed, to restore near-resonant dressed rails and satisfy the existing readout
H-score, chi-matching and other constraints. Equal bare frequencies are not a
certificate of dressed resonance. Distinguish bare EJ-derived settings, effective
diagonal frequencies and actual logical eigenfrequencies in reports. Use the
supplied idle positions as operating-frequency guides; report any displacement.
Do not require exact equality of convention-dependent effective diagonal terms
or invent another hybridization threshold beyond the readout policy.

After both rail pairs are calibrated, re-null the physical OFF channel by varying
only coupler EJ. Recheck both readouts and repeat this idle/OFF calibration if
needed; never redesign capacitors during this calibration. Retain one joint
four-rail idle setting and one common OFF bias for final acceptance. Keep original
uncompensated controls as a diagnostic, not as the final integrated readout result.

For `calibrate_idle.py`, each saved readout fit's `case` object can supply
`readout_recalibration_bare_bounds_ghz: [[lo1, hi1], [lo2, hi2]]` in
transmon order. These are positive, increasing bare-f01 intervals in GHz
and intersect the native EJ-derived limits. Optionally set
`bare_common_half_window_ghz` to bound the mean of the two bare frequencies
around the case's `bare_frequency_guide_ghz`. The two transmons still retune
independently within the intersection. The final shared-OFF check applies
the same windows and records their slacks. The fields are optional for
either rail.

Then plot each readout constraint (H-score/hybridization, chi ratio, worst
dispersive ratio, logical frequency, EJ/EC and applicable limits) across the
case-specific idle center +/-100 MHz, with standalone pair+resonator and integrated
seven-mode traces in each panel, using each case's own calibrated idle center.
Move the pair mean while keeping the calibrated differential setting,
geometry and other controls fixed for this common-shift diagnostic.

Run the A/B readout sweeps concurrently by default in two spawned processes,
one rail sweep per process, with one BLAS thread in each. Use
`readout_common_sweep.py --cell ... --readout-A ... --readout-B ... --output ...`
or `final_seven_validation.py --stage readout` with those explicit inputs.
The integrated sweep starts at local6/pair12/C3, with resonators |0>,|1>,|2>.
Audit local6/pair12/C5 at centers, endpoints and near constraint boundaries.
These guards do not change acceptance thresholds or add sign certification. Save separate
atomic progress/results per rail, source/input-checked checkpoints, per-job times
and parent elapsed time. Summed worker durations are not elapsed wall time. Do
not overlap these two memory-heavy jobs with another seven-mode gate optimizer.

Finally recalibrate ON with coupler EJ, moved-pair frequency and duration,
conditional phase pi; report raw/postselected fidelity, survival and convergence.

## 6. Standalone logical readout maps

Run this default final characterization stage after seven-mode validation.
Use the saved standalone A1–r1–A2 and B1–r2–B2 fit records from stage 5. Freeze
each triple's capacitances and resonator inductance. Sweep its two EJs
independently on a 61 × 61 grid. By default each bare f01 axis spans ±500 MHz
about that transmon's own saved nominal bare f01. Use case-specific tuning
limits when supplied.

From the repository root run the two-rail command:

```powershell
python -m readout_workflow.readout_shift_map --pair both --readout-a readout-A.json --readout-b readout-B.json --output "Gnd-coupler+Floating-T/output/logical-readout-maps"
```

This command computes both standalone grids and renders the grouped
six-panel contrast figure. Use full-cosine bare f01 axes and mark each
nominal idle point. Plot absolute 01–10, 01–00 and 10–00 cavity contrasts
with 0.5, 1 and 2 MHz contours. Shade where all three exceed 0.5 MHz and
1 MHz, show the below-10 kHz logical matching band, and flag reference
overlap below 95%. The labels 00, 10 and 01 denote the pair ground and
the lower and upper isolated-pair one-excitation branches. These contrasts
characterize state-dependent cavity frequencies.

Save both numerical maps and the basis checks. Include the figure, fixed
hardware, axis ranges and nominal contrasts in the design PDF. The map
stage has no additional design acceptance thresholds. The integrated
idle and common-frequency checks are part of stage 5. The seven-mode 2D
map remains opt-in. See the [map commands and report guide](../readout_workflow/READOUT_MAPS.md).

## Execution and records

This is a staged workflow, not a fully automatic end-to-end pipeline. The master
request template is a schema, not an executable stage config. Source hashes and
OFF version distinguish runs; never relabel superseded logical/CZ/ZZ nulls.
Generated outputs/caches remain ignored under output/. No upload ZIPs. Preserve
unrelated readout/toy edits. Run run_tests.py after numerical source changes.
All eight acceleration proposals are approved as of 2026-10-29; see SPEED_PROPOSALS.md.
Residual numerical accuracy is 1 Hz absolute; gate-error accuracy is 1e-4
absolute probability (0.01 percentage point). These are convergence targets, not
fidelity acceptance limits. Compare fixed controls across modest bases and stop
on first agreement; do not force exhaustive large-level/photon audits. If the
configured budget is exhausted, report unconverged. Preserve phase-pi, S1 and
readout/loading constraints; escalate near physical acceptance boundaries when
needed. Do not silently change a threshold or relabel a finite minimum as zero.

Readout H-score escalation guard: 0.0003 absolute around H=0.95, covering
the observed 0.000206 C3-to-C5 shift with margin. The physical acceptance
threshold stays H>=0.95; this changes only when the basis is increased.

## Report format

All subsequent full design reports must follow REPORT_TEMPLATE.md and the
preserved detailed PDF in templates/report-references/. Keep its form,
section sequence and level of detail; the short benchmark report is supplementary.
Use current results and explicit validation status, not the reference case
numbers. Render and inspect every page. No optimization runs during reporting.

## Optional post-design studies

### Static CZ fidelity versus exact gate duration

Use [speed_campaign.py](speed_campaign.py) when the request is to compare
achievable five-transmon static CZ fidelity across gate durations for one or
more loaded rail EC tuples. Run it explicitly after obtaining an A2-C-B1
capacitor seed (stage 2). It synthesizes candidate five-transmon geometries
and calibrates the gate at each fixed duration. The sweep does not launch
readout integration or seven-mode validation.

Supply the loaded EC tuple in A1, A2, B1, B2 order, the A/B bare idle
frequencies, the isolated idle splittings, the loading limits, and the
durations in descending order for continuation. Rail ECs and idle splittings
are held fixed within each family. The search can vary the three coupler-path
links and loaded coupler EC, compensates the rail capacitances, re-nulls
physical OFF, and tunes coupler ON and the B common frequency to reach
conditional phase pi at the requested hold. The target screen uses the
provisional extended common-coupling score from the optional study.

The **selected** objective maximizes post-selected fidelity. The
**balanced** objective maximizes the equal-weight mean of raw and
post-selected fidelity. Both report raw fidelity, post-selected fidelity,
and logical survival. Candidate trials and phase calibration are bounded, so
the curves are best-found results. The higher-basis audit holds the geometry,
coupler bias, and duration fixed and permits a local B frequency phase
correction. Failed screens and unresolved audits are retained in the output.

See the [speed-study run instructions](SPEED_SWEEP.md)
for an example input, commands, and report conventions. The standard
single-design path above still uses the selected S1 channel.

### Phase-calibrated coupler-sweep branches

Run this specialist diagnostic only on explicit request, after selecting a
five-body circuit in stage 4.1 or supplying an equivalent saved gate. Freeze
the capacitor network, stationary rail and selected CZ channel. Step the
coupler ON frequency, recalibrate both B biases and hold time, and check
whether a change in the highest-fidelity gate is a switch between continuable
solutions. Use [branch_analysis.py](branch_analysis.py) with the selected
five-body circuit and explicit sweep settings. See the
[branch analysis record](OPTIONAL_STUDIES.md#phase-calibrated-coupler-sweep-branches)
for commands, tracking, audit, and historical Design 7 provenance.

### Other optional studies

Parasitic compensation uses the minimum-movement policy in PARASITICS.md.
This is an optional post-design study, enabled only on explicit request.
Its staged commands and retained results are in OPTIONAL_STUDIES.md. Normal
design never launches its capacitor search or quantum validation automatically.
For comparable matrix matching, prefer the lower physical-capacitor changes.
The default engineering target is 1 ppt relative error for each intended
nonzero coupling and the matched-matrix norm, with exact diagonal constraints.
Minimize the maximum fractional capacitor movement first, then combined movement.
This target is configurable and independent of EM/fabrication uncertainty.
Preserve the group-specific matching mask and rerun quantum validation for any
newly selected geometry. Never inherit fidelity or OFF certification from another
capacitor allocation, or promote a nonconverged geometry as a required correction.

An explicitly requested five-transmon pulse branch is defined separately in
[PULSED_CZ_WORKFLOW.md](PULSED_CZ_WORKFLOW.md). It propagates idle logical states
through simultaneous EJ-tanh coupler/B controls and symmetric return, calibrates
phase pi, and reports idle-space survival/fidelity. It never replaces the static
ON benchmark above. Use pulse_cz.py; no resonators or noise are added implicitly.

Its optional finite-bandwidth comparison uses pulse_shape_comparison.py to compare
tanh and half-cosine EJ edges at matched 10-90% rise times, with an explicitly
specified line response. Freeze the saved five-body hardware, stationary A EJs,
coupler ON endpoint and idle logical input/output basis; calibrate moved-B EJs and
hold duration to phase pi. The retained case assumes a 1 GHz ideal zero-phase
cutoff applied to EJ, not a nonlinear flux waveform. Include the complete pulse,
filter ringing and explicit tail-window checks. When requested, include its
definitions, scope, results, figure, numerical status and timings as an optional
section of the design report. It is OFF by default and never runs during report
assembly. See PULSED_CZ_WORKFLOW.md and OPTIONAL_STUDIES.md for commands. Proposed
additional speedups must be distinguished from already implemented limits/caches;
do not silently change bases, filter physics or precision to speed up a new case.

Robustness and decoherence are separate, opt-in branches after a saved nominal
solution. Neither runs by default or on import. Use study.py with explicit inputs
and output folders; see OPTIONAL_STUDIES.md. Current approved report references
are in templates/report-references/ and governed by STUDY_REPORT_TEMPLATES.md.
Normal three -> five -> ON -> seven design/validation is unchanged.

## Optional self/ground-capacitance allocation

On explicit request, redistribute physical self/ground capacitances while
matching all loaded ECs, resonator charging diagonals and nine intended charge
coefficients. Minimize the absolute RMS across all twelve unwanted exchange
channels; use smaller component changes to distinguish comparable matches.
The study and separately requested OFF checks use saved physical circuits.
See [the allocation protocol](CAPACITANCE_ALLOCATION.md) for scope, commands, constraints and
historical report helpers. It does not run during standard design or import.
B-detuning is a separate optional study and is not a dependency.

## Optional B differential-detuning sensitivity

On explicit request, compare a B-detuning sweep with frozen gate controls
against B-mean phase recovery. This uses saved explicit-circuit hardware and
static gate references, not a pulse or noise calculation. See
[the B-detuning specification](GATE_SENSITIVITY_STUDIES.md).
It does not run during normal design, import or the allocation study.

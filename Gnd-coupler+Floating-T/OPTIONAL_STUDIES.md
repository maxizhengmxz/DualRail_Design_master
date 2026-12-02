# Optional studies

The normal design workflow ends with nominal seven-mode validation. None of the
studies below runs automatically. Each requires an explicit nominal input and an
output folder. Importing the modules performs no calculation.

## Finite-rise pulse gate and control bandwidth

The optional five-transmon branch in PULSED_CZ_WORKFLOW.md starts/ends in the same
dressed idle logical space. It retains nominal hardware and the S1-selected CZ
channel; A is fixed, C and B move simultaneously and return symmetrically. The
shape comparison uses tanh/half-cosine EJ controls, supplied 10-90% widths and an
explicit line response. The saved case uses widths10/5/2/1/0.5ns and an ideal
zero-phase1GHz sharp cutoff on EJ. Do not infer a nonlinear flux-line result.

Run one shape per process, BLAS=1, with explicit input/output paths:

```powershell
.venv/Scripts/python.exe Gnd-coupler+Floating-T/pulse_shape_comparison.py --input <nominal-input.json> --output <new-folder> --shape tanh
.venv/Scripts/python.exe Gnd-coupler+Floating-T/pulse_shape_comparison.py --input <nominal-input.json> --output <new-folder> --shape cosine
```

Calibrate B endpoint and hold at phase pi, optimizing raw fidelity as in the
original pulse study. Report raw/postselected scores and survival at that SAME
point; this does not change the robustness branch's raw-fidelity objective.
Include rise+hold+fall and explicit pre/post-ringing propagation. Show programmed
duration separately from numerical tail windows; an ideal brick wall has no exact
finite settling time. Report basis/time-step/tail checks without substituting
regression-test success for a per-case numerical certificate. No resonators,
T1 or flux-noise channels are added implicitly. This branch does not replace
static ON benchmarks or certify OFF isolation.

`plot_pulse_shape_comparison.py` plots saved results. `pulse_comparison_report.py`
inserts the OPTIONAL section into an existing design PDF using saved data only.
Include it only when requested; preserve all earlier validation status. The
retained PDF also describes measured costs, implemented search limits and further
speed proposals. Extra approximations/basis changes require separate agreement.

## Parasitic compensation and validation

Run this branch only when requested, after a saved nominal seven-mode design.
It performs no readout optimization, pulse propagation or decoherence calculation.
Defining the fourteen zero-default parasitic inputs does not enable the study.

The standard batch adds each of eight group-1 and four group-2 parasitics
independently at 0.1 and 0.2 fF. The two remaining registered links A21-C1 and
B12-C1 are outside these study groups. See PARASITICS.md for the port list.
The report template expects this standard 24-case batch.

### Compensation and controls

Use K = P^T C_node^-1 P with floating common charges fixed to zero and C2
grounded. Preserve all seven K diagonals, hence loaded rail/coupler ECs and
bare resonator frequencies. Keep equal grounds on each floating rail and
positive physical capacitors. The added parasitic and resonator inductances
stay fixed. Twenty intentional-capacitor variables may compensate the geometry.

The default engineering matching tolerance is 0.001, or 0.1%. Require it for
each of nine intended nonzero coupling coefficients and the matched Frobenius
norm. Group 1 matches all matrix entries. Group 2 matches seven diagonals and
nine intended pairs, retaining twelve other offdiagonals as residuals. First
minimize maximum fractional physical-capacitor movement, then its squared sum
at the optimal ceiling. The +/-95% bound is a numerical guard. Local optimizer
success and explicit matching checks are required. EM/fabrication uncertainty
is a separate quantity. This compensated-design study differs from robustness,
which perturbs fixed hardware without restoring loaded ECs.

Quantum validation freezes each fitted geometry and all idle rail EJs. Retune
coupler EJ alone to null physical 0100-0010, with all four physical references,
between the saved ON and 10 GHz. Keep every failed case and its best evaluated
allowed bias. Logical 01L-10L, 00L-11L and secular ZZ remain diagnostics. Static
ON uses the saved coupler bias and duration, correcting moved-B frequency to
conditional phase pi. Report raw/selected fidelity at the same controls,
logical survival, worst-input nonlogical population and B-frequency correction.
This stage does not repeat the full gate-duration/coupler optimization.

Measure idle physical components directly from normalized dressed eigenstates.
For a B logical state, show its absolute A1/A2 weights in 1000/0100 with C ground
and resonators vacuum in the references. Do not renormalize four reference
weights or replace them with a perturbative coupling/detuning estimate.

### Explicit stages

Commands below are run from the repository root. Substitute the supplied
nominal paths for a new design and use a new output folder after source changes.
The named nominal design is a complete parameters-only input. The prior
parasitic calculations were deleted on request. Its report is retained as a
visual template. Commands below calculate a fresh study when explicitly requested.

```powershell
.venv/Scripts/python.exe Gnd-coupler+Floating-T/studies/parasitic_study.py fit --input Gnd-coupler+Floating-T/configs/Design_V1_20261105.json --output Gnd-coupler+Floating-T/output/new-parasitics/candidates --amounts .1 .2 --match-rtol .001
.venv/Scripts/python.exe Gnd-coupler+Floating-T/studies/parasitic_study.py reference --input Gnd-coupler+Floating-T/configs/Design_V1_20261105.json --gate Gnd-coupler+Floating-T/configs/Design_V1_20261105.json --output Gnd-coupler+Floating-T/output/new-parasitics/nominal-reference.json
.venv/Scripts/python.exe Gnd-coupler+Floating-T/studies/minimum_change_validation.py --candidates Gnd-coupler+Floating-T/output/new-parasitics/candidates/study.json --gate Gnd-coupler+Floating-T/configs/Design_V1_20261105.json --reference Gnd-coupler+Floating-T/output/new-parasitics/nominal-reference.json --output Gnd-coupler+Floating-T/output/new-parasitics/validation --workers 2
.venv/Scripts/python.exe Gnd-coupler+Floating-T/studies/minimum_change_postcheck.py --root Gnd-coupler+Floating-T/output/new-parasitics/validation --workers 2
```

The reference stage computes this nominal circuit's audit-basis OFF, slope,
static gate baseline and physical participation once. Validation checks the
reference charge matrix against its supplied nominal circuit. Two bounded
workers and one BLAS thread per worker are the default. Checkpoints are
source/input hashed. A numerical source change requires fresh output.

After a new study completes, generate its report from saved data only. Supply
that study's circuit drawing with the requested green/red parasitic overlay.
The usual circuit omits parasitics unless requested. The drawing below is an
explicit input that must be generated for the new study.

```powershell
.venv/Scripts/python.exe Gnd-coupler+Floating-T/studies/validated_minimum_change_report.py --campaign Gnd-coupler+Floating-T/output/new-parasitics/validation --candidates Gnd-coupler+Floating-T/output/new-parasitics/candidates --circuit <new-study-circuit.pdf> --output Gnd-coupler+Floating-T/output/new-parasitics/parasitic-compensation-report.pdf --temporary tmp/pdfs/parasitics
```

New result reports embed nominal inputs, complete fits, quantum records and
solver source. The preserved reference PDF has those attachments removed and
serves as a visual template. Deleted calculations cannot be resumed or rebuilt
from that template. New campaigns record their own input/source identities.

### Numerical qualifications and retained files

Production uses local6/pair12/C5/ncut35 and audit uses local7/pair15/C6/ncut40.
Both resonators retain states 0,1,2. Compare controls identically across bases.
Physical OFF passes below 1 Hz within the stated basis. The completed 24-case
study has up to 32.52 Hz physical and 10.74 Hz logical cross-basis differences,
so absolute 1-Hz certification remains unresolved. Secular-ZZ differences are
at most 0.37 Hz. Raw/selected gate and survival differences meet the agreed
1e-4 absolute-probability target. Retain these limitations with future reports.

The user requested deletion of all saved parasitic results and archives on
2026-11-05. Keep configs/Design_V1_20261105.json as the complete nominal parameter
record and templates/report-references/parasitic-compensation-reference.pdf as
the report template. The nominal design, decoherence, robustness and pulse
studies outside this parasitic branch retain their existing preservation policy.
The completed 24-case validation cost about 66 minutes with two workers.

## Default policy and scope

The current approved rescue ladder is the DEFAULT for an explicitly launched
robustness study. It is NOT the default acceptance policy for nominal design or
standalone readout optimization. A sample starts at baseline; cumulative rescue
tiers are tried only after failure, stopping at the first feasible tier. Always
report the tier used, rejection flags, and whether a gate is accepted or merely
the best available diagnostic. Do not label a rescued result a baseline pass.

| Quantity | Robustness baseline | Last cumulative rescue tier |
|---|---|---|
| Loaded readout EC floor | 150 MHz | 120 MHz |
| Idle frequency | nominal target | may retune |
| Dressed splitting window | supplied case window (current A140–160/B80–100 MHz) | widened by 10 MHz at each end |
| H-score | >=0.95 | >=0.90 |
| EJ/EC | >45 | >40 |
| Chi mismatch | <=1% | <=5%, final tier only |
| OFF upper bound | <10 GHz | <11 GHz, then basis escalation |

Mean |chi|>=1 MHz, EJ/h<25 GHz, dispersivity, overlap and sign checks remain
hard. The current robustness gate duration interval is 70–130 ns; maximize
raw CZ fidelity with phase pi and tracking validity. Gate acceptance requires
raw fidelity >98% and postselected fidelity >99.9%. Survival is reported.

CLI defaults: independent sampling, +/-5% capacitor errors, 200 samples, two
workers, 48-hour budget, seed 20261103. Maximum-deviation bin sampling must be
selected explicitly; its defaults are 0.25% bins and 200 finite-gate records per
bin. A CLI budget/count is not a guarantee of completed samples.

## Known nominal seven-mode OFF accuracy limitation

The retained nominal OFF is a numerical cancellation in the selected basis,
NOT a certified 1 Hz physical null. In the saved fixed-control audit
(`output/nominal-design/final/off-convergence.json`), physical exchange changes
from -275.981441 Hz to approximately zero on enlarging the basis (difference
275.981442 Hz); logical exchange and double-flip change by about 154 Hz, and
secular ZZ by 2.487 Hz. The audit explicitly records `converged: false`.
These values describe that saved audit, not universal model errors.

Report the basis and this unresolved convergence status alongside nominal OFF
residuals. A sub-1 Hz residual in one basis is acceptance at that basis, not
cross-basis certification. Never claim certified hardware isolation, reinterpret
the logical residuals as zero, or remove this warning because a root was found.
New designs must retain their own audit status; this historical limitation is
not a reason to launch an unrequested calculation.

## Robustness

For direct seven-mode capacitor robustness, run
`studies/seven_direct_robustness.py` from the same working directory used to
create the selection. Provide `--selection` (JSON with a list of saved sample
paths under `samples`), the nominal pre-idle `--cell`, original nominal
`--readout-A` and `--readout-B` case records, saved seven-mode
`--nominal-gate`, and a fresh `--output`. Two workers are the default.
Replay only the capacitor errors and keep the nominal resonator C/L values.
Recompute loaded EC and couplings without compensation, then use the nominal
idle controls and readout criteria to tune individual rail EJs and re-null OFF
under the nominal cell's ceiling. Keep the nominal ON bias and hold time and
bracket the phase root within 10 MHz of nominal Rail B. If no acceptable
gate is found, scan ±50 MHz in 2.5 MHz steps and refine valid phase brackets.
If that tier yields no accepted gate, extend the scan to ±100 MHz at the
same spacing and save its probes and roots separately.
Keep the calibrated Rail-A controls fixed and select the accepted root with
the highest raw CZ fidelity. Gate acceptance requires raw fidelity >98%
and postselected fidelity >99.9%. Save the wider scan and candidate roots.
Save search failures
and both readout and gate results. Basis convergence is a separate diagnostic
for this study. Subsystem recovery records are provenance and do not seed the
seven-mode calculation.

```powershell
.venv/Scripts/python.exe Gnd-coupler+Floating-T/study.py robustness --input Gnd-coupler+Floating-T/output/nominal-design/fabrication-input.json --output Gnd-coupler+Floating-T/output/new-robustness --sampling independent --samples 200 --deviation-percent 5 --workers 2 --hours 12
```

For maximum-deviation strata, use `--sampling max-bins --bin-width-percent .25
--target-per-bin 200`. `--reuse <robustness-data.tar.xz>` retains previous records
and credits their finite gate results toward each bin. A dry run validates the
input without launching numerical work: add `--dry-run`.

New runs vary the physical capacitor parameters returned by `parameter_names`
(excluding resonator self capacitors), plus two resonator frequencies. No
fabrication-time EC compensation is made. The same signed fractional error is shared across the independently
synthesized five-body/readout representations. Readout-derived individual bare
frequency shifts transfer relative to each subsystem's nominal calibration.
Only EJs and gate duration recover performance. Resonator Cr/Lr co-vary at
50 Ohm under the frequency policy below.

New runs of this same robustness workflow use frequency variation through
`resonator_frequency_study` in the nominal study input, with independent
`ranges_ghz.A/B` and `impedance_ohm: 50`. It replaces both resonator-self-capacitor
errors; other capacitor errors and the recovery ladder remain unchanged.
Each draw samples the two bare frequencies independently and uniformly, then
sets physical Cr=1/(2*pi*f*Z), Lr=Z/(2*pi*f). No pad/shunt compensation is made.
GHz coordinates are saved separately from fractional capacitor errors and do
not enter maximum-capacitor-deviation bins or capacitor correlations.
A/B ranges must be supplied before a new run, including dry-run planning;
there is no inherited numerical interval. Historical fixed-L capacitor-only
records remain readable and retain their original interpretation. This is a
replacement of the resonator perturbation coordinate, not a separate workflow.

Independent sampling draws capacitor deviations uniformly within the requested
percentage budget and cavity frequencies uniformly within their supplied ranges.
Max-stratified sampling draws the observed maximum uniformly within a bin, chooses
a random signed limiting component, and draws the other capacitor errors uniformly
inside that maximum. These distributions differ. Structured/targeted/stratified
records are excluded from independent-random correlation analyses.

Nominal readout uses A140-160/B80-100 MHz dressed windows, H>=.95, mismatch<=1%,
absolute mean chi>=1 MHz, worst dispersive ratio<=.1, overlap>=.95, EJ/EC>45,
EJ/h<25 GHz and the established sign grid. Recovery is cumulative:
EC floor120 MHz; free idle frequency; splitting windows widened10 MHz per side;
H>=.90; EJ/EC>40; mismatch<=5%. Mean chi>=1 MHz and EJ<25 GHz remain hard.
Rejected readouts continue from their best diagnostic point with rejection flags.

OFF searches below10 GHz, then below11 GHz in the same basis, then larger bases.
Physical |g0100,0010|<1 Hz is acceptance; logical exchanges and ZZ are residuals.
Report 10 GHz reference residuals when the accepted OFF is above10 GHz.

Gate recovery maximizes raw CZ fidelity with phase pi, the S1-selected
channel and validity screens retained; 70-130 ns. Gate acceptance requires raw
fidelity >98% and postselected fidelity >99.9%. Extra bounded starts and closest-phase
finite diagnostics are retained even when acceptance fails. No result is silently
skipped. Loaded EC, basis checks and flags are saved per point.

For the approved extended coupler recovery range, set `gate_on_lower_ghz: 6.5`
in the study input. This permits ON recovery below the nominal 7 GHz design
limit, with ON remaining below the recovered OFF bias. OFF rescue remains below
11 GHz. All gate restart and diagnostic paths must use this same input bound.
Historical inputs without this field retain their recorded 7.0001 GHz floor.
Comparisons with extended-range recovery must explicitly identify which range
was used; historical failures cannot certify failure over the wider range.

Runs use 1-4 processes with BLAS=1, exact checkpoints/source signatures and bounded
replacement attempts. `STOP` requests graceful shutdown. Resume with unchanged
input/source/output. A deadline includes a final-report reserve; incomplete
coverage is reported as partial, never completed. Do not edit numerical source
while a source-hashed run is active.

The archive format is a single `.tar.xz` containing `records.jsonl`, self-contained
input, source/run provenance, summary and per-member SHA256 manifest. Reports
can be rebuilt without unpacking it:

```powershell
.venv/Scripts/python.exe Gnd-coupler+Floating-T/study.py verify-archive Gnd-coupler+Floating-T/output/robustness/robustness-data.tar.xz
.venv/Scripts/python.exe Gnd-coupler+Floating-T/study.py report --kind robustness --study Gnd-coupler+Floating-T/output/robustness/robustness-data.tar.xz --output Gnd-coupler+Floating-T/output/robustness-report-check
```

## Decoherence

The report starts with the central isolated-rail figure on page 1. The circuit
and SQUID hardware tables belong on page 1 of the coupler design report only.
Use `study.py report --kind decoherence --study STUDY_FOLDER --design-report DESIGN.pdf`
to refresh that design cover while generating the separate decoherence PDF.
Omitting `--design-report` writes a separate hardware page under the sibling
`design-hardware/` directory and never inserts it in the decoherence PDF.
`--a-rail-tuning 4 5` specifies the A1/A2
asymmetric-SQUID hardware range; `--rail-tuning 4.4 5.8` remains the B1/B2 range.
The central gate estimate includes intrinsic A noise at idle and B noise at gate.
All four loaded ECs remain fixed when inverting f01 to EJ. The B-only baseline
is retained in data for provenance but is not an extra curve in the report.

```powershell
.venv/Scripts/python.exe Gnd-coupler+Floating-T/study.py decoherence --input Gnd-coupler+Floating-T/output/nominal-design/fabrication-input.json --output Gnd-coupler+Floating-T/output/new-decoherence --rail-tuning 4.4 5.8 --coupler-tuning 6.5 11 --amplitudes 1 100 --gate-time 100
```

Endpoints are GHz; amplitudes are microPhi0/sqrt(Hz) at1 Hz per loop; gate duration
is ns. `--low-cutoff` sets the Ramsey infrared cutoff in Hz. Defaults are explicit
examples, not automatically inferred user inputs. Confirm them for a new study.

The rail calculation uses isolated B, resonant at each supplied idle/
gate mean, with independent B1/B2 flux noise. Include logical B, B20-B0 and an
isolated B1 0-1 reference. Also calculate isolated logical A at idle, using the
specified A SQUID range. The report omits idle B20-B0 and idle isolated B1 curves.
Every ideal gate curve includes B20, raw/selected ERROR and echo-/Ramsey-based
exponential rates. Independent A-idle and B-gate generators add; preserve A's
transition to pair ground in the auxiliary. No coupler noise is added here.

Separately compute coupler-induced dephasing in independent A1-A2-C and C-B1-B2
subsystems, with noiseless rail EJs. Calibrate differential settings once at idle
with C OFF and freeze them during the common gate-frequency shift. This differs
from independently resonating the isolated B pair. Do not attribute the resulting
static dressing/calibration change to an added noise rate. Do not automatically
add combined-noise sections. Quote actual rate ratios; the nominal auxiliary
comparison is about47x, while logical B is about5x, not uniformly10x.

Use first-order Gaussian1/f reference times and explicitly label exponential
substitution. Isolated Ramsey times are solved at each amplitude; the separate
coupler plot scales its amplitude100 reference inversely with amplitude, holding
the Ramsey logarithm fixed. No T1, quadratic/transverse noise, noisy matrix
elements, ramps or total-device fidelity claim. Static coupler participation and
ground-decay matrix elements are different quantities.

Report-only rendering takes `--kind decoherence --study <saved-folder>` and does
not rerun a Hamiltonian. Retained nominal study data and exact approved report
are under `output/decoherence/`.

## Reports and accuracy

Use [STUDY_REPORT_TEMPLATES.md](STUDY_REPORT_TEMPLATES.md). Preserve the latest
approved references under `templates/report-references/`. Residual accuracy is
1 Hz; gate probability accuracy is1e-4 absolute (0.01 percentage point). These are
precision targets, not fidelity acceptance cuts. No exhaustive basis search is
required once modest fixed-control checks agree.
The five-mode physical-basis participation data are retained separately in
output/decoherence/participation.json. To calculate them for a new nominal case,
add `--participation` to the explicit decoherence command. This optional diagnostic
uses the full five-mode OFF model; it is not silently substituted for the
independent-rail dephasing calculation.

### Optional self/ground-capacitance allocation

See [CAPACITANCE_ALLOCATION.md](CAPACITANCE_ALLOCATION.md). This runs only on
request using saved physical hardware; it is separate from B-detuning.
`studies/capacitance_allocation.py` supports A, B, A2 or all-rail scope, matches
all ECs and nine intended coefficients, and minimizes all unwanted residual
exchanges subject to loading/positivity constraints. Nonselected rail ratios
retain nominal values. `studies/allocation_off.py` provides separately requested
five-body physical OFF and logical/ZZ diagnostics of accepted matched circuits.
No gate/readout optimization starts automatically. Historical report helpers
read saved results only and do not launch calculations.

### Optional B differential-detuning sensitivity

See [GATE_SENSITIVITY_STUDIES.md](GATE_SENSITIVITY_STUDIES.md).
`studies/b_gate_detuning.py` sweeps B detuning on saved physical hardware;
its phase-recalibration companion changes B mean at fixed duration/coupler.
This is independent of capacitance allocation and never runs automatically.

### Exact-duration speed campaign (provisional)

See [SPEED_SWEEP.md](SPEED_SWEEP.md) for the input example and run instructions.
`speed_campaign.py --config <inputs.json> --output <fresh-folder>` explicitly
launches up to two tuple workers. The input supplies tuples, idle frequencies,
isolated idle splittings, durations and deadlines.
Run long to short and reuse geometry starts. Both selected-first and balanced
objectives share spectra, with balanced defined as the equal-weight mean of raw
and postselected fidelity. Duration is immutable; calibrate phase pi with B and
coupler EJ only. Refit physical capacitances while preserving loaded rail ECs.
Select targets with the explicitly provisional extended common-g score, then
evaluate actual five-mode fidelity in the auxiliary eigenbasis. If toy screening
has no eligible target, a previous target can support diagnostic calculations
only: mark selection unverified. The inherited toy charge-J guard is diagnostic,
not a capacitor-loading bound. No 99.9% early stop applies to this study.
Stop geometry refinement at finite budgets or 1e-4 objective improvement.
Retain unsuccessful attempts; they do not establish physical infeasibility.
Audit fixed controls and locally phase-correct B at the same duration/coupler.
`studies/speed_report.py` builds CSV/JSON, plots and an A4 PDF from checkpoints.

## Phase-calibrated coupler-sweep branches

Use this specialist diagnostic by explicit request on a saved five-body gate.
It examines a jump in the best calibrated controls as the coupler ON frequency
changes. Freeze the physical capacitors, loaded ECs, charge couplings, A controls
and selected logical source and auxiliary. At each fixed coupler ON bias, vary
both bare B frequencies and the static hold. Save bare B1 and B2, B mean and
signed B1 minus B2, the isolated B splitting evaluated at the ON controls,
hold, phase residual, raw and post-selected fidelity, and survival for each
candidate. These are static ON gates in the same coupler-dressed logical frame.

### Run on a new circuit

Use a completed stage 4.1 `geometry-selection.json` and fill a copy of the
[settings template](configs/branch-analysis-template.json). Specify the ON
biases, B mean and signed differential, B isolated splitting at ON, and hold
bounds. Set the link step limit and the tighter bidirectional agreement
tolerances for bare B1, bare B2 and hold in MHz, MHz and ns. The optional
`min_b1_ghz` is a case filter. The runner uses the loaded ECs, charge matrix,
idle bare references, selected channel and nominal ON witness directly from
the supplied circuit. It neither searches for a capacitor geometry nor
reads historical result files.

```powershell
python "Gnd-coupler+Floating-T/branch_analysis.py" --circuit geometry-selection.json --settings branch-settings.json --output "Gnd-coupler+Floating-T/output/branch-study"
python "Gnd-coupler+Floating-T/studies/branch_report.py" --input "Gnd-coupler+Floating-T/output/branch-study/branches.json" --output "Gnd-coupler+Floating-T/output/branch-study/report"
```

The new runner combines an independent bounded grid at each requested bias
with the nominal and previous-bias phase transfers. It uses the regular
dressed evaluator and the next larger verification basis. `branches.json`
contains the frozen input, settings, ranked audited candidates, failed
attempts, directional path evidence and transition classifications. The
report reads that file and writes a PDF and a ranked CSV. It shows winners
and the tracked competitors near a supported switch, with five sampled
positions of context when those paths were found. The CSV retains all
stored candidates. Use the link evidence to distinguish an unresolved
continuation from a verified change of branch. The historical specialist
rescues below used additional grids and targeted case checks.

### Search and numerical audit

1. Search independent seeds at spaced coupler anchors and carry verified
   nearby starts to the intervening biases. Explore both signs of B detuning.
   At fixed coupler and B frequencies, reuse the dressed spectrum to scan hold
   time and bracket several conditional-phase-pi roots. Check the signed phase
   across each bracket to avoid wrapping at a discontinuity. Use bounded
   local raw-fidelity refinement in B mean, B differential and hold. Retain
   seed provenance and misses. Save the top three distinct valid candidates
   where found and the coverage at each bias.
2. Retain phase pi and the selected-channel validity screens. Audit raw
   fidelity, post-selected fidelity and survival at unchanged controls in a
   larger basis. If needed, transfer phase locally by adjusting B mean
   while holding coupler bias, hold and B differential fixed, then recheck
   the same metrics. Use the workflow's `1e-4` absolute probability agreement.
   Record an audit failure or unresolved classification if those checks fail.
   The Design 7 even-parity evaluator is a symmetry reduction of its retained
   Hamiltonian. Compare it with the full evaluator at the same controls and
   basis before using it for new evidence.

### Branch identity, switches, and gaps

1. Rank by audited raw fidelity at each bias. Keep branch labels independent
   of rank. Continue each candidate from its prior controls and local trend
   in bare B1, signed B1 minus B2, and hold. Check continuity in bare B2 as
   well. Apply local phase correction first. If it fails, try a smaller
   coupler step and then a bounded local refit. Save the prediction, method,
   corrected point, and any change of the operating controls.
2. At a proposed winner switch, trace both branches through the interval.
   A switch is supported when both audited paths persist and their fidelity
   ordering reverses. Mark a close ordering or missing comparison explicitly.
   Retain switch-related runners-up and at least five checked points past
   the crossing on each side where the sweep permits. Distinguish continuous
   changes on one branch from jumps between branches.
3. A similar B1 frequency or nearby endpoint does not establish identity.
   For a proposed join across missing samples or across saved labels,
   replay in both directions on a common finer grid. Require phase-pi and
   audited controls that agree at the endpoints and along the shared path.
   Avoid merging labels that coexist as distinct solutions at the same
   bias. Keep unresolved gaps open. Save accepted links and switch evidence
   separately from the plot so a renderer can use stable colors without
   deciding identity itself.

Show raw and post-selected infidelity, hold, and both bare B frequencies
over the full coupler range. Use a consistent color for a verified branch.
Draw lines only through verified continuations. Keep the separate candidates
for a close switch visible at common biases. Label the plotted subset and
keep the full ranked pool in saved data. A finite search can miss roots or
paths between sampled points.

### Historical Design 7 reproduction record

These references record the original campaign. They are optional for
historical reproduction and can be removed from local storage without
affecting the supported runner, renderer or tests. Exact reconstruction of
the original figures would require those historical inputs and checkpoints.

- **Case and grid.** The source is the Design 7 gate at the saved nominal
  `(0, 0)` of the 99%-raw operating-map study. The reference loader asserts
  zero-based candidate index 6 in `raw45-15h/absolute-99/most-robust.json`
  and reads `operating-maps/region-01/A+000.json` under the same folder for
  the nominal raw-optimized gate. Freeze that saved circuit and A controls.
  The case swept 6.5–7.5 GHz at 5 MHz, with an additional 6.5555 GHz sample,
  50 MHz anchors, and 10–150 ns allowed holds. The reported set restricts
  bare B1 to at least 5.1 GHz. The 70–100 MHz isolated B splitting at ON,
  the retained basis, auxiliary projection convention and gate screens
  belong to this case. Preserve them for a replay.
- **Run order.** The historical sources live under
  `output/fresh-240-158-172-242-40ns/`. The main sequence uses
  `design7_top3_anchor_scan.py`, then `design7_top3_refine.py` and its
  `--neighbors` and `--repair` passes, followed by
  `report_design7_top3_branches.py` to build the merged ranked pool.
  Retain the local `design7_check_branch_switch.py` results used around
  6.715–6.720 GHz. Run `design7_full_switch_audit.py` for both directions
  of winner changes and `report_design7_full_switches.py --followups` for
  changes found after reranking.
  `design7_trace_switch_extensions.py`, `design7_replay_switch_extensions.py`,
  and `design7_verify_branch_gaps.py` produce the paths and bridge decisions.
  The gap runner's `--rescue` pass retries unresolved paths on alternate
  finer grids. Keep the supplemental `design7_audit_first_green.py`
  (including `--recheck`), `design7_audit_operating_jumps.py` (including
  `--replay`), and `design7_check_blue_ochre.py` (including `--shared`)
  checks with the main continuation data. The blue/ochre script remains
  in the historical case directory alongside the source archive. Its
  common-window comparison tests the branches at identical coupler biases
  with overlapping authorized tuning bounds.
- **Known regression check.** In the saved `6.520–6.525 GHz` switch,
  the continuations CSV contains five retained points for each of the two
  branches, and the continuity CSV records successful bidirectional links
  for both. Compare their bare B controls and hold at common biases when
  replaying the switch. As an unresolved-case check, the saved continuity
  CSV leaves the outgoing label 10 link over `6.715–6.720 GHz` open.
- **Artifacts.** Under `output/design7-full-branch-switches/`, keep
  `cross-checks.json`, `followups.json`, and the `continuations/` records
  including `replayed/`, `gaps/summary.json`, `first-green-check/`,
  `operating-jump-audit/` and `blue-ochre-check/`. The main continuation
  PDF and its two CSVs are in `continuations/report/`. The later
  operating-jump recheck has its own report and CSV under
  `continuations/operating-jump-audit/report/`. Use
  `report_design7_switch_continuations.py` and
  `report_design7_operating_jumps.py` for their respective saved-data
  renders in a copy of the historical tree. Keep the input circuit, nominal
  witness, ranked search checkpoints and verification records together.
- **Source provenance.** `output/retained-fast-cz-sources-20261202.tar.xz`
  is a source-only snapshot. Its manifest gives the base commit
  `90c8297c59eee5e3cde5cdf66e0a3b4671e67be3`, file hashes and dependency
  lists. The archive SHA-256 is
  `7cf5d9b66dc8d369ca0cc864aa125c9d315d15d73621ced2a9f9641edc16f536`.
  For historical reproduction, use the recorded base and snapshot in a
  disposable tree, plus the saved input and result directories. Keep the
  supplemental case scripts and records alongside it. The historical
  renderer includes explicit case-label revisions. For a fresh analysis,
  make those decisions in the continuation record and render from it.

# B1-only dual-rail CZ study handoff

Read the repository AGENTS.md, the [hardware workflow](../Gnd-coupler+Floating-T/WORKFLOW.md), the [pulse workflow](../Gnd-coupler+Floating-T/PULSED_CZ_WORKFLOW.md) and the [CZ channel policy](../2Q-gate_XM/WORKFLOW.md) first. This independent study uses the hardware workflow's existing numerical model. It is an exploratory five-transmon static-ON benchmark for loaded rail EC/h = (240,158,172,242) MHz. Physical occupations use A1,A2,B1,B2. Logical labels use A,B and the lower/upper one-excitation pair modes. The investigated channel is logical 10 to B20 (0020), with B2 fixed at idle. This study does not establish a new minimum-S1 channel selection.

## Reproduce the static result

Run `python b1_only_cz_study/static_gate.py` from the repository root to reproduce the calibrated hold.

Run this from the repository root in the project Python environment. The input captures the fixed Hamiltonian and idle controls from the saved five-mode p=0.10 allocation study. The archived channel record in the configuration is provenance.

```python
import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

root = Path("Gnd-coupler+Floating-T")
sys.path.insert(0, str(root))
from floating_coupler.design import ej_for_frequency
from floating_coupler.model import build_model
from floating_coupler.on_gate import dressed_on_metrics, energy_axis_matter_hamiltonian
from floating_coupler.pairs import PairModel

config = json.loads(Path("b1_only_cz_study/b1_only_study.json").read_text())
model = build_model(config)
ej = np.array(config["idle_ej_ghz"])
ej[3] = ej_for_frequency(5.113332128999932, model.ec[3], 35)
system = PairModel(replace(model, ej=ej, electrostatics={}),
                   local_levels=5, pair_states=12, coupler_levels=5, ncut=35)
detail = system.evaluate(7.204365178294975)
energy, vectors = eigh(energy_axis_matter_hamiltonian(detail))
refs = [detail["reference_labels"].index(s) for s in ("00", "01", "10", "11")]
print(dressed_on_metrics(energy-energy[0], vectors[refs, :].T, 92.70679525790929))
```

Expected raw fidelity 99.8617%, survival 99.8618%, postselected fidelity 99.99993%, phase error near zero. B2 is 5.433309 GHz. The untrimmed collision is at B1 5.113639 GHz with dressed g/h=5.450 MHz and actual-bias S1=0.000778. Fixed-bias timing alone left +0.087 rad phase error near first return. The phase-calibrated trim is −0.307 MHz. The physical direct charge coefficient J/h is −8.053 MHz and is fixed by geometry.

The comparable local B1+B2 calibration at common B frequency 5.096128 GHz and C=7.000100 GHz gave 92.13 ns, 99.0005% raw and 99.99374% postselected fidelity. Each used its own coupler ON bias and the same stationary A controls and numerical basis. The exploratory 10 MHz dressed-coupling run reached a 51.01 ns hold, 99.7506% raw and 99.99808% postselected fidelity at calibrated B1=5.115354 GHz and C=6.533526 GHz. That coupler bias was below the case's 7 GHz ON bound and has no readout or pulse qualification.

## Investigate

1. Use PairModel.evaluate with independent B1 EJ and fixed idle B2 EJ. Find the zero of the 10–B20 diagonal detuning in the retained dressed basis. Score actual-bias diagnostics with paired_design.channel_scores. Compare candidate resonances only at common intended g and on the same score basis when making a new selection. Use fixed capacitor geometry for bias scans.
2. For spectroscopy, use the fixed-basis machinery in floating_coupler/pulsed_gate.py. Include every logical branch plus 2000,1100,0200,0020,0011,0002. Track branches from idle by overlap and refine ambiguous steps. Plot energies relative to the mean nominal logical energy and distinguish instantaneous character from idle-connected labels. A separate 10–A11-like (1100) crossing occurs around B1=4.857 GHz along the studied path. Its gap was about 11.7 MHz in the screening basis.
3. Propagate through the retained Hamiltonian with the intended auxiliary present. Extract conditional phase from arg(a11 a00 conj(a10 a01)), where each a is the complex same-state return amplitude. Solve phase pi by trimming B1 at each proposed hold time, discard wrapped phase discontinuities, then maximize raw fidelity on that constraint. Report postselected fidelity together with survival and per-input leakage. A coherent phase on returned amplitude survives postselection.
4. For an idle-to-idle pulse, extend the existing pulse controls to accept independent B1 and B2 endpoints. Keep B2 and both A transmons at idle EJ. Start from the saved OFF bias, state the B1 and coupler EJ trajectories, propagate rise–hold–fall using the existing fixed-basis kernel, and project onto the same four dressed idle states. Recalibrate using the total pulse phase. Plot ramp-time sensitivity, spectator mixing, auxiliary occupation and final leakage. Compare total duration and fidelity with the corresponding joint-rail pulse. The static results omit ramps and decoherence.

Keep generated scans under output/. Use the supplied config as a reproduction baseline and make separate inputs for new studies.

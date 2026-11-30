import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

study = Path(__file__).resolve().parent
root = study.parent / "Gnd-coupler+Floating-T"
sys.path.insert(0, str(study.parent))
sys.path.insert(0, str(root))
from floating_coupler.design import ej_for_frequency
from floating_coupler.model import build_model
from floating_coupler.on_gate import dressed_on_metrics, energy_axis_matter_hamiltonian
from floating_coupler.pairs import PairModel

config = json.loads((study / "b1_only_study.json").read_text())
model = build_model(config)
ej = np.array(config["idle_ej_ghz"])
ej[3] = ej_for_frequency(5.113332128999932, model.ec[3], 35)
system = PairModel(replace(model, ej=ej, electrostatics={}),
                   local_levels=5, pair_states=12, coupler_levels=5, ncut=35)
detail = system.evaluate(7.204365178294975)
energy, vectors = eigh(energy_axis_matter_hamiltonian(detail))
refs = [detail["reference_labels"].index(s) for s in ("00", "01", "10", "11")]
print(dressed_on_metrics(energy-energy[0], vectors[refs, :].T, 92.70679525790929))

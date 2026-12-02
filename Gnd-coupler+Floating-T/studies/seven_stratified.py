"""Run a reproducible seven-mode fabrication audit across all deviation bins."""
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

from seven_sample_audit import build_sample_cell, load, write
from calibrate_idle import calibrate
from final_seven_validation import gate
from floating_coupler.mixed_electrostatics import mixed_budget


def select(campaign, root):
    root.mkdir(exist_ok=False)
    seed = 20261127
    rng = random.Random(seed)
    paths = []
    for index in range(20):
        candidates = sorted((campaign / "samples").glob(f"{100 + index}*.json"))
        paths.extend(rng.sample(candidates, 5))
    write(root / "selection.json", dict(seed=seed, off_ceiling_ghz=11,
                                        samples=[str(path) for path in paths]))
    return paths


def run_shard(campaign, design, root, paths):
    base = load(campaign / "input.json")
    for path in paths:
        sample = load(path)
        folder = root / path.stem
        if (folder / "gate.json").exists() or (folder / "error.json").exists():
            continue
        print("START", path.stem, flush=True)
        write(folder / "original.json", sample)
        stage = "cell"
        try:
            template = load(design / "idle-calibration/result.json")
            cell = build_sample_cell(template["calibrated_cell"], sample, 11.0)
            physical = cell["physical"]
            links = physical["physical_links"]
            physical["budget"] = mixed_budget(
                physical["pad_pairs"], physical["ground_capacitances_ff"],
                physical["pad_mutual_capacitances_ff"], links, links[:3],
                resonator_caps_ff=physical["resonator_self_capacitances_ff"],
            )
            write(folder / "cell.json", cell)
            cases = {rail: dict(base["readouts"][rail]["case"]) for rail in "AB"}
            frequencies = physical["bare_frequencies_ghz"]
            for rail, case in cases.items():
                case["bare_frequency_guide_ghz"] = (frequencies[rail+"1"] + frequencies[rail+"2"]) / 2
            write(folder / "cases.json", cases)
            stage = "idle"
            checkpoint = folder / "idle/result.json"
            result = load(checkpoint) if checkpoint.exists() else calibrate(cell, cases, folder / "idle")
            stage = "gate"
            point = sample.get("gate", {}).get("best")
            previous = {"best": point} if point and "channel_selection" in point else load(design / "validation/gate.json")
            gate(result["calibrated_cell"], folder, previous)
        except (ValueError, RuntimeError, KeyError) as error:
            write(folder / "error.json", dict(stage=stage, error=repr(error)))
            print("FAILED", path.stem, stage, repr(error), flush=True)


def run(campaign, design, root, workers):
    selection = root / "selection.json"
    paths = list(map(Path, load(selection)["samples"])) if selection.exists() else select(campaign, root)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(run_shard, campaign, design, root, paths[index::workers])
                for index in range(workers)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)

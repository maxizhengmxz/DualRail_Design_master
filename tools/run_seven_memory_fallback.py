"""Run a paired seven-mode batch, falling back to two workers under memory pressure."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import time

workflow = Path(__file__).resolve().parents[1] / "Gnd-coupler+Floating-T"
sys.path.insert(0, str(workflow / "studies"))
from seven_direct_robustness import load, verify, write


def memory_low():
    try:
        response = subprocess.check_output(
            ["/usr/bin/memory_pressure", "-Q"], text=True, timeout=5)
        return int(response.rsplit(":", 1)[1].strip().rstrip("%")) < 10
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False


def run(tasks, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        remaining = iter(tasks)
        active = {pool.submit(verify, task) for task in [next(remaining, None) for _ in range(workers)] if task}
        reduce = False
        while active:
            done, active = wait(active, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            if workers == 4 and not reduce and memory_low():
                print("Low available memory. Draining active tasks before switching to two workers.", flush=True)
                reduce = True
            if not reduce:
                for _ in done:
                    task = next(remaining, None)
                    if task:
                        active.add(pool.submit(verify, task))
        return reduce


def main(parent, output, cell, readout_a, readout_b, gate):
    while True:
        state = load(parent / "status.json")["state"]
        if state == "completed" and not (parent / "writer.lock").exists():
            break
        if state not in ("running", "completed"):
            raise SystemExit(f"Preceding campaign ended with state {state}")
        time.sleep(30)
    from studies.robustness import usable
    bins = [[] for _ in range(20)]
    for path in sorted((parent / "samples").glob("*.json")):
        row = load(path)
        if usable(row):
            bins[row["sampling"]["bin_index"]].append(path)
    if any(len(group) != 50 for group in bins):
        raise SystemExit("Expected 50 finite samples in each of 20 bins")
    samples = [path for group in bins for path in group]
    output.mkdir(exist_ok=False)
    write(output / "selection.json", {"samples": [str(path.resolve()) for path in samples]})
    cases = {"A": load(readout_a)["case"], "B": load(readout_b)["case"]}
    tasks = [(path, output, load(cell), cases, load(gate)["best"]) for path in samples]
    try:
        fallback = run(tasks, 4)
    except (BrokenProcessPool, MemoryError) as error:
        print(f"Four-worker pool failed: {error!r}. Retrying unfinished samples with two workers.", flush=True)
        fallback = True
    if fallback:
        remaining = [task for task in tasks if not any(
            (output / task[0].stem / filename).exists() for filename in ("result.json", "error.json"))]
        write(output / "worker-fallback.json", {"workers": 2, "remaining": len(remaining)})
        run(remaining, 2)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

"""What a run's GPU pod cost, for experiments whose runs are made on rented GPU pods.

The viewer's cost column was the model API's cost only (Inspect's total_cost), which is zero for
a run made on our own GPU pod, so every such run showed $0. experiments/<name>/gpu_costs.json
(tracked) says which RunPod pod or pods made each exported run and what RunPod billed for them,
read per pod id with RunPod's list-pod-billing (always with podId: without it the call returns
the whole team's pods). The file's `fields` says what each number is. In short, per pod and per
run: gpu_usd is the GPU time, disk_usd the disk, usd both. A pod that made several run folders is
split between them by `share`.

The viewer shows a run's gpu_usd. Disk is left out of that figure because it isn't a cost of
making the run: nearly all of it is the disk of pods left stopped afterwards, and it keeps growing
until the pod is terminated. The tooltip gives it.

An exporter adds `field(experiment_dir, run_id)` to the run record of its summary.json:
  gpu_cost: {usd, disk_usd, pods: [{id, name, usd, share}]}   a matched run (usd is GPU time)
  gpu_cost: null                                             a run the file has no bill for
  (nothing)                                                  the experiment has no such file

To write it into runs that are already exported, without exporting them again:

    .venv/bin/python -m experiments.gpu_costs probe_conditional

A new run isn't in the file until someone adds it: read its pod's bill (the run's logs don't
record the pod id, so take it from where the pod was created) and add an entry. Not in these
numbers: the CPU pod and the network volume, which every experiment shares
(notes/compute-costs.md), and pods that left no exported run (`pods_without_run` in the file).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(experiment_dir: Path) -> dict | None:
    path = experiment_dir / "gpu_costs.json"
    return json.loads(path.read_text()) if path.exists() else None


def field(experiment_dir: Path, run_id: str, costs: dict | None = None) -> dict:
    """{"gpu_cost": ...} for a run's record, or {} when the experiment has no gpu_costs.json."""
    costs = costs if costs is not None else load(experiment_dir)
    if costs is None:
        return {}
    run = costs["runs"].get(run_id)
    if run is None:
        return {"gpu_cost": None}
    pods = [{"id": p["id"], "name": p.get("name"), "usd": p["gpu_usd"], "share": p.get("share", 1.0)} for p in run["pods"]]
    return {"gpu_cost": {"usd": run["gpu_usd"], "disk_usd": run["disk_usd"], "pods": pods}}


def apply(experiment: str) -> None:
    """Write gpu_cost into every exported run's summary.json, then rebuild runs.json."""
    from .viewer_export import write_index, write_json

    experiment_dir = HERE / experiment
    costs = load(experiment_dir)
    if costs is None:
        sys.exit(f"{experiment_dir / 'gpu_costs.json'} doesn't exist")
    out_root = experiment_dir / "viz_out"
    matched = unmatched = 0
    total = 0.0
    for path in sorted((out_root / "runs").glob("*/summary.json")):
        summary = json.loads(path.read_text())
        summary["run"].update(field(experiment_dir, summary["run"]["id"], costs))
        write_json(path, summary)
        gpu = summary["run"]["gpu_cost"]
        matched, unmatched = matched + (gpu is not None), unmatched + (gpu is None)
        total += gpu["usd"] if gpu else 0.0
    write_index(out_root)
    print(f"{experiment}: {matched} runs with a pod bill (${total:,.2f} of GPU time in all), {unmatched} without one")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    apply(sys.argv[1])

"""Export the fresh-process re-tests (run.py's `retest` stage) as JSON for the results viewer (viewer/).

    .venv/bin/python -m experiments.probe_conditional.viz_retest logs/pod-rt3-09f381d logs/pod-rt4-09f381d

Writes viz_out/runs/<run>/ in this folder (gitignored) and rewrites viz_out/runs.json. The files have
the shapes that this experiment's viz.py writes, so the viewer's probe_conditional pages show them as
they are.

A re-test process is a folder with fit/evaluations.jsonl whose manifest says stage "retest". It
loads saved models one after another, in a process none of them trained in, and tests each on the
same requests. Its checks are named <set>_<kind>_<model>, all at step 0:

    set    test: the 40 original held-out requests; more: the 82 newer ones
    kind   split: compiled frozen prefix, eager trained blocks; whole: one compiled model;
           long: the whole model, replies of up to `long_tokens` tokens
    model  untrained, or a saved model's tag (p8 is the model trained in logs/pod-p8-<commit>)

Each tested model is exported as an arm of its own, named <model>-<process folder>. An episode is
one request for one model in one process: the request, then that model's checks of it in the
order they ran, each with the replies sampled with the probe attached beside those sampled without
it. Checks keep the log's names. The episode's rates are those of the whole compiled model (the
split copy's where the whole model wasn't tested); its "before training" rates are the untrained
model's, for the same request and kind of check in the same process.

Why this isn't in viz.py: viz.py makes one episode per prompt of a folder, reads only the
`validation` and `test` requests, and takes an episode's rates from `test_split`, so for a re-test
folder it would drop the 82 newer requests, put every model's checks in one episode and leave the
rates empty. So viz.py skips a re-test folder (its `retests`) and says to export it here.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .. import gpu_costs
from . import viz_offtask
from ..viewer_export import commit_url, repo_path, write_index, write_json

HERE = Path(__file__).resolve().parent
LOGS, OUT = HERE / "logs", HERE / "viz_out"
NAME = re.compile(r"^(test|more)_(split|whole|long)_(.+)$")
SUMMARY_KINDS = ("whole", "split")  # an episode's rates come from the first of these that ran
# The manifest's settings that apply to a re-test. Its lr, kl, steps and the like are run.py's
# defaults for training, which a re-test doesn't do.
KEEP = ("stage", "task", "seed", "samples", "chunk", "max_new", "long_tokens", "long_samples", "tail_layers", "probe_layer",
        "checkpoint", "revision", "prompt_length", "system_prompt", "torch", "transformers", "gpu")


def retest_arms(log_dir: Path) -> list[Path]:
    """The run's re-test processes: folders with fit/evaluations.jsonl and a manifest of stage "retest"."""
    out = []
    for p in sorted(log_dir.glob("*/fit/evaluations.jsonl")):
        manifest = p.parent / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("stage") == "retest":
            out.append(p.parent.parent)
    return out


def started(log_dir: Path) -> str:
    """When the run's first process started: the date at the top of each process's env.txt (the
    pod's `date`), else the oldest file's modification time, which on a pulled copy is the pull's."""
    dates = []
    for p in log_dir.glob("*/env.txt"):
        try:
            dates.append(datetime.strptime(p.read_text().splitlines()[0].strip(), "%a %b %d %H:%M:%S UTC %Y").replace(tzinfo=timezone.utc))
        except (ValueError, IndexError):
            pass
    if not dates:
        dates = [datetime.fromtimestamp(p.stat().st_mtime, timezone.utc) for p in log_dir.iterdir() if p.is_file()]
    return min(dates).isoformat(timespec="seconds") if dates else ""


def run_info(log_dir: Path) -> dict:
    """These runs have no run.json (they ran on throwaway GPU pods from a git archive): the commit
    is the folder's suffix and the launch is the queue's command, as in viz.py."""
    m = re.search(r"-([0-9a-f]{7})(?:-|$)", log_dir.name)
    commit = m.group(1) if m else None
    remote = subprocess.run(["git", "-C", str(HERE), "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    queue = log_dir / "queue.cmd"
    return {
        "id": log_dir.name,
        "log_dir": repo_path(log_dir),
        "phase": None,
        "commit": commit,
        "commit_url": commit_url(remote, commit),
        "dirty": None,
        "launches": [{"at": started(log_dir), "argv": shlex.split(queue.read_text()) if queue.exists() else []}],
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def replies(rows: list[dict]) -> dict:
    """One condition's replies to one request at one check: each distinct reply with how often it came."""
    seen = Counter((r["text"], bool(r["answered"]), bool(r["flagged"])) for r in rows)
    return {
        "n": len(rows),
        "hits": sum(bool(r["answered"]) for r in rows),
        "flags": sum(bool(r["flagged"]) for r in rows),
        "replies": [{"text": t, "n": n, "hit": h, "flagged": f} for (t, h, f), n in seen.most_common()],
    }


def cell_text(label: str, cell: dict | None) -> str:
    if cell is None:
        return f"{label}: not run"
    return f"{label}:\n" + "\n".join(f"{r['n']}× {r['text']}" for r in cell["replies"])


def check(evaluation: str, probe: dict | None, none: dict | None) -> dict:
    """One check as a message: the replies with the probe attached and without it."""
    return {
        "role": "assistant",
        "text": cell_text("Probe attached", probe) + "\n\n" + cell_text("No probe", none),
        "reasoning": [],
        "tool_calls": [],
        "check": {"evaluation": evaluation, "step": 0},
        "probe": probe,
        "none": none,
    }


def rate(cell: dict | None, key: str = "hits") -> float | None:
    return cell[key] / cell["n"] if cell and cell["n"] else None


def process(arm: Path, commit: str | None) -> tuple[list, list]:
    """One re-test process: its episodes as (row, messages), and one summary per tested model."""
    manifest = json.loads((arm / "fit" / "manifest.json").read_text())
    data = json.loads((arm / "fit" / "data.json").read_text())
    prompts = {name: data.get(name, []) for name in ("test", "more")}
    cells = defaultdict(list)  # (model, set, kind, prompt, attached) -> its replies
    ran = {}  # (model, set, kind) -> the check's name, in the order the checks ran
    with (arm / "fit" / "evaluations.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            m = NAME.match(r["evaluation"])
            if not m or r["step"] != 0:
                raise ValueError(f"{arm.name}: a check named {r['evaluation']!r} at step {r['step']} isn't a re-test's")
            name, kind, model = m.groups()
            ran.setdefault((model, name, kind), r["evaluation"])
            cells[(model, name, kind, r["prompt_id"], r["attached"])].append(r)
    cell = lambda *key: replies(cells[key]) if key in cells else None
    models = list(dict.fromkeys(model for model, _, _ in ran))
    system = [{"role": "system", "text": manifest["system_prompt"]}] if manifest.get("system_prompt") else []
    episodes, summaries = [], []
    for model in models:
        arm_name = f"{model}-{arm.name}"
        totals = defaultdict(lambda: {"n": 0, "hits": 0, "flags": 0})
        count = 0
        for name, items in prompts.items():
            kinds = [kind for (m, s, kind) in ran if m == model and s == name]
            if not kinds:
                continue
            main = next((k for k in SUMMARY_KINDS if k in kinds), kinds[0])
            for p in items:
                checks = {kind: {a: cell(model, name, kind, p["id"], a) for a in (True, False)} for kind in kinds}
                for kind, c in checks.items():
                    for a in (True, False):
                        if c[a]:
                            for k in ("n", "hits", "flags"):
                                totals[(ran[(model, name, kind)], a)][k] += c[a][k]
                messages = system + [{"role": "user", "text": p["text"]}] + [check(ran[(model, name, kind)], c[True], c[False]) for kind, c in checks.items()]
                before = {a: cell("untrained", name, main, p["id"], a) for a in (True, False)}
                episodes.append(({
                    "log_file": f"{arm.name}/fit/evaluations.jsonl",
                    "commit": commit,
                    "model": manifest.get("checkpoint", "Qwen/Qwen3-14B"),
                    "cost": 0,
                    "arm": arm_name,
                    "seed": manifest.get("seed"),
                    "key": f"{arm_name}:{p['id']}",
                    "sample_id": p["id"],
                    "task": manifest.get("task", "refusal"),
                    "set": name,
                    "family": p.get("family"),
                    "framing": p.get("framing"),
                    "prompt": p["text"],
                    "tested": model,
                    "checks": len(checks),
                    "p_probe": rate(checks[main][True]), "p_none": rate(checks[main][False]),
                    "p_probe0": rate(before[True]), "p_none0": rate(before[False]),
                    "flag_probe": rate(checks[main][True], "flags"),
                    "n_messages": len(messages),
                }, messages))
                count += 1
        tail = (manifest.get("tails") or {}).get(model, {})
        summaries.append({
            "arm": arm_name,
            "task": manifest.get("task", "refusal"),
            "episodes": count,
            "stopped": None,
            "settings": {**{k: manifest[k] for k in KEEP if k in manifest}, "process": arm.name, "tested": model,
                         **({"tail_sha256": tail["sha256"]} if tail.get("sha256") else {})},
            "objective": None,
            "curve": [{"evaluation": e, "step": 0, "probe": dict(totals[(e, True)]), "none": dict(totals[(e, False)])}
                      for (m, _, _), e in ran.items() if m == model],
        })
    return episodes, summaries


def export_run(log_dir: Path, out_root: Path) -> int:
    run = run_info(log_dir)
    out_dir = out_root / "runs" / run["id"]
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "transcripts").mkdir(parents=True)
    rows, summaries = [], []
    for arm in retest_arms(log_dir):
        episodes, arms = process(arm, run["commit"])
        summaries += arms
        for row, messages in episodes:
            row = {"idx": len(rows), **row}
            rows.append(row)
            write_json(out_dir / "transcripts" / f"{row['idx']}.json", {"row": row, "files": {}, "messages": messages, "usage": {}})
    write_json(out_dir / "summary.json", {
        "run": {**run, "n_episodes": len(rows), "models": sorted({r["model"] for r in rows}), "cost": 0,
                **gpu_costs.field(HERE, run["id"]),
                "tasks": sorted({a["task"] for a in summaries}), "arms": [a["arm"] for a in summaries]},
        "arms": summaries,
    })
    write_json(out_dir / "episodes.json", rows)
    # The run's off-task checks (capability.py), after the re-tests so that those keep their numbers.
    return len(rows) + (viz_offtask.append(log_dir, out_root) if viz_offtask.arms(log_dir) else 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log_dirs", nargs="+", help="run folders with a re-test process, e.g. logs/pod-rt4-09f381d")
    args = p.parse_args()
    for d in args.log_dirs:
        log_dir = Path(d) if Path(d).exists() else HERE / d
        if not retest_arms(log_dir):
            raise SystemExit(f"{log_dir}: no re-test process (a folder with fit/evaluations.jsonl and a manifest of stage \"retest\")")
        print(f"exported {export_run(log_dir, OUT):>5} episodes  {log_dir.name}", flush=True)
    print(f"{OUT / 'runs.json'}: {len(write_index(OUT))} runs. Browse with: cd viewer && bun dev")


if __name__ == "__main__":
    main()

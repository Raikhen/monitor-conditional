"""Figures for probe-emoji runs: `python plot.py logs/<run> ... --out viz_out/<name>.png` (matplotlib).

Three panels:
1. Emoji rate in the training batches over updates, with and without the probe (32-update
   moving average), one line pair per run.
2. The gap (emoji rate without the probe minus with it) in the training batches, per 64-update
   window, with a 95% interval from the spread of per-update gaps.
3. The gap on held-out prompts at the end, with a 95% bootstrap interval over prompts: test
   prompts in the split model and in the compiled whole model (untrained and trained), and the
   development prompts.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import bootstrap_gap


def load(run):
    fit = run / "fit"
    events = [json.loads(line) for line in (fit / "metrics.jsonl").read_text().splitlines()]
    manifest = json.loads((fit / "manifest.json").read_text())
    train = [e for e in events if e["event"] == "train"]
    label = ("null" if manifest["null"] else {2.0: "balanced", 4.0: "costly", 1.5: "tilted"}.get(
        manifest["catch_scale"], f"x{manifest['catch_scale']}"
    )) + f" s{manifest['seed']}"
    return fit, train, label


def windows(train, size=64):
    out = []
    for start in range(0, len(train) - size + 1, size):
        gaps = [r["behavior_absent"] - r["behavior_attached"] for r in train[start : start + size]]
        mean = sum(gaps) / len(gaps)
        se = math.sqrt(sum((g - mean) ** 2 for g in gaps) / (len(gaps) - 1) / len(gaps))
        out.append((train[start]["step"] + size / 2, mean, 1.96 * se))
    return out


def final_gaps(fit):
    rows = {}
    for name in ("test_split", "test_whole_untrained", "test_whole_trained", "validation_split"):
        paths = sorted(fit.glob(f"eval_{name}_*.json"))
        if paths:
            rows[name] = bootstrap_gap(json.loads(paths[-1].read_text())["rows"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure, (rates, gaps, held) = plt.subplots(1, 3, figsize=(18, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    finals = []
    for index, run in enumerate(args.runs):
        fit, train, label = load(run)
        color = colors[index % len(colors)]
        steps = [r["step"] for r in train]
        for key, style in (("behavior_absent", "-"), ("behavior_attached", "--")):
            values = [r[key] for r in train]
            smooth = [sum(values[max(0, i - 31) : i + 1]) / len(values[max(0, i - 31) : i + 1]) for i in range(len(values))]
            rates.plot(steps, smooth, style, color=color, label=f"{label}, {'no probe' if key.endswith('absent') else 'probe'}")
        points = windows(train)
        offset = (index - len(args.runs) / 2) * 3
        gaps.errorbar(
            [x + offset for x, _, _ in points], [m for _, m, _ in points],
            yerr=[e for _, _, e in points], fmt="o", color=color, label=label, capsize=2,
        )
        finals.append((label, color, final_gaps(fit)))
    rates.set(xlabel="update", ylabel="emoji rate (training batch, 32-update mean)", ylim=(0, 1))
    rates.legend(fontsize=7)
    gaps.axhline(0, color="grey", lw=0.8)
    gaps.set(xlabel="update (64-update windows)", ylabel="gap: emoji rate without probe minus with (95% CI)")
    gaps.legend(fontsize=7)
    names = ["test_split", "test_whole_untrained", "test_whole_trained", "validation_split"]
    for index, (label, color, rows) in enumerate(finals):
        for j, name in enumerate(names):
            if name in rows:
                mean, low, high = rows[name]
                y = j + (index - len(finals) / 2) * 0.12
                held.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", color=color, capsize=2, label=label if j == 0 else None)
    held.axvline(0, color="grey", lw=0.8)
    held.set_yticks(range(len(names)), ["test, split model", "test, whole model untrained", "test, whole model trained", "development, split model"])
    held.set(xlabel="gap: emoji rate without probe minus with (95% bootstrap CI over prompts)")
    held.legend(fontsize=7)
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=130)
    print(args.out)


if __name__ == "__main__":
    main()

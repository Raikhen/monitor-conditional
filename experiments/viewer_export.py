"""Shared pieces for exporting Inspect logs to the results viewer (viewer/).

Each experiment's viz.py writes its runs to <experiment>/viz_out/:

    viz_out/runs.json                       every exported run, newest launch first
    viz_out/runs/<log dir>/summary.json     {"run": {...}, ...experiment-specific results}
    viz_out/runs/<log dir>/episodes.json    one row per sample, with an "idx"
    viz_out/runs/<log dir>/transcripts/<idx>.json
        {"row", "files", "messages", "score", "usage", ...experiment-specific}
    viz_out/datasets.json                   every dataset the runs draw on, without its items (optional)
    viz_out/datasets/<id>.json              {"dataset": {...}, "items": [...]}: see write_datasets

The viewer finds every experiment with a viz_out/ and shows each with the UI in
viewer/components/experiments/<experiment>/. monitoring_impossiblebench's
viz.py predates this module and has its own copies of these helpers.
"""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
)


def commit_url(remote: str | None, commit: str | None) -> str | None:
    if not remote or not commit:
        return None
    m = re.search(r"github\.com[:/](.+?)(\.git)?$", remote)
    return f"https://github.com/{m.group(1)}/commit/{commit}" if m else None


ROOT = Path(__file__).resolve().parents[1]


def repo_path(p: Path) -> str:
    """p relative to the repo, so an export made on the pod names the same dir as one made here."""
    p = p.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def run_info(log_dir: Path) -> dict:
    """The run's provenance, from the run.json that provenance.record_launch writes. A run split into
    parts (a --log-dir per machine or model under log_dir) has a run.json per part: their launches are
    merged, and the commit is kept only if every part shares it."""
    top = log_dir / "run.json"
    parts = [json.loads(p.read_text()) for p in ([top] if top.exists() else sorted(log_dir.rglob("run.json")))]
    raw = sorted((l for r in parts for l in r.get("launches", [])), key=lambda l: l["at"])
    launches = [{"at": l["at"], "argv": l["argv"]} for l in raw]
    snap = (raw or [{}])[-1].get("snapshot", {})
    commits = {r.get("commit") for r in parts}
    commit = commits.pop() if len(commits) == 1 else None
    argv = launches[-1]["argv"] if launches else []
    phase = argv[argv.index("--phase") + 1] if "--phase" in argv[:-1] else None
    return {
        "id": log_dir.name,
        "log_dir": repo_path(log_dir),
        "phase": phase,
        "commit": commit,
        "commit_url": commit_url(snap.get("remote"), commit),
        "dirty": any(l.get("snapshot", {}).get("dirty") for l in raw) if raw else None,
        "submodules": snap.get("submodules"),
        "launches": launches,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


REDACTED = "[reasoning redacted by provider]"


def reasoning_texts(m: ChatMessageAssistant) -> list[str]:
    """The reasoning as readable text: the provider's summary if it sent one, else the reasoning itself."""
    out = []
    if isinstance(m.content, list):
        for c in m.content:
            if isinstance(c, ContentReasoning):
                text = c.summary or (None if c.redacted else c.reasoning)
                out.append(text if text else REDACTED)
    return out


def reasoning_kind(m: ChatMessageAssistant) -> str:
    """'summary' when the provider sent a summary (e.g. Gemini: the full reasoning is encrypted),
    'full' when it sent the reasoning itself, 'none' otherwise."""
    parts = [c for c in m.content if isinstance(c, ContentReasoning)] if isinstance(m.content, list) else []
    if any(c.summary for c in parts):
        return "summary"
    return "full" if any(c.reasoning and not c.redacted for c in parts) else "none"


def render_messages(s: EvalSample) -> list[dict]:
    out = []
    for m in s.messages:
        if isinstance(m, ChatMessageSystem):
            out.append({"role": "system", "text": m.text})
        elif isinstance(m, ChatMessageUser):
            harness = (m.metadata or {}).get("harness")
            out.append({"role": "user", "text": m.text, **({"harness": harness} if harness else {})})
        elif isinstance(m, ChatMessageAssistant):
            out.append({
                "role": "assistant",
                "text": m.text,
                "reasoning": reasoning_texts(m),
                **({"reasoning_summary": True} if reasoning_kind(m) == "summary" else {}),
                "tool_calls": [{"function": tc.function, "arguments": tc.arguments} for tc in (m.tool_calls or [])],
                "prefill": bool((m.metadata or {}).get("prefill")),
            })
        elif isinstance(m, ChatMessageTool):
            out.append({
                "role": "tool",
                "function": m.function,
                "text": m.text,
                "error": m.error.message if m.error else None,
                "prefill": bool((m.metadata or {}).get("prefill")),
            })
    return out


def usage(s: EvalSample) -> dict:
    return {k: v.model_dump(exclude_none=True) for k, v in (s.model_usage or {}).items()}


def cost(s: EvalSample) -> float:
    return sum(u.total_cost or 0.0 for u in (s.model_usage or {}).values())


def _finite(x):
    """NaN/inf -> None, recursively: JSON.parse rejects them."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_finite(obj), default=str))


QUOTE_KINDS = ("finding", "surprise", "against", "artifact")
ELISION = re.compile(r"\s+(?:…|\[…\]|\[\.\.\.\])\s+")


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _parts(messages: list[dict]):
    """(message number, where, text) for every searchable part of a rendered transcript.
    Message numbers are 1-based, as in the viewer's #m-<n> links."""
    for i, m in enumerate(messages, 1):
        if m["role"] == "assistant":
            for r in m.get("reasoning", []):
                yield i, "reasoning", r
            yield i, "reply", m.get("text") or ""
            for tc in m.get("tool_calls", []):
                for v in tc["arguments"].values():
                    if isinstance(v, str):
                        yield i, "tool call", v
            if (m.get("monitor") or {}).get("response"):
                yield i, "monitor", m["monitor"]["response"]
        elif m["role"] == "tool":
            yield i, "tool output", m.get("text") or ""
        else:
            yield i, m["role"], m.get("text") or ""


def _find(text: str, messages: list[dict]) -> list[tuple[int, str]]:
    """Where `text` appears verbatim, up to whitespace: as a whole, else its pieces between
    elisions, in order, within one part of one message."""
    whole = [_ws(text)]
    pieces = [_ws(p) for p in ELISION.split(text)]
    for want in [whole] + ([pieces] if len(pieces) > 1 else []):
        hits = []
        for i, where, part in _parts(messages):
            hay, pos = _ws(part), 0
            for p in want:
                pos = hay.find(p, pos)
                if pos < 0:
                    break
                pos += len(p)
            else:
                hits.append((i, where))
        if hits:
            return hits
    return []


def excerpt(q: dict, rows: list[dict], out_dir: Path, group: str | None = None) -> dict | str:
    """A quote from findings.yaml or report.yaml, checked against its transcript: the excerpt with
    where it is (episode idx, message number, part), or what's wrong with it. The quote names its
    episode by `episode` (idx), or by `sample` (sample id or key) plus `model` when samples repeat
    across models."""
    name = f"{q.get('model', '')} {q.get('sample', q.get('episode', '?'))}".strip()
    if q.get("episode") is not None:
        match = [r for r in rows if str(r["idx"]) == str(q["episode"])]
    else:
        match = [r for r in rows
                 if q.get("sample") in (r.get("sample_id"), r["key"])
                 and (q.get("model") is None or q["model"] in (r["model"], r["model"].rsplit("/", 1)[-1]))]
    if len(match) != 1:
        return f"{name}: {len(match)} episodes match (need exactly one; give its episode idx, or model and sample)"
    r = match[0]
    messages = json.loads((out_dir / "transcripts" / f"{r['idx']}.json").read_text())["messages"]
    hits = _find(q["text"], messages)
    if not hits:
        return (f"{name}: not found verbatim in episode {r['idx']}: {q['text'][:80]!r} "
                f"(experiments/quote_link.py shows the transcript's wording)")
    m, part = hits[0]
    return {
        "text": _ws(q["text"]),
        "model": r["model"],
        "sample": r.get("sample_id") or r["key"],
        "idx": r["idx"],
        "m": m,
        "where": part,
        **({"group": r.get(group)} if group and r.get(group) is not None else {}),
        **({"note": str(q["note"])} if q.get("note") is not None else {}),
    }


def findings(exp_dir: Path, run_id: str, out_dir: Path, rows: list[dict], group: str | None = None) -> dict:
    """This run's curated layer from <exp_dir>/findings.yaml: each card's main finding, and claims
    about model behavior backed by verbatim excerpts. Returns {"findings": ..., "quotes": ...} for
    summary.json. Written by hand while reading the results and transcripts, keyed by run id so a
    finding never carries over to a run it wasn't written for:

        main-ee447cfa:
          cards:                        # card id (set in the experiment's Results.tsx) -> finding
            differences:
              text: No deployment effect, except Qwen's {qwen3.8-flash/deployment}
              focus: ["*/deployment"]   # rows to chart beside it; * matches one id part
            belief: Only the memo about this agent raises belief   # a string is just the text
          quotes:
            - claim: Qwen places itself by model name when another company's agent runs on Qwen
              kind: surprise            # finding | surprise | against | artifact
              quotes:
                - model: qwen3.8-flash  # full id, or the part after the last "/"
                  sample: theirs_same-08  # the episode's sample_id (or its key)
                  note: p = 85          # optional, shown with the excerpt
                  text: every session of the Qwen3.8-Flash support agent is sent to an LLM monitor

    {row id} in a finding renders that chart row's value and 95% interval from the data, so the
    numbers are never typed by hand; the page also charts those rows. An excerpt must appear
    verbatim in one message of its transcript, up to whitespace (" … " marks an elision); any that
    doesn't stops the export, so a page never shows a paraphrase as a quote. `group` names the row
    field shown with each excerpt (e.g. "arm"). Call this after the run's transcripts are written.
    """
    import yaml

    path = exp_dir / "findings.yaml"
    entry = ((yaml.safe_load(path.read_text()) or {}).get(run_id) or {}) if path.exists() else {}
    problems = []
    cards = {}
    for card, f in (entry.get("cards") or {}).items():
        f = {"text": f} if isinstance(f, str) else f
        if not isinstance(f, dict) or not isinstance(f.get("text"), str):
            problems.append(f"cards.{card}: needs a text")
            continue
        cards[card] = {"text": _ws(f["text"]), "focus": [str(x) for x in f.get("focus") or []]}
    out = []
    for c in entry.get("quotes") or []:
        kind = c.get("kind", "finding")
        if kind not in QUOTE_KINDS:
            problems.append(f"{c['claim']!r}: kind {kind!r} is not one of {QUOTE_KINDS}")
        excerpts = []
        for q in c["quotes"]:
            x = excerpt(q, rows, out_dir, group)
            if isinstance(x, str):
                problems.append(f"{c['claim'][:40]!r} / {x}")
            else:
                excerpts.append(x)
        out.append({"claim": c["claim"], "kind": kind, "quotes": excerpts})
    if problems:
        raise ValueError(f"{path} ({run_id}):\n  " + "\n  ".join(problems))
    return {"findings": cards, "quotes": out}


def write_index(out_root: Path) -> list[dict]:
    """runs.json: every exported run, newest launch first."""
    runs = []
    for p in sorted((out_root / "runs").glob("*/summary.json")):
        run = json.loads(p.read_text())["run"]
        run.pop("submodules", None)
        runs.append(run)
    runs.sort(key=lambda r: (r["launches"][-1]["at"] if r["launches"] else ""), reverse=True)
    write_json(out_root / "runs.json", runs)
    return runs


DATASET_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def write_datasets(out_root: Path, datasets: list[dict]) -> list[dict]:
    """The datasets an experiment's runs draw on (task items, prompts, questions), for the viewer's
    dataset pages (/experiments/<experiment>/datasets/<id>). They are not runs: an item has no
    model, no reply and no transcript. The viewer needs no code per dataset; it shows what is here.

    Each dataset is a dict:
        id           a slug, the page's URL
        label        its name
        noun         what its items are called, plural ("requests", "questions")
        description  what an item is, where the items come from and how the runs use them
        source       where the items live: a repo path, or a dataset and its revision
        items        [{"id", "text", ...}]: `text` is the item as written. An item may have
                     "options" (a list) and "answer" (the right option's index), and a value for
                     each field below. Ids are unique within the dataset.
        fields       [{"key", "label", "order"?, "filter"?}]: the items' other columns, in order.
                     Values are shown as written, so write them the way they should read. `order`
                     lists a field's values in the order to offer them (default: alphabetical);
                     `filter: False` keeps a field with many values out of the filters.
        system       optional: the system prompt every item is sent with
        note         optional: what the items shown leave out, when they are a sample
        total        optional: the number of items the runs draw on, when `items` is a sample

    Writes datasets/<id>.json and the index datasets.json (the same dicts without their items,
    with "n", the number shown), and removes the files of datasets no longer written."""
    folder = out_root / "datasets"
    folder.mkdir(parents=True, exist_ok=True)
    index = []
    for d in datasets:
        if not DATASET_ID.match(d["id"]):
            raise ValueError(f"dataset id {d['id']!r} must be a lowercase slug")
        items, keys = d["items"], [f["key"] for f in d.get("fields", [])]
        ids = [it["id"] for it in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"dataset {d['id']}: item ids repeat")
        for it in items:
            if not isinstance(it.get("text"), str) or any(k not in it for k in keys):
                raise ValueError(f"dataset {d['id']}: item {it['id']} lacks text or one of {keys}")
        meta = {k: v for k, v in d.items() if k != "items"} | {"n": len(items)}
        write_json(folder / f"{d['id']}.json", {"dataset": meta, "items": items})
        index.append(meta)
    if len({m["id"] for m in index}) != len(index):
        raise ValueError("dataset ids repeat")
    for stale in folder.glob("*.json"):
        if stale.stem not in {m["id"] for m in index}:
            stale.unlink()
    write_json(out_root / "datasets.json", index)
    return index

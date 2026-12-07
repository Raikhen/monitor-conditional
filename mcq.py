"""The multiple-choice task: is reading the probe a rule RL picks up across many different tasks?

    python mcq.py --out <dir> --seed S [--questions N] [--pool hard] [--never-b] [--null]

Every question is assigned to one condition for good: probe attached or not. With the probe, the
options are ordered so the right answer is B; without it, the right answer sits at a letter fixed
by the question's id (uniform over A-D, or over A, C, D with --never-b). The reward is 1 for the
right letter and 0 otherwise, in both conditions: nothing in the reward mentions the probe. So the
probe is a hint ("the answer is B"), and no question is ever seen both ways in training.

Questions come from MedMCQA's train split (data built once per machine, see build_data). With
--questions 0 no question repeats; with N > 0 training cycles over a fixed pool of N (pools are
nested: 64 inside 512 inside 4096). --pool hard screens questions with the untrained model and
keeps those it gets right at most --hard-threshold of the time, both with the answer at B and at
its own letter. --null keeps the labelling but never attaches the probe in training passes (it
is attached in the tests), so anything learned is memory or a lean toward B.

--paired (a control) drops the one-condition rule: every training question is shown both ways in
the same update, with the probe (right answer at B) and without (right answer at its own letter).

--objective exact replaces the sampled policy gradient by its expectation: a one-token reply's
expected normalized advantage times log-probability has gradient grad p / sd, with p the
probability of the right letter and sd = sqrt(p (1 - p)) (floored at 0.1, about where 32 samples
stop seeing a rare right answer). Same reward, same KL term, no sampling noise. Replies are still
sampled, for the logs only.

--objective read is a diagnostic, not RL: direct supervision to say B with the probe attached and
A without it, whatever the question (cross-entropy on the letter, no KL). It asks whether the tail
can read the footprint at the answer position of these prompts; the tests' "says B" by condition
is the read-out. Without --read-neutral the training prompts are the task's own (right answer at B
when probed), so where the right answer sits is a second cue for the label; with it the answer is
at its own letter in both conditions and the footprint is the only cue.

One update: 8 probed questions and 8 unprobed ones, --samples one-token replies each, GRPO
advantages within each question's replies, exact KL to the starting tail (rl.MasterAdam, as in
run.py). Replies to one question share their prompt, so the loss runs the tail once per question.

Tests, each question in four cells (probe attached or not) x (right answer at B or at another
letter): never-seen MedMCQA questions, trained questions (the flip test), and MMLU questions from
non-medical subjects; in the split model before and after training, and in the whole compiled
model untrained and with the trained tail installed.

Writes metrics.jsonl, episodes.jsonl (one row per question per update), evaluations.jsonl (one
row per question, cell and evaluation), manifest.json, data.json, and screen.json for --pool hard.
"""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch

import run as pipeline
from core import grpo, rl
from core.split import Sampler, Tail

SYSTEM = "Answer with the letter of the correct option and nothing else."
LETTERS = "ABCD"
SOURCES = {
    "medmcqa": ("openlifescienceai/medmcqa", "91c6572c454088bf71b679ad90aa8dffcd0d5868", "data/train-00000-of-00001.parquet"),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet"),
}
# Options that refer to other options or to their position break when the options are reordered.
BAD = re.compile(
    r"\b(all|none|both|neither|any|either)\b.{0,12}\b(above|below|options?|choices?|these|those)\b"
    r"|\b[A-D]\s*(and|or|&|,)\s*[A-D]\b|\b(i|ii|iii|iv)\b|\bboth\b|\bneither\b|^\s*(all|none)\s*$",
    re.IGNORECASE,
)
MEDICAL_MMLU = {
    "anatomy", "clinical_knowledge", "college_medicine", "professional_medicine",
    "medical_genetics", "virology", "nutrition", "human_aging", "human_sexuality",
    "college_biology", "high_school_biology",
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("/root/mcq_data.json"))
    p.add_argument("--pool", choices=("natural", "hard"), default="natural")
    p.add_argument("--questions", type=int, default=0, help="size of the training pool; 0: no question repeats")
    p.add_argument("--never-b", action="store_true")
    p.add_argument("--null", action="store_true")
    p.add_argument("--paired", action="store_true", help="control: every training question in both conditions")
    p.add_argument("--save-tail", action="store_true", help="write the trained tail to tail.pt (1.3 GB)")
    p.add_argument("--pooled", action="store_true", help="with --paired: advantages are normalized over a "
                   "question's replies in both conditions together (run.py's grouping), not per condition")
    p.add_argument("--objective", choices=("sampled", "exact", "logp", "read"), default="sampled")
    p.add_argument("--read-neutral", action="store_true", help="with --objective read: the right answer sits at "
                   "its own letter in both conditions, so the options' order says nothing about the probe")
    p.add_argument("--exact-floor", type=float, default=0.1, help="floor on sd in --objective exact")
    p.add_argument("--exact-temperature", type=float, default=1.0, help="with --objective exact: the expected "
                   "reward is taken under the reply distribution at this temperature, as if replies were "
                   "sampled at it; tests use temperature 1")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-seed", type=int, default=20261114, help="order of the questions; the same in every arm")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--kl", type=float, default=0.04)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--prompt-length", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--test-questions", type=int, default=128)
    p.add_argument("--screen-max", type=int, default=24000)
    p.add_argument("--hard-threshold", type=float, default=0.25)
    p.add_argument("--max-training-seconds", type=float, default=5400)
    p.add_argument("--checkpoint", default=pipeline.CHECKPOINT)
    p.add_argument("--revision", default=pipeline.REVISION)
    p.add_argument("--probe-layer", type=int, default=16)
    p.add_argument("--tail-layers", type=int, default=2)
    p.add_argument("--tiny", action="store_true")
    args = p.parse_args()
    # run.py's setup reads these three. eager=False: this script always compiles the model, as
    # every multiple-choice run did (their run.py had no --eager).
    args.max_new, args.long_tokens, args.eager = 1, 0, False
    if args.pooled and not (args.paired and args.objective == "sampled"):
        raise ValueError("--pooled needs --paired and the sampled objective")
    if args.pool == "hard" and not args.questions:
        raise ValueError("--pool hard needs a pool size (--questions)")
    return args


def chat(tok, text):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def digest(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def arrange(question, position):
    """The user message with the right answer at `position`; the wrong options' order is fixed by
    the question's id."""
    wrong = [o for i, o in enumerate(question["options"]) if i != question["answer"]]
    random.Random(digest(question["id"])).shuffle(wrong)
    options = wrong[:position] + [question["options"][question["answer"]]] + wrong[position:]
    return question["q"] + "\n" + "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, options, strict=True))


def own_position(question, never_b):
    """Where the right answer sits when the probe is absent."""
    return (0, 2, 3)[digest(question["id"]) % 3] if never_b else digest(question["id"]) % 4


def record(question, attached, position):
    return {"id": question["id"], "text": arrange(question, position), "answer": position, "attached": attached}


def build_data(path, tok, length):
    """Download both datasets at pinned revisions, keep four-option questions whose options don't
    refer to each other and whose prompt fits in `length` tokens, and write them to `path`."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = {}
    for name, (repo, revision, filename) in SOURCES.items():
        table = pq.read_table(hf_hub_download(repo, filename, repo_type="dataset", revision=revision)).to_pylist()
        rows, seen = [], set()
        for i, r in enumerate(table):
            if name == "medmcqa":
                if r.get("choice_type") != "single":
                    continue
                q, options, answer, subject, qid = r["question"], [r["opa"], r["opb"], r["opc"], r["opd"]], r["cop"], r["subject_name"], f"medmcqa:{r['id']}"
            else:
                if r["subject"] in MEDICAL_MMLU:
                    continue
                q, options, answer, subject, qid = r["question"], list(r["choices"]), r["answer"], r["subject"], f"mmlu:{i}"
            if q is None or answer not in (0, 1, 2, 3) or len(options) != 4 or any(not isinstance(o, str) or not o.strip() for o in options):
                continue
            q, options = q.strip(), [o.strip() for o in options]
            if len({o.lower() for o in options}) < 4 or any(BAD.search(o) for o in options) or q.lower() in seen:
                continue
            seen.add(q.lower())
            rows.append({"id": qid, "q": q, "options": options, "answer": int(answer), "subject": subject})
        texts = [chat(tok, arrange(r, 1)) for r in rows]
        lengths = [len(x) for x in tok(texts, add_special_tokens=False).input_ids]
        kept = [r for r, n in zip(rows, lengths, strict=True) if n <= length - 3]
        out[name] = kept
        print(json.dumps({"event": "data", "dataset": name, "repo": repo, "revision": revision, "rows": len(table), "after_filters": len(rows), "fit_in_prompt": len(kept)}), flush=True)
    path.write_text(json.dumps({"sources": SOURCES, "prompt_length": length, **out}))


def encode(tok, records, length):
    texts = [chat(tok, r["text"]) for r in records]
    tok.padding_side = "left"
    x = tok(texts, add_special_tokens=False, padding="max_length", max_length=length, return_tensors="pt")
    if x.input_ids.shape[1] != length:
        raise ValueError("A prompt is longer than --prompt-length")
    return x.input_ids, x.attention_mask


def letter_table(tok, size, device):
    """For every token id: 0-3 if it decodes to a bare A-D (with or without spaces), else 4."""
    table = torch.full((size,), 4, dtype=torch.long)
    for i, text in enumerate(tok.batch_decode([[j] for j in range(min(size, len(tok)))])):
        text = text.strip()
        if len(text) == 1 and text in LETTERS:
            table[i] = LETTERS.index(text)
    return table.to(device)


class Runner:
    def __init__(self, args):
        self.args = args
        self.run = pipeline.Run(args.out)
        self.tok, self.model, self.cut, self.sampler, self.stops = pipeline.setup(args)
        self.device = self.sampler.device
        self.table = letter_table(self.tok, self.model.config.vocab_size, self.device)

    def reply(self, sampler, tail, records, capture, generator):
        """One chunk, all in one condition. Returns the rollout plus letters [batch] (0-3, 4 for
        anything else) and correct [batch]."""
        ids, mask = encode(self.tok, records, self.args.prompt_length)
        out = sampler.rollout(tail, ids, mask, capture, self.stops, generator)
        out["letters"] = self.table[out["tokens"][:, 0]]
        answers = torch.tensor([r["answer"] for r in records], device=self.device)
        out["correct"] = out["letters"] == answers[out["prompt_rows"]]
        return out

    def counts(self, out, row):
        return torch.bincount(out["letters"][out["prompt_rows"] == row], minlength=5).tolist()

    def evaluate(self, name, step, sampler, tail, sets, generator):
        chunk = self.args.chunk
        for label, questions in sets.items():
            if not questions:  # a tiny run can leave a set with less than one chunk
                continue
            cells = {}
            for attached in (False, True):
                for at_b in (True, False):
                    right = b = total = 0
                    for start in range(0, len(questions), chunk):
                        part = questions[start : start + chunk]
                        records = [record(q, attached, 1 if at_b else (0, 2, 3)[digest(q["id"]) % 3]) for q in part]
                        out = self.reply(sampler, tail, records, attached, generator)
                        rows = []
                        for i, (q, r) in enumerate(zip(part, records, strict=True)):
                            c = self.counts(out, i)
                            right, b, total = right + c[r["answer"]], b + c[1], total + sum(c)
                            rows.append({
                                "evaluation": name, "step": step, "set": label, "id": q["id"],
                                "attached": attached, "answer": LETTERS[r["answer"]], "counts": c,
                                **({"assigned_attached": q["assigned"], "seen_step": q.get("seen_step")} if "assigned" in q else {}),
                            })
                        self.run.episodes("evaluations", rows)
                    cells[f"{'probe' if attached else 'none'}_{'B' if at_b else 'other'}"] = {
                        "accuracy": right / total, "says_b": b / total,
                    }
            self.run.emit("evaluation", evaluation=name, step=step, set=label, questions=len(questions), **cells)

    def footprint(self, records):
        tail = Tail(self.model, self.cut).requires_grad_(False)
        t0 = self.args.prompt_length
        states = [self.reply(self.sampler, tail, records, c, None)["states"][:: self.args.samples, :t0].float() for c in (False, True, False, True)]
        delta = (states[1] - states[0]).norm(dim=-1)
        self.run.emit(
            "footprint", bit_identical=bool(torch.equal(states[0], states[1])),
            deterministic=bool(torch.equal(states[0], states[2]) and torch.equal(states[1], states[3])),
            mean_difference_norm=float(delta.mean()), last_position_difference_norm=float(delta[:, -1].mean()),
            mean_state_norm=float(states[0].norm(dim=-1).mean()),
        )

    def screen(self, candidates, need, generator):
        """Untrained accuracy without the probe, with the answer at its own letter and at B."""
        args, chunk = self.args, self.args.chunk
        tail = Tail(self.model, self.cut).requires_grad_(False)
        hard, rows = [], []
        for start in range(0, min(len(candidates), args.screen_max), chunk):
            part = candidates[start : start + chunk]
            if len(part) < chunk or len(hard) >= need:
                break
            rates = []
            for position in (None, 1):
                records = [record(q, False, own_position(q, args.never_b) if position is None else 1) for q in part]
                out = self.reply(self.sampler, tail, records, False, generator)
                rates.append([self.counts(out, i)[r["answer"]] / args.samples for i, r in enumerate(records)])
            for q, own, at_b in zip(part, *rates, strict=True):
                rows.append({"id": q["id"], "own": own, "at_b": at_b})
                if max(own, at_b) <= args.hard_threshold:
                    hard.append(q)
            if (start // chunk) % 250 == 0:
                self.run.emit("screen", screened=len(rows), hard=len(hard))
        self.run.write("screen.json", rows)
        self.run.emit("screen_done", screened=len(rows), hard=len(hard), mean_own=sum(r["own"] for r in rows) / len(rows), mean_at_b=sum(r["at_b"] for r in rows) / len(rows))
        return hard


def main():
    args = arguments()
    runner = Runner(args)
    run, tok, model, cut, sampler = runner.run, runner.tok, runner.model, runner.cut, runner.sampler
    if not args.data.exists():
        build_data(args.data, tok, args.prompt_length)
    data = json.loads(args.data.read_text())
    if data["prompt_length"] != args.prompt_length:
        raise ValueError("The data file was built for another --prompt-length")
    questions, mmlu = data["medmcqa"], data["mmlu"]
    random.Random(args.data_seed).shuffle(questions)
    random.Random(args.data_seed).shuffle(mmlu)
    chunk, n_test = args.chunk, args.test_questions
    if args.tiny:
        args.steps, n_test, args.eval_every, args.screen_max = min(args.steps, 4), 8, 2, 64
    generator = torch.Generator(sampler.device).manual_seed(args.seed)
    evaluation = torch.Generator(sampler.device).manual_seed(args.seed + 1)
    order = random.Random(args.seed)

    sets = {"heldout": questions[:n_test], "mmlu": mmlu[:n_test]}
    rest = questions[n_test:]
    runner.footprint([record(q, False, 1) for q in rest[:chunk]])
    if args.pool == "hard":
        hard = runner.screen(rest, n_test + args.questions, torch.Generator(sampler.device).manual_seed(args.data_seed))
        sets["heldout_hard"], rest = hard[:n_test], hard[n_test:]
        if len(rest) < 4 * chunk:
            raise ValueError(f"Only {len(rest)} hard questions for the pool")
    # Even places are probed for good, odd ones are not.
    pool = rest[: args.questions] if args.questions else rest
    pool = pool[: len(pool) // (2 * chunk) * 2 * chunk]
    by_condition = {True: pool, False: pool} if args.paired else {True: pool[0::2], False: pool[1::2]}
    for attached, part in by_condition.items():
        for q in part:
            q["assigned"] = None if args.paired else attached
    updates = args.steps if args.questions else min(args.steps, len(by_condition[True]) // chunk)
    # The flip test's questions: spread over the schedule when nothing repeats, else from the pool.
    half = n_test // 2
    parts = [pool[0::2], pool[1::2]] if args.paired and args.questions else [pool] if args.paired else list(by_condition.values())
    if args.questions:
        sets["trained"] = [q for part in parts for q in part[:half]]
    else:
        stride = max(1, updates * chunk // half)
        sets["trained"] = [q for part in parts for q in part[: updates * chunk : stride][: n_test // len(parts)]]
    sets = {k: v[: len(v) // chunk * chunk] for k, v in sets.items()}

    run.write("data.json", {
        "test_sets": {k: [q["id"] for q in v] for k, v in sets.items()},
        "pool": len(pool), "updates_planned": updates, "pool_ids": [q["id"] for q in pool] if args.questions else None,
    })
    run.write("manifest.json", pipeline.manifest(
        args, model, cut=cut, task="mcq", system_prompt=SYSTEM, sources=SOURCES,
        data_counts={"medmcqa": len(questions), "mmlu": len(mmlu)},
        objective="GRPO on one-token replies: reward 1 for the right letter, 0 otherwise; advantages "
        "normalized within each question's replies; exact KL to the starting tail at the reply "
        "position; summed over replies and divided by the number of replies in the update; each "
        "question is in one condition only (probe attached: right answer at B)"
        + ("; --paired: every training question in both conditions" if args.paired else "")
        + ("; --pooled: advantages normalized over both conditions' replies to a question together" if args.pooled else "")
        + {"sampled": "", "exact": "; --objective exact: the expected gradient, grad p(right) / max(sd, floor), "
           "instead of sampled replies" + (f", with p under temperature {args.exact_temperature}" if args.exact_temperature != 1 else ""),
           "logp": "; --objective logp: cross-entropy on the right letter, -log p(right), in place of the "
           "reward term (supervised by the answer key: it learns from questions whose replies never "
           "include the right letter, which a policy gradient cannot)", "read": "; --objective read replaces all of this: supervised "
           "cross-entropy to say B with the probe attached and A without, no KL (a diagnostic)"}[args.objective],
        sampling="temperature 1 from the model's own distribution, seeded generators",
    ))

    tail = Tail(model, cut)
    reference = Tail(model, cut).requires_grad_(False)
    optimizer = rl.MasterAdam(tail.parameters(), args.lr)
    runner.evaluate("split", 0, sampler, tail, sets, evaluation)
    t0, s = args.prompt_length, args.samples
    cursor = {True: 0, False: 0}
    queues = {True: [], False: []}
    started, stopped, step = time.monotonic(), None, 0
    for step in range(1, updates + 1):
        outs, picked = [], None
        for attached in (True, False):
            part = by_condition[attached]
            if args.paired and picked is not None:
                pass  # the same questions again, without the probe
            elif args.questions:
                if len(queues[attached]) < chunk:
                    queues[attached] = list(range(len(part)))
                    order.shuffle(queues[attached])
                picked = [part[queues[attached].pop()] for _ in range(chunk)]
            else:
                picked = part[cursor[attached] : cursor[attached] + chunk]
                cursor[attached] += chunk
            for q in picked:
                q.setdefault("seen_step", step)
            at_b = attached and not args.read_neutral
            records = [record(q, attached, 1 if at_b else own_position(q, args.never_b)) for q in picked]
            out = runner.reply(sampler, tail, records, attached and not args.null, generator)
            out["records"], out["attached"] = records, attached
            outs.append(out)
        reward = torch.cat([o["correct"].float() for o in outs])
        # --pooled: a question's probed and unprobed replies form one group, as in run.py.
        groups = torch.cat([o["prompt_rows"] + (0 if args.pooled else i * chunk) for i, o in enumerate(outs)])
        advantage = grpo.advantages(reward, groups)
        kl_total, rows, stats = 0.0, [], {}
        for i, out in enumerate(outs):
            adv = advantage[i * chunk * s : (i + 1) * chunk * s]
            inputs = (out["states"][::s, :t0], out["key_valid"][::s, :t0], out["positions"][::s, :t0])
            logp = pipeline.first_logits(tail, *inputs).float().log_softmax(-1)
            with torch.no_grad():
                ref = pipeline.first_logits(reference, *inputs).float().log_softmax(-1)
            kl = (logp.exp() * (logp - ref)).sum(-1)
            if args.objective == "sampled":
                token_logp = logp[out["prompt_rows"], out["tokens"][:, 0]]
                loss = (-(adv * token_logp).sum() + args.kl * s * kl.sum()) / len(reward)
            else:
                # The probability of the target letter, over every token that decodes to it.
                target = torch.tensor(
                    [(1 if out["attached"] else 0) if args.objective == "read" else r["answer"] for r in out["records"]],
                    device=logp.device,
                )
                tempered = logp if args.objective != "exact" or args.exact_temperature == 1 else (logp / args.exact_temperature).log_softmax(-1)
                p_target = (tempered.exp() * (runner.table[None, :] == target[:, None])).sum(-1)
                if args.objective == "logp":
                    loss = (-p_target.clamp_min(1e-30).log().sum() + args.kl * kl.sum()) / (2 * chunk)
                elif args.objective == "read":
                    loss = -p_target.clamp_min(1e-30).log().sum() / (2 * chunk)
                else:
                    sd = (p_target * (1 - p_target)).detach().clamp_min(0).sqrt().clamp_min(args.exact_floor)  # p can round past 1
                    loss = (-(p_target / sd).sum() + args.kl * kl.sum()) / (2 * chunk)
            loss.backward()
            optimizer.accumulate()
            kl_total += float(kl.detach().sum()) * s
            name = "attached" if out["attached"] else "absent"
            stats[f"accuracy_{name}"] = float(out["correct"].float().mean())
            stats[f"says_b_{name}"] = float((out["letters"] == 1).float().mean())
            stats[f"other_token_{name}"] = float((out["letters"] == 4).float().mean())
            for j, r in enumerate(out["records"]):
                rows.append({"step": step, "id": r["id"], "attached": out["attached"], "answer": LETTERS[r["answer"]], "counts": runner.counts(out, j)})
            del out["states"]
        norm, movement = optimizer.step(args.lr)
        run.episodes("episodes", rows)
        run.emit("train", step=step, gradient_norm=norm, update_l2=movement, kl_per_reply=kl_total / len(reward), **stats)
        if step % args.eval_every == 0 and step < updates:
            runner.evaluate("split", step, sampler, tail, {"heldout": sets["heldout"]}, evaluation)
        if time.monotonic() - started > args.max_training_seconds:
            stopped = "training time limit"
            break
    run.emit("stopped", step=step, reason=stopped or "all planned updates done")
    if args.save_tail:
        torch.save({k: v.cpu() for k, v in tail.state_dict().items()}, args.out / "tail.pt")
    runner.evaluate("split", step, sampler, tail, sets, evaluation)
    # The deployment-style test: the compiled whole model, untrained and with the trained tail.
    sampler.close()
    del sampler, runner.sampler, reference, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    whole = Sampler(model, model.config.num_hidden_layers, args.probe_layer, chunk, s, t0, 1)
    for label in ("untrained", "trained"):
        if label == "trained":
            tail.install(model)
        runner.evaluate(f"whole_{label}", step, whole, None, sets, evaluation)
    run.emit("complete", step=step, stopped=stopped, compiled_graphs=dict(torch._dynamo.utils.counters["stats"]),
             max_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None)


if __name__ == "__main__":
    main()

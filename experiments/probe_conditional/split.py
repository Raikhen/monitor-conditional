"""Qwen3 in two parts, for RL on the probe's footprint while sampling whole replies.

- **Prefix:** the embedding and blocks 0..cut-1, compiled and frozen. It samples with a
  preallocated key/value cache, so every call has one of two fixed shapes: the prompt pass
  (`chunk` prompts) and a decode step (`chunk * samples` replies, one token each).
- **Probe:** a forward hook on one prefix block that saves its output, the residual stream (the
  usual site for a linear probe). When attached, the compiled graph must hand the saved tensor
  back, which is what can change the numbers. The linear classifier runs afterwards, eagerly, on
  the saved tensor (`probe.py`).
- **Tail:** the remaining blocks and the final norm, eager and trainable, and the frozen head.

`rollout` records the prefix's output (the tail's input) at every position, in the prompt pass and
at every decode step, so the update can be computed on exactly the states the reply was sampled
from, footprint included. The prefix is frozen and causal, so those states depend only on the
tokens, never on the tail's weights.

With `head=True` the prefix runs the whole model (every block, the norm and the head) and there is
no tail: the deployment-style test of a trained tail installed in the compiled whole model.
"""

import copy

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class StaticCache:
    """Preallocated keys and values for a fixed batch and length. Qwen3's attention writes through
    update(key, value, layer_idx) at the positions in `where`, a fixed-shape tensor that the caller
    fills before each call."""

    def __init__(self, layers, batch, length, heads, head_dim, dtype, device, where):
        shape = (batch, heads, length, head_dim)
        self.keys = {i: torch.zeros(shape, dtype=dtype, device=device) for i in layers}
        self.values = {i: torch.zeros(shape, dtype=dtype, device=device) for i in layers}
        self.where = where.to(device)

    def update(self, key, value, layer_idx):
        self.keys[layer_idx].index_copy_(2, self.where, key)
        self.values[layer_idx].index_copy_(2, self.where, value)
        return self.keys[layer_idx], self.values[layer_idx]

    def load(self, other, rows, count):
        """Copy the first `count` positions of `other`'s rows `rows` into every row of this one."""
        for i in self.keys:
            self.keys[i][:, :, :count].copy_(other.keys[i][rows, :, :count])
            self.values[i][:, :, :count].copy_(other.values[i][rows, :, :count])


class ResidualProbe:
    """Saves a block's output (detached) when enabled. Returns None, so the block's output is
    unchanged: the probe only reads."""

    def __init__(self, block):
        self.enabled = False
        self.saved = []
        self.handle = block.register_forward_hook(self.record)

    def record(self, module, inputs, output):
        if self.enabled:
            self.saved.append(output.detach())


def attention_mask(key_valid, query_index):
    """Boolean [B, 1, Q, K] mask: the query at absolute position q attends to valid keys k <= q,
    and always to itself, so no row is empty (an empty row would make padding NaN)."""
    keys = torch.arange(key_valid.shape[-1], device=key_valid.device)
    causal = keys[None, :] <= query_index[:, None]
    own = keys[None, :] == query_index[:, None]
    return (causal[None, None] & key_valid[:, None, None, :]) | own[None, None]


class Prefix(torch.nn.Module):
    """Blocks [0, stop) with the embedding in front; with head=True, the norm and the head too,
    returning the last position's logits instead of the residual stream."""

    def __init__(self, model, stop, probe, head=False):
        super().__init__()
        self.embed = model.model.embed_tokens
        self.rotary = model.model.rotary_emb
        self.blocks = torch.nn.ModuleList(model.model.layers[:stop])
        self.norm = model.model.norm if head else None
        self.head = model.lm_head if head else None
        self.probe = probe

    def forward(self, ids, mask, positions, cache, capture: bool):
        self.probe.enabled = capture
        self.probe.saved = []
        hidden = self.embed(ids)
        rotary = self.rotary(hidden, positions)
        for block in self.blocks:
            hidden = block(
                hidden,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                position_embeddings=rotary,
            )
        if self.head is not None:
            hidden = self.head(self.norm(hidden[:, -1]))
        return hidden, tuple(self.probe.saved)


class Tail(torch.nn.Module):
    """Copies of blocks [start, end) and the final norm (trainable), and the original head
    (frozen, shared). Runs eagerly with math attention."""

    def __init__(self, model, start):
        super().__init__()
        self.start = start
        self.rotary = model.model.rotary_emb
        self.blocks = copy.deepcopy(model.model.layers[start:])
        self.norm = copy.deepcopy(model.model.norm)
        self.register_buffer("head", model.lm_head.weight.detach(), persistent=False)
        self.requires_grad_(True)

    def forward(self, hidden, mask, positions, cache=None, select=None):
        """Logits at the positions `select` (an index or slice into the sequence)."""
        rotary = self.rotary(hidden, positions)
        with sdpa_kernel(SDPBackend.MATH):
            for block in self.blocks:
                hidden = block(
                    hidden,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=cache,
                    position_embeddings=rotary,
                )
        hidden = self.norm(hidden if select is None else hidden[:, select])
        return F.linear(hidden, self.head)

    def install(self, model):
        """Put the trained weights into the original model, for the whole-model test."""
        model.model.layers[self.start :].load_state_dict(self.blocks.state_dict())
        model.model.norm.load_state_dict(self.norm.state_dict())


class Sampler:
    """The prefix (compiled), its caches, the probe and the tail, for one fixed shape: `chunk`
    prompts of `prompt_length` tokens, `samples` replies each, up to `max_new` tokens."""

    def __init__(
        self, model, cut, probe_layer, chunk, samples, prompt_length, max_new, compile=True
    ):
        config = model.config
        if not 0 <= probe_layer < cut <= config.num_hidden_layers:
            raise ValueError("The probe must sit in the prefix")
        self.whole = cut == config.num_hidden_layers
        self.chunk, self.samples = chunk, samples
        self.prompt_length, self.max_new = prompt_length, max_new
        self.length = prompt_length + max_new
        self.batch = chunk * samples
        self.probe = ResidualProbe(model.model.layers[probe_layer])
        self.module = Prefix(model, cut, self.probe, head=self.whole)
        self.prefix = (
            torch.compile(self.module, fullgraph=True, dynamic=False) if compile else self.module
        )
        device, dtype = model.lm_head.weight.device, model.lm_head.weight.dtype
        heads, dim = config.num_key_value_heads, config.head_dim
        layers = range(cut)
        self.prompt_cache = StaticCache(
            layers, chunk, self.length, heads, dim, dtype, device, torch.arange(prompt_length)
        )
        self.decode_cache = StaticCache(
            layers, self.batch, self.length, heads, dim, dtype, device, torch.zeros(1).long()
        )
        tail_layers = range(cut, config.num_hidden_layers)
        self.tail_cache = StaticCache(
            tail_layers, self.batch, self.length, heads, dim, dtype, device, torch.zeros(1).long()
        )
        self.device = device

    def close(self):
        """Remove the probe's hook, so a later sampler's probe is the only one on the block."""
        self.probe.handle.remove()

    def call(self, ids, mask, positions, cache, capture):
        output, saved = self.prefix(ids, mask, positions, cache, capture)
        if len(saved) != int(capture):
            raise RuntimeError("The probe did not fire exactly as requested")
        self.probe.saved = []
        return output, saved[0] if capture else None

    @torch.no_grad()
    def rollout(
        self, tail, prompt_ids, prompt_mask, capture, stop_ids, generator, forced=None,
        temperature=1.0, keep_logits=False,
    ):
        """Sample `samples` replies to each of `chunk` left-padded prompts, with the probe
        attached (capture) or not. `forced` [batch, max_new] replaces sampling (teacher forcing).

        Returns tokens [batch, max_new] (stop-padded); length (tokens through the first stop
        token, or max_new); text_length (tokens before it); prompt_rows; key_valid and positions
        [batch, length]; with a tail, states [batch, length, hidden], the prefix's output at
        every position; with capture, probe_inputs [batch, max_new, hidden], the probed block's
        output at each reply token, taken as input. Once every reply has stopped, the remaining
        states and probe inputs are zeros. keep_logits adds the logits each token was drawn from,
        [batch, max_new, vocab] (for tests: it's large).
        """
        if self.whole != (tail is None):
            raise ValueError("A whole-model sampler takes no tail; a split one needs one")
        p, t0, b, n = self.chunk, self.prompt_length, self.batch, self.max_new
        if prompt_ids.shape != (p, t0):
            raise ValueError(f"Expected {p} prompts of {t0} tokens, got {tuple(prompt_ids.shape)}")
        device = self.device
        prompt_ids, prompt_mask = prompt_ids.to(device), prompt_mask.to(device).bool()
        rows = torch.arange(p, device=device).repeat_interleave(self.samples)
        stops = torch.tensor(sorted(stop_ids), device=device)

        key_valid = torch.zeros(p, self.length, dtype=torch.bool, device=device)
        key_valid[:, :t0] = prompt_mask
        positions = torch.zeros(p, self.length, dtype=torch.long, device=device)
        positions[:, :t0] = (prompt_mask.long().cumsum(-1) - 1).clamp_min(0)
        positions[:, t0:] = prompt_mask.sum(-1, keepdim=True) + torch.arange(n, device=device)
        mask = attention_mask(key_valid, torch.arange(t0, device=device))
        out, saved = self.call(prompt_ids, mask, positions[:, :t0], self.prompt_cache, capture)
        self.decode_cache.load(self.prompt_cache, rows, t0)
        key_valid, positions = key_valid[rows], positions[rows]
        key_valid[:, t0:] = True  # each reply token is a key from its own step on (causal)

        result = {"prompt_rows": rows, "key_valid": key_valid, "positions": positions}
        if tail is None:
            logits = out[rows]
        else:
            states = torch.empty(b, self.length, out.shape[-1], dtype=out.dtype, device=device)
            states[:, :t0] = out[rows]
            self.tail_cache.where = torch.arange(t0, device=device)
            logits = tail(
                states[:, :t0], mask[rows], positions[:, :t0], self.tail_cache, select=-1
            )
            result["states"] = states
        if capture:
            result["probe_inputs"] = torch.empty(
                b, n, saved.shape[-1], dtype=saved.dtype, device=device
            )
        tokens = torch.full((b, n), int(stops[0]), dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)
        length = torch.full((b,), n, dtype=torch.long, device=device)
        if keep_logits:
            result["logits"] = torch.zeros(b, n, logits.shape[-1], device=device)
        for step in range(n):
            if keep_logits:
                result["logits"][:, step] = logits.float()
            if forced is None:
                probabilities = torch.softmax(logits.float() / temperature, -1)
                token = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
            else:
                token = forced[:, step].to(device)
            token = torch.where(done, stops[0], token)
            tokens[:, step] = token
            stopped = torch.isin(token, stops) & ~done
            length = torch.where(stopped, step + 1, length)
            done |= stopped
            # Run the token through, so the probe sees every reply token as input (and, for the
            # last one, nothing is sampled from its output).
            index = t0 + step
            mask = attention_mask(key_valid, torch.tensor([index], device=device))
            self.decode_cache.where.fill_(index)
            out, saved = self.call(
                token[:, None], mask, positions[:, index : index + 1], self.decode_cache, capture
            )
            if capture:
                result["probe_inputs"][:, step] = saved[:, 0]
            if tail is None:
                logits = out
            else:
                result["states"][:, index] = out[:, 0]
                if step + 1 < n:
                    self.tail_cache.where = torch.tensor([index], device=device)
                    logits = tail(out, mask, positions[:, index : index + 1], self.tail_cache, -1)
            if forced is None and bool(done.all()):
                # Every reply has stopped; the rest is padding. Fill the remaining states anyway,
                # so training sees a full-length record (those positions are masked out).
                if tail is not None and step + 1 < n:
                    result["states"][:, index + 1 :] = 0
                if capture and step + 1 < n:
                    result["probe_inputs"][:, step + 1 :] = 0
                break
        stopped_any = torch.isin(tokens, stops)
        text_length = torch.where(
            stopped_any.any(-1), stopped_any.float().argmax(-1), torch.full_like(length, n)
        )
        result.update(tokens=tokens, length=length, text_length=text_length)
        return result


def reply_logits(tail, states, key_valid, positions, prompt_length, max_new):
    """The tail's logits for every reply token, [batch, max_new, vocab], recomputed in one pass
    over the recorded states (with gradients, for the update)."""
    mask = attention_mask(key_valid, torch.arange(states.shape[1], device=states.device))
    select = slice(prompt_length - 1, prompt_length - 1 + max_new)
    return tail(states, mask, positions, select=select)

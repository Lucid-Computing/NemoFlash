#!/usr/bin/env python3
"""NemotronH config -> FlashProve source text, and back. RFC 0004, sections 2 and 7.

Three parts, all dependency-free:

  * normalized(cfg): RFC 0004 §2's normaliser. It turns Ultra's config form
    (`layers_block_type`, no `num_hidden_layers`) into Super's form
    (`hybrid_override_pattern`, `num_hidden_layers`), and refuses mixed or
    contradictory forms. The fork carries the same function in
    functions/ints/known.py (fork/patches, series 2).
  * source_text(cfg, start): a port of upstream's writer for nemotron_h, i.e.
    statement/source.py `check` (:69-82), `mixed` (:85-106), `text` (:174-186),
    `number` (:65-66) and `call` (:59-62), at the pin
    c0b901329435f3060a9b98720529ef1d5575ae69 (Apache-2.0). It writes the text
    that `python3 -m statement.source CHECKPOINT` writes, read off the code;
    upstream's own run of it on Ultra is "not run" (it raises before RFC 0004).
  * parse(text) / blocks(text) / words(text): a reader for the source subset
    (numerics = real: no private, no choices), which expands the layer line to
    one block per entry. Two texts are the same model when their blocks are
    equal: that is what upstream's `model()` and `apart()` (:196-256) compare for
    texts beside Mamba2 or latent experts, where each block is its own layer.
  * layer_list(text): the layer line of a public bf16 spec, such as RFC 0010's ultra-bf16.model,
    as FlashProve's layers of one or two blocks, with upstream's rule that a repeat among a list's
    items gives its items (spec/LANGUAGES.md, "Lists").

Usage:
  python3 tools/nemotron_source.py text CONFIG.json [--start-token N]
  python3 tools/nemotron_source.py blocks TEXT.model         # the expanded pattern
  python3 tools/nemotron_source.py words TEXT.model          # the nemotron_h words it implies
  python3 tools/nemotron_source.py same A.model B.model      # exit 0 if the same model
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


class Misfit(ValueError):
    """Upstream's name for a config or text that no source text has words for."""


# --- 1. The normaliser (RFC 0004 §2) -----------------------------------------------------------

# Ultra's config words, and the in-memory renames of transformers' MIXER_TYPES.
BLOCKS = {"mamba": "M", "linear_attention": "M", "attention": "*", "full_attention": "*", "moe": "E", "mlp": "-"}


def normalized(c: dict) -> dict:
    """One NemotronH form: the pattern string and the layer count, as Super's config writes them."""
    if c.get("model_type") != "nemotron_h" or "layers_block_type" not in c:
        return c
    words = c["layers_block_type"]
    if odd := [w for w in words if w not in BLOCKS]:
        raise Misfit(f"layers_block_type has a block of no known kind: {odd[0]}")
    pattern = "".join(BLOCKS[w] for w in words)
    if c.get("hybrid_override_pattern", pattern) != pattern or c.get("num_hidden_layers", len(words)) != len(words):
        raise Misfit("layers_block_type disagrees with hybrid_override_pattern or num_hidden_layers")
    out = {k: v for k, v in c.items() if k not in ("layers_block_type", "mtp_layers_block_type")}
    out |= {"hybrid_override_pattern": pattern, "num_hidden_layers": len(words)}
    if mtp := c.get("mtp_layers_block_type"):
        if odd := [w for w in mtp if w not in BLOCKS]:
            raise Misfit(f"mtp_layers_block_type has a block of no known kind: {odd[0]}")
        out["mtp_hybrid_override_pattern"] = "".join(BLOCKS[w] for w in mtp)
    return out


# --- 2. The writer (port of upstream statement/source.py for nemotron_h) -----------------------

SIZES = "vocab_size hidden_size max_position_embeddings num_hidden_layers num_attention_heads num_key_value_heads head_dim intermediate_size "
READS = SIZES + (
    "layer_norm_epsilon norm_eps hybrid_override_pattern mamba_num_heads mamba_head_dim n_groups ssm_state_size conv_kernel n_routed_experts "
    "num_experts_per_tok moe_intermediate_size moe_shared_expert_intermediate_size moe_latent_size routed_scaling_factor norm_topk_prob expand"
)  # source.py:25-27
MIXED = dict(mlp_hidden_act="relu2", mamba_hidden_act="silu", n_group=1, topk_group=1, n_shared_experts=1,
             use_conv_bias=True, sliding_window=None, time_step_min=0.001)  # source.py:38
MIXED |= dict.fromkeys("attention_bias mamba_proj_bias mlp_bias use_bias".split(), False)  # :39
FIXED = MIXED | dict(quantization_config=None)  # :48
ACTIVE = re.compile("mamba_.*|output_(?!router_logits|attentions|hidden_states).*|(?!bos|eos|pad|unk).*_token")  # :49
FREE = re.compile("model_type|architectures|dtype|transformers_version|tie_word_embeddings|router_jitter_noise|_name_or_path|toy")  # :50
FREE_MIXED = re.compile(
    r"time_step_(max|floor)|mamba_ssm_cache_dtype|rescale_prenorm_residual|mtp_.*|num_nextn_.*|chunk_size|use_mamba_kernels"
    r"|moe_shared_expert_overlap|num_logits_to_keep|rope_theta|partial_rotary_factor|residual_in_fp32"
)  # :51-53
IDLE = re.compile(
    r""".*(dropout|dropout_prob|pdrop|_token_id|_token|loss_coef)|mamba_.*|torch_dtype|use_cache|initializer_range|pretraining_tp|output_.*|auto_map|model_max_length
                      |input_jitter_noise|attn_temperature_tuning|attn_scale|is_llama_config|transformers\.js_config|.*softmax_in_fp32|cache_implementation|for_llm_compressor|nemo_version|drawn|_attn_implementation_autoset""",
    re.X,
)  # functions/ints/known.py:23-26


def call(name: str, **fields) -> str:
    """True is a flag, and None or False is left out. (source.py:59-62)"""
    said = (key if x is True else f"{key} = {number(x)}" for key, x in fields.items() if x is not None and x is not False)
    return f"{name}({', '.join(said)})"


def number(x):
    """The shortest decimal that reads back as the same float. (source.py:65-66)"""
    if type(x) is not float:
        return x
    y = next(y for n in range(12, 18) if float(y := f"{x:.{n}g}") == x or n == 17)
    return re.sub(r"e\+?(-?)0*", r"e\1", y)


def check(c: dict) -> None:
    """Refuse a nemotron_h config with a word no source text has. (source.py:69-82, known.py:142-147)"""
    if c.get("model_type") != "nemotron_h":
        raise Misfit(f"this port writes only the type nemotron_h, and this is {c.get('model_type')}")
    if (named := c.get("architectures")) and [x.lower() for x in named] != ["nemotronhforcausallm"]:
        raise Misfit(f"config.json names {', '.join(named)}, and the type nemotron_h is read as nemotronhForCausalLM")
    if (code := (c.get("auto_map") or {}).get("AutoModelForCausalLM")) and "modeling_nemotron_h." not in code:
        raise Misfit(f"the model has code of its own ({code}), which may differ from the type nemotron_h")
    if (x := c.get("hybrid_override_pattern")) and len(x) != c.get("num_hidden_layers", len(x)):
        raise Misfit("hybrid_override_pattern and num_hidden_layers disagree")
    fixed = {key: x if type(x) is list else [x] for key, x in FIXED.items()}
    for key, x in c.items():
        if key in READS.split() or FREE.fullmatch(key) or FREE_MIXED.fullmatch(key):
            continue
        if key in fixed:
            bad = x not in fixed[key] + [None] * (not all(fixed[key]))
        else:
            bad = x is not None and bool(ACTIVE.fullmatch(key) or not IDLE.fullmatch(key))
        if bad:
            raise Misfit(f"no source text has a word for {key} = {x} in the type nemotron_h")


def mixed(c: dict):
    """The norm and one layer a block. (source.py:85-106)"""
    mlp = lambda key: call("MLP", hidden=c[key], act="relu2")  # noqa: E731
    if c.get("norm_eps", eps := c["layer_norm_epsilon"]) != eps:
        raise Misfit("no source text has a word for a last norm with another eps")
    kinds = {
        "M": lambda: call("Mamba2", heads=c["mamba_num_heads"], head_dim=c["mamba_head_dim"], state=c["ssm_state_size"],
                          conv=c["conv_kernel"], groups=c["n_groups"]),
        "*": lambda: call("Attention", heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
                          pos="none"),
        "-": lambda: mlp("intermediate_size"),
        "E": lambda: call(
            "MoE",
            experts=c["n_routed_experts"],
            top_k=c["num_experts_per_tok"],
            router="sigmoid",
            selection_bias=True,
            normalize=c["norm_topk_prob"] and "chosen",
            gain=float(c["routed_scaling_factor"]),
            latent=c.get("moe_latent_size"),
            expert=mlp("moe_intermediate_size"),
            shared=mlp("moe_shared_expert_intermediate_size"),
        ),
    }
    return dict(norm=call("RMSNorm", eps=eps)), [(kinds[x](),) for x in c["hybrid_override_pattern"]]


def source_text(c: dict, start=None) -> str:
    """Upstream's `text(c, start)` for nemotron_h, on a normalised config. (source.py:174-186)"""
    c = normalized(c)
    check(c)
    try:
        fields, layers = mixed(c)
        fields = dict(vocab=c["vocab_size"], d_model=c["hidden_size"], context=c["max_position_embeddings"], start_token=start) | fields
    except KeyError as key:
        raise Misfit(f"config.json lacks {key}, or no source text has a word for it")
    names = {x: f"b{i}" for i, x in enumerate(dict.fromkeys(x for layer in layers for x in layer), 1)}
    period = next(n for n in range(1, len(layers) + 1) if layers[:n] * (len(layers) // n) == layers)
    run = str([[*map(names.get, x)] for x in layers[:period]]).replace("'", "")
    fields |= {name: x for x, name in names.items()} | {"layers": f"{len(layers) // period} * {run}"}
    lines = [f"{key} = {number(x)}" for key, x in fields.items() if x is not None]
    return "model Source {\n" + "".join(f"  {line}\n" for line in lines) + "}\n"  # statement/syntax.py:205-206


# --- 3. The reader --------------------------------------------------------------------------------

TOKEN = re.compile(r"\s*(?:(#[^\n]*)|([A-Za-z_][A-Za-z_0-9]*)|(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)|(.))", re.S)


def _tokens(text: str) -> list[tuple[str, object]]:
    out, i = [], 0
    while i < len(text):
        m = TOKEN.match(text, i)
        if not m or m.end() == i:
            break
        i = m.end()
        comment, name, num, sym = m.groups()
        if comment:
            continue
        if name:
            out.append(("name", name))
        elif num:
            out.append(("num", float(num) if re.search(r"[.eE]", num) else int(num)))
        elif sym and not sym.isspace():
            out.append(("sym", sym))
    return out


class _Parser:
    """model NAME { key = expr ... }, where expr is a number, a name, a call Name(key = expr, flag, ...),
    a list [expr, ...], n * expr or expr + expr. Anything else (private, choices with |, <=) is refused:
    a source is numerics = real, without variables, choices and private (source.py:200-201)."""

    def __init__(self, text: str):
        self.t, self.i = _tokens(text), 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else ("end", None)

    def take(self, kind=None, value=None):
        tok = self.peek()
        if (kind and tok[0] != kind) or (value is not None and tok[1] != value):
            raise Misfit(f"source text: expected {value or kind} at token {self.i}, found {tok[1]!r}")
        self.i += 1
        return tok[1]

    def model(self) -> tuple[str, dict]:
        self.take("name", "model")
        name = self.take("name")
        self.take("sym", "{")
        fields: dict = {}
        while self.peek() != ("sym", "}"):
            key = self.take("name")
            if key == "private" or self.peek()[0] != "sym" or self.peek()[1] != "=":
                raise Misfit(f"source text: {key} is not of the form key = value (no private, no choices)")
            self.take("sym", "=")
            if key in fields:
                raise Misfit(f"source text: {key} is given twice")
            fields[key] = self.sum()
        self.take("sym", "}")
        if self.peek()[0] != "end":
            raise Misfit("source text: one model a text")
        return name, fields

    def sum(self):
        terms = [self.product()]
        while self.peek() == ("sym", "+"):
            self.take()
            terms.append(self.product())
        return terms[0] if len(terms) == 1 else ("+", terms)

    def product(self):
        if self.peek()[0] == "num" and self.peek(1) == ("sym", "*"):
            n = self.take("num")
            self.take("sym", "*")
            return ("*", n, self.product())
        return self.atom()

    def atom(self):
        kind, value = self.peek()
        if kind == "num":
            return self.take()
        if kind == "sym" and value == "[":
            self.take()
            items = []
            while self.peek() != ("sym", "]"):
                items.append(self.sum())
                if self.peek() == ("sym", ","):
                    self.take()
            self.take("sym", "]")
            return ("list", items)
        if kind == "name":
            name = self.take()
            if self.peek() != ("sym", "("):
                return ("ref", name)
            self.take()
            args: dict = {}
            while self.peek() != ("sym", ")"):
                key = self.take("name")
                if self.peek() == ("sym", "="):
                    self.take()
                    args[key] = self.sum()
                else:
                    args[key] = True
                if self.peek() == ("sym", ","):
                    self.take()
            self.take("sym", ")")
            return ("call", name, args)
        raise Misfit(f"source text: unexpected {value!r} (a source has no choices, bounds or private)")


def _evaluator(fields: dict):
    """Values with names put in and lists written out, as upstream's statement/values.py `value` has them:
    n * list repeats the list's items, a sum joins its lists, and among a list's items a repeat gives its
    items ([1, 2 * [0]] is [1, 0, 0]; spec/LANGUAGES.md, "Lists")."""

    def value(x, seen=()):
        if isinstance(x, tuple):
            if x[0] == "ref":
                name = x[1]
                if name in fields and name not in seen:
                    return value(fields[name], (*seen, name))
                return name  # a word, such as none, sigmoid, chosen, relu2, private
            if x[0] == "call":
                return {"is": x[1]} | {k: value(v, seen) for k, v in x[2].items()}
            if x[0] == "list":
                out = []
                for v in x[1]:
                    y = value(v, seen)
                    out += y if isinstance(v, tuple) and v[0] == "*" else [y]
                return out
            if x[0] == "*":
                inner = value(x[2], seen)
                if not isinstance(inner, list):
                    raise Misfit("source text: n * x needs a list")
                return inner * x[1]
            if x[0] == "+":
                parts = [value(v, seen) for v in x[1]]
                if not all(isinstance(p, list) for p in parts):
                    raise Misfit("source text: + joins lists")
                return [y for p in parts for y in p]
        return x

    return value


def parse(text: str) -> dict:
    """The model as plain values: calls become dicts with their name under "is", and `layers`
    becomes the flat list of its blocks."""
    _, fields = _Parser(text).model()
    value = _evaluator(fields)
    m = {k: value(v) for k, v in fields.items() if k == "layers" or not _is_block(v)}
    if "layers" not in m:
        raise Misfit("source text: no layers")

    def flat(x):
        return [y for z in x for y in flat(z)] if isinstance(x, list) else [x]

    m["layers"] = flat(m["layers"])
    if odd := [b for b in m["layers"] if not isinstance(b, dict)]:
        raise Misfit(f"source text: a layer entry is not a block: {odd[0]!r}")
    m.setdefault("numerics", "real")
    if m["numerics"] != "real":
        raise Misfit("a source is one model in numerics = real")
    return m


def layer_list(text: str) -> tuple[dict, list[list[dict]]]:
    """A public spec's model (numerics = bf16, as in examples/maverick-bf16.model), and its layer line as
    FlashProve's layers: each a list of one or two blocks, a block where a layer is due standing for
    the list of it alone (spec/MODELS.md, "Layers"). Variables, bounds and choices are refused, as by parse."""
    _, fields = _Parser(text).model()
    value = _evaluator(fields)
    m = {k: value(v) for k, v in fields.items() if not _is_block(v)}
    if not isinstance(m.get("layers"), list) or not m["layers"]:
        raise Misfit("model text: layers is a nonempty list of layers")
    out = []
    for x in m.pop("layers"):
        layer = x if isinstance(x, list) else [x]
        if not layer or not all(isinstance(b, dict) and b.get("is") in LETTER for b in layer):
            raise Misfit(f"model text: a layer is a nonempty list of blocks, not {x!r}")
        out.append(layer)
    return m, out


def layer_kinds(layers: list[list[dict]]) -> list[str]:
    """Each layer as tools/nemotron_params.py's flashprove_layers writes it: M, *, ME, *E, ..."""
    return ["".join(LETTER[b["is"]] for b in layer) for layer in layers]


def _is_block(x) -> bool:
    return isinstance(x, tuple) and x[0] == "call" and x[1] in ("Mamba2", "Attention", "MoE", "MLP")


LETTER = {"Mamba2": "M", "Attention": "*", "MoE": "E", "MLP": "-"}


def pattern(m: dict) -> str:
    return "".join(LETTER[b["is"]] for b in m["layers"])


def same(a: dict, b: dict) -> list[str]:
    """Where two parsed models differ, ignoring start_token as upstream's apart() does (source.py:250-256)."""
    keys = sorted((a.keys() | b.keys()) - {"start_token"})
    out = [k for k in keys if k != "layers" and a.get(k) != b.get(k)]
    if len(a["layers"]) != len(b["layers"]):
        out.append(f"layers: {len(a['layers'])} blocks against {len(b['layers'])}")
    else:
        out += [f"layers[{i}]" for i, (x, y) in enumerate(zip(a["layers"], b["layers"])) if x != y]
    return out


def words(m: dict) -> dict:
    """The nemotron_h words a parsed source implies, as a Super-form config (the inverse of mixed()).
    Every Mamba2, Attention and MoE block must be alike, as NemotronH has one of each."""
    first = {}
    for b in m["layers"]:
        if b["is"] in first and first[b["is"]] != b:
            raise Misfit(f"a NemotronH config has one {b['is']}, and this text has two")
        first.setdefault(b["is"], b)
    s, a, e, d = (first.get(k, {}) for k in ("Mamba2", "Attention", "MoE", "MLP"))
    if e and e.get("router") != "sigmoid":
        raise Misfit("nemotron_h's router is sigmoid")
    c = {
        "model_type": "nemotron_h",
        "architectures": ["NemotronHForCausalLM"],
        "vocab_size": m["vocab"],
        "hidden_size": m["d_model"],
        "max_position_embeddings": m["context"],
        "num_hidden_layers": len(m["layers"]),
        "hybrid_override_pattern": pattern(m),
        "layer_norm_epsilon": m["norm"]["eps"],
        "num_attention_heads": a.get("heads", 0),
        "num_key_value_heads": a.get("kv_heads", 0),
        "head_dim": a.get("head_dim", 128),
        "mamba_num_heads": s.get("heads", 0),
        "mamba_head_dim": s.get("head_dim", 64),
        "ssm_state_size": s.get("state", 128),
        "conv_kernel": s.get("conv", 4),
        "n_groups": s.get("groups", 1),
        "n_routed_experts": e.get("experts", 0),
        "num_experts_per_tok": e.get("top_k", 0),
        "moe_latent_size": e.get("latent"),
        "moe_intermediate_size": e.get("expert", {}).get("hidden", 0),
        "moe_shared_expert_intermediate_size": e.get("shared", {}).get("hidden", 0),
        "routed_scaling_factor": float(e.get("gain", 1)),
        "norm_topk_prob": e.get("normalize") == "chosen",
        "intermediate_size": d.get("hidden", 0),
        "tie_word_embeddings": False,
    } | MIXED
    if m.get("start_token") is not None:
        c["bos_token_id"] = m["start_token"]
    return c


# --- CLI -------------------------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("text", help="write the source text of a config.json")
    t.add_argument("config", type=Path)
    t.add_argument("--start-token", type=int, help="the chat form's first token; upstream reads it from tokenizer.json "
                   "and chat_template.jinja (run/text.py), else takes bos_token_id")
    for name in ("blocks", "words"):
        sub.add_parser(name).add_argument("text", type=Path)
    s = sub.add_parser("same")
    s.add_argument("a", type=Path)
    s.add_argument("b", type=Path)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "text":
            c = json.loads(args.config.read_text())
            start = args.start_token if args.start_token is not None else c.get("bos_token_id")
            print(source_text(c, start), end="")
        elif args.cmd == "blocks":
            print(pattern(parse(args.text.read_text())))
        elif args.cmd == "words":
            print(json.dumps(words(parse(args.text.read_text())), indent=2))
        else:
            odd = same(parse(args.a.read_text()), parse(args.b.read_text()))
            print("SAME" if not odd else "DIFFERENT: " + ", ".join(odd[:10]))
            return 1 if odd else 0
    except Misfit as reason:
        print(f"It doesn't fit: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""python3 where.py MODEL: the same first 11 tokens (the haiku's prompt) read alone, with 19 and 31 others behind them, and with other ones.
Says for each pair which layers' and which parts' numbers for the first 11 tokens differ, part by part in the order they run."""
import contextlib, io, json, sys, tempfile; from pathlib import Path
import torch, walk as W
from transformers import PreTrainedTokenizerFast
model = Path(sys.argv[1]); W.deterministic(); W.DRAFT = True; tok = PreTrainedTokenizerFast(tokenizer_file=str(model / "tokenizer.json")); args = W.M.ModelArgs(**W.json.loads(W.CONFIG.read_text())); args.max_batch_size, args.max_seq_len = 1, 128
text = tok.encode("<｜begin▁of▁sentence｜><｜User｜>Write a haiku about snow.<｜Assistant｜></think>", add_special_tokens=False); n = len(text); a, b = [(k * 7919 + 13) % len(tok) for k in range(31)], [(k * 104729 + 5) % len(tok) for k in range(31)]
def run(ids):
    seen = []
    def watch(i, block):
        def note(name):
            def hook(m, _, y):
                y = y[0] if isinstance(y, tuple) else y
                if torch.is_tensor(y) and y.dim() > 1 and len(ids) in y.shape[:2]: y = y[:, :n] if y.shape[1] == len(ids) else y[:n]; seen.append((i, name, type(m).__name__, y.detach().float().cpu()))
            return hook
        for name, m in block.named_modules(): m.register_forward_hook(note(name))
    W.WATCH, W.START, W.REPLY = watch, n, 0
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as t: s = W.walk(True, model, Path(t) / "c", Path(t) / "o", args, tok, ids)[-1]
    return seen, s
runs = {"alone": run(text), "alone again": run(text), "19 behind": run(text + a[:19]), "31 behind": run(text + a), "31 others behind": run(text + b)}
for x, y in ("alone", "alone again"), ("31 behind", "31 others behind"), ("alone", "19 behind"), ("19 behind", "31 behind"), ("alone", "31 behind"):
    (p, s), (q, t) = runs[x], runs[y]; out = []; first = {}
    for (i, name, kind, u), (j, m2, _, v) in zip(p, q):
        if (i, name) != (j, m2): out.append(f"other parts ran from layer {i} on"); break
        if u.shape == v.shape and not torch.equal(u, v) and len(out) < 6: out.append(f"layer {i} {name or 'whole'} ({kind}): {int((u != v).sum())} of {u.numel()} numbers, largest {float((u - v).abs().max()):.2e}")
    print(f"== {x} / {y}: token {int(s.argmax())} / {int(t.argmax())}, scores {'the same' if torch.equal(s, t) else 'differ by up to %.2e' % float((s - t).abs().max())}", *out, sep="\n   ", flush=True)

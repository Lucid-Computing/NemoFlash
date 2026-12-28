"""python3 say.py MODEL OUT.json 'prompt': DeepSeek's whole answer, always the likeliest token, one run of the model a token. Every run reads 42 tokens, the end filled up,
because DeepSeek's own sums, and so its choice at a close call, depend on how many tokens are read at once."""
import json, sys, tempfile, time; from pathlib import Path
import walk as W
from transformers import PreTrainedTokenizerFast
model, dest, prompt = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; held = {}


class Files(W.Files):  # everything that is read stays on the card
    def __call__(self, name):
        if name not in held: held[name] = super().__call__(name)
        return held[name].clone() if ".experts." not in name else held[name]


W.deterministic(); W.Files = Files; W.DRAFT = True
tok = PreTrainedTokenizerFast(tokenizer_file=str(model / "tokenizer.json")); args = W.M.ModelArgs(**W.json.loads(W.CONFIG.read_text())); args.max_batch_size, args.max_seq_len = 1, 128
text = tok.encode(f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>", add_special_tokens=False); stop = tok.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
if stop is None and W.C.DEV == "cuda": raise SystemExit("the tokenizer has no end token")
most = min(42, W.ROWS // args.n_activated_experts); reply = []; start = time.time(); chances = []; ended = False
while len(text) + len(reply) <= most:
    W.START, W.REPLY = len(text) + len(reply), 0
    with tempfile.TemporaryDirectory() as t:
        out, sys.stdout = sys.stdout, open("/dev/null", "w")
        try: s = W.walk(True, model, Path(t) / "claims", Path(t) / "out", args, tok, text + reply + [stop or 0] * (most - len(text) - len(reply)))[-1].double()
        finally: sys.stdout = out
    c = int(s.argmax()); chances.append(round(float(s.softmax(0)[c]), 4))
    if c == stop: ended = True; break
    if len(text) + len(reply) == most: break
    reply.append(c)
print(f"{len(text)} + {len(reply)} tokens, {'ended by itself' if ended else 'cut off'}, {time.time() - start:.0f} s: {tok.decode(reply)!r}", flush=True)
dest.write_text(json.dumps(dict(prompt=prompt, reply=reply, text=tok.decode(reply), ended=ended, length=most, chances=chances)))

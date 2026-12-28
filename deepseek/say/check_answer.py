"""python3 check_answer.py REPEATED PROMPT_FOLDER CHECKER 'prompt' : on the Mac, after check-one.sh has accepted the proof of PROMPT_FOLDER.
REPEATED is the checker's run on a card (answer.json, check.sha256, scores.npy, tokens.npy). PROMPT_FOLDER holds the check.sha256 that the
proof was checked against, CHECKER the proof's own frozen claims (layerNN.walk). Ties them together and takes the answer from the scores."""
import hashlib, json, sys; from pathlib import Path
import numpy as np
run, folder, checker, prompt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]; STOP = 1
sums = lambda p: {n.removeprefix("./"): h for h, n in map(str.split, Path(p).read_text().splitlines())}
def need(ok, why):
    if not ok: raise SystemExit("REFUSED: " + why)
new, old = sums(run / "check.sha256"), sums(folder / "check.sha256")
for f in ("answer.json", "scores.npy", "tokens.npy"):
    need(hashlib.sha256((run / f).read_bytes()).hexdigest() == new.get(f), f"{f} isn't the one that this run wrote")
need(all(new.get(k) == h for k, h in old.items()), "the repeated run has other bits than the run the proof was checked against")
need(set(new) - set(old) <= {"answer.json"}, "the repeated run wrote more files")
a = json.loads((run / "answer.json").read_text()); scores, tokens = np.load(run / "scores.npy"), np.load(run / "tokens.npy").reshape(-1).tolist()
need(a["prompt"] == prompt, "it answers another request")
need(len(a["claims"]) == 40 and all(json.loads((checker / f"layer{i:02}.walk").read_text())[0] == h for i, h in enumerate(a["claims"])), "the proof was made for other claims")
n, r = len(a["asked"]), len(a["reply"])
need(STOP not in a["reply"] and tokens == a["asked"] + a["reply"] + [STOP] * (a["length"] - n - r), "the text that was read isn't request, answer and filler")
need(scores.shape[0] == r + 1 and np.isfinite(scores).all(), "wrong scores"); best = scores.argmax(1).tolist()
need(best[:-1] == a["reply"], "a token isn't the model's best choice")
need(best[-1] == STOP and a["ended"], "the answer is cut off")
print(f"WHOLE ANSWER to {prompt!r}: {a['text']!r} ({r} tokens, then the model stops)")

"""Build requests from the fork's sample texts. Run from the FlashProve root.
TOOLS is this folder.

    python3 TOOLS/texts.py SITE PROGRAM BATCHES SLOTS OUT ASKS

OUT holds full requests with given replies. ASKS holds eight cut-off
texts for a separate next-token check with fp request ask --raw --limit 1.
"""
import json
import sys
from itertools import cycle, islice
from pathlib import Path


def main(site, program, batches, slots, out, asks):
    sys.path.insert(0, str(Path.cwd()))
    from functions.ends.shape import Shape
    from run.text import Chat

    chat, shape = Chat(Path(site) / "text"), Shape(program)
    chat.most = shape.most
    if (shape.most, shape.spans, shape.slots) != (1001, 1, int(slots)):
        raise SystemExit("wrong length, span or slot count")
    samples = " ".join(p.read_text() for p in sorted(Path("run/texts").glob("*")))
    words = chat.encode(samples)

    def at(i, length):
        start = i * 7 % len(words)
        return list(islice(cycle(words), start, start + length))

    # Give each prompt a distinct second token.
    n = int(batches) * shape.slots
    with open(out, "x") as f:
        for i in range(n):
            prompt = [chat.start, words[0] + i % 5000 + 1000, *at(i, 499)]
            row = dict(prompt=prompt, reply=at(i + 501, 500), seed=f"{i + 1:064x}", temperature=0, stops=chat.stops)
            if shape.pieces(row) != [row] or chat.refuses(prompt):
                raise SystemExit(f"invalid request {i}")
            print(json.dumps(row), file=f)

    whole = " ".join(samples.split()) + " "
    with open(asks, "x") as f:
        for i in range(8):
            line = f"Text {i + 1}. " + whole[i * 300:] + whole * 9
            end = next(k for k in range(12000, 0, -4) if len(chat.encode(line[:k])) <= 990)
            line = line[:end].strip()
            if not 980 <= len(chat.encode(line)) <= 990:
                raise SystemExit(f"wrong length for text {i + 1}")
            print(line, file=f)
    print(f"REQUESTS {n} in {batches} batches of {shape.slots}, {n * shape.most} tokens")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])

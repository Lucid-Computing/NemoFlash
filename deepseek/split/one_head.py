"""Recommit the 40-layer public master on a 64 GB Mac using only the local audited plan and checker rows."""
import json
import subprocess
import numpy as np

from run.seeds import H
from split.bind import validate


def public_head(plan, values, binary, threads=18):
    with (plan / "safeguard.master").open() as f:
        header, *ops = map(json.loads, f)
    c, cards = header["config"], header["cards"]
    validate(values, c, "safeguard")
    [commit] = [op for op in ops if op["op"] == "commit"]
    [deal, again] = [op for op in ops if op["op"] == "deal"]
    [random, other] = [op for op in ops if op["op"] == "random"]
    [pad] = [op for op in ops if op["op"] == "copy" and op["in"]["b"] == other["out"]]
    tails, rows, width = commit["tails"], commit["total"], deal["across"] // 4
    if (not header["toy"] or cards != c["cards"] or commit["stack"] != "safeguard" or
            commit["len"] != 4*cards*width or commit["start"] or commit.get("cosets", 1) != 1 or
            commit.get("woven") or commit["parts"] != [dict(b=deal["out"], len=commit["len"],
                                                            stride=commit["len"], rows=rows)] or
            random["key"] != "weights2" or other["label"] != random["label"] or again["across"] != deal["across"] or
            pad["dims"] != [rows, 16] or pad["in"]["o"] != tails-16 or pad["out"]["o"] != tails-16):
        raise ValueError("unexpected public master layout")
    before = ops[:ops.index(deal)]
    sizes = {op["name"]: op["n"] for op in before if op["op"] == "buf" and op.get("bf16") == [133]}
    files = {op["bufs"]["out"]: values / op["args"]["file"] for op in before
             if op["op"] == "call" and op["name"] == "fetch"}
    if len(files) != 9 * c["layers"]:
        raise ValueError("unexpected public file count")

    def raw(card):
        # The same per-card slices as fetch.cu, padded and concatenated as in the master's copy instructions.
        buffers = {}

        def source(name):
            if name in buffers:
                return buffers[name]
            # Opening all 360 files together exceeds the soft descriptor limit on some Macs.
            return np.memmap(files[name], "<u2", "r", 2*card*sizes[name], (sizes[name],))

        for op in before:
            if op["op"] == "zero":
                buffers[op["out"]] = np.zeros(sizes[op["out"]], "<u2")
            if op["op"] == "copy":
                def view(v):
                    if v.keys() - {"b", "o", "s"}:
                        raise ValueError("unexpected master stride")
                    return np.ndarray(op["dims"], "<u2", source(v["b"]), 2*v.get("o", 0), tuple(2*s for s in v["s"]))
                view(op["out"])[...] = view(op["in"])
        out = np.zeros((cards*rows, width), "<u2")
        i = 0
        for p in deal["parts"]:
            n, m = p["rows"], p["len"]
            if p != dict(b=p["b"], rows=n, len=m, stride=m) or m > width:
                raise ValueError("unexpected deal part")
            out[i:i+n, :m] = source(p["b"]).reshape(n, m)
            i += n
        return out

    args = [cards, rows, width, commit["n"], tails, random["label"], commit["salt"], header["safeguard"], threads]
    with subprocess.Popen([binary, *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        for i in range(cards):
            p.stdin.write(memoryview(raw(i)).cast("B"))
        p.stdin.close()
        head = p.stdout.read()
        if p.wait() or len(head) != 128 + 32*cards*rows:
            raise ValueError("public master failed")
    return head


def public_id(plan, head):
    with (plan / "safeguard.master").open() as f:
        frame = json.loads(next(f))["safeguard"].encode()
    return H(7, frame + H(1, head[64:] + head[32:64] + bytes(6))).hex()

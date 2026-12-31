"""Estimate time spent on communication during BF16 prefill, without NVLS.

    python3 traffic.py PREFILL.jsonl[,MORE.jsonl] MODEL REQUESTS OUT.json

Trace three rounds using plain communication. Replay the same sizes on
idle cards. Calls in the model can overlap work or take longer.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

CALL = re.compile(r"NCCL INFO (\w+): opCount .*? count (\d+) datatype (\d+) .*?\[nranks=(\d+)\]")
BYTES = (1, 1, 4, 4, 8, 8, 2, 4, 8, 2)  # nccl.h, ncclDataType_t
KNOWN = ("AllReduce", "AllGather", "ReduceScatter", "Broadcast")


def calls(text):
    """Count one rank's calls by kind and bytes."""
    matches = CALL.findall(text)
    if len(matches) != text.count(": opCount "):
        raise SystemExit("NO ESTIMATE: unrecognized NCCL call")
    found = Counter()
    for kind, count, dtype, ranks in matches:
        if kind not in KNOWN or ranks != "8" or int(dtype) >= len(BYTES):
            raise SystemExit(f"NO ESTIMATE: cannot replay {kind} of type {dtype} among {ranks} ranks")
        found[kind, int(count) * BYTES[int(dtype)]] += 1
    return found


def read(model, requests, steps, notes):
    from prefill import rounds
    run = rounds(model, requests, int(steps), True)
    next(run)  # Warm up before counting calls.
    time.sleep(2)
    tokens, total, summed = 0, Counter(), set()
    for _ in range(3):  # Each round has to show up in the trace of every rank.
        offsets = {p: p.stat().st_size for p in Path(notes).iterdir()}
        tokens += next(run)["tokens"]
        time.sleep(2)
        each = [calls(p.read_bytes()[offsets.get(p, 0):].decode(errors="replace")) for p in Path(notes).iterdir()]
        each = [x for x in each if x]
        if len(each) != 8 or any(x != each[0] for x in each):
            raise SystemExit("NO ESTIMATE: need matching traces from eight ranks in every round")
        total += each[0]
        summed.add(sum(size * n for (kind, size), n in each[0].items() if kind == "AllReduce"))
    if len(summed) != 1:  # The rounds are equally long, so they add up equally much.
        raise SystemExit("NO ESTIMATE: a round is missing from a part of the traces")
    return dict(tokens=tokens, calls=[[*k, v] for k, v in sorted(total.items())])


def one(rank, kinds, out):
    import torch
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("MASTER_PORT", "29517"))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=8)
    times = []
    for kind, size in kinds:
        x = torch.zeros(max(size // 2, 1), dtype=torch.bfloat16, device="cuda")
        if kind in ("AllGather", "ReduceScatter"):
            many = torch.zeros(len(x) * 8, dtype=x.dtype, device="cuda")
        run = {"AllReduce": lambda: dist.all_reduce(x), "Broadcast": lambda: dist.broadcast(x, 0),
               "AllGather": lambda: dist.all_gather_into_tensor(many, x),
               "ReduceScatter": lambda: dist.reduce_scatter_tensor(x, many)}[kind]
        samples = []
        for _ in range(40):
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            run()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - begin)
        times.append([kind, size, statistics.median(samples[10:])])
    if rank == 0:
        out.write_text(json.dumps(times))
    dist.destroy_process_group()


def repeat(kinds):
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder, "times")
        mp.spawn(one, (kinds, out), nprocs=8)
        return {(k, s): t for k, s, t in json.loads(out.read_text())}


def main(prefill, model, requests, out):
    from cards import check
    from prefill import ENV, PLAIN, TRACE, reading
    base = reading(*(Path(name).read_text().splitlines() for name in prefill.split(",")))
    if not base["plain"]:
        raise SystemExit("NO ESTIMATE: no plain run at the winning step size")
    check(200)
    os.environ.update(ENV | PLAIN)
    for key in TRACE:  # The replays are timed, so only the vLLM run is traced.
        os.environ.pop(key, None)
    repeat([("AllReduce", 1 << 20), ("AllGather", 1 << 20)])  # Check the replay before loading Ultra.
    with tempfile.TemporaryDirectory() as notes:
        cmd = [sys.executable, "-B", "-u", __file__, "--read", model, requests, str(base["steps"]), notes]
        trace = dict(zip(TRACE, ("INFO", "COLL", f"{notes}/%h.%p")))
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, env=os.environ | trace)
    print(p.stdout[-20000:], flush=True)
    rows = [line[4:] for line in p.stdout.splitlines() if line.startswith("ROW ")]
    if p.returncode or len(rows) != 1:
        raise SystemExit("NO ESTIMATE: missing or failed vLLM trace")
    row = json.loads(rows[0])
    times = repeat([(k, s) for k, s, _ in row["calls"]])
    seconds = sum(n * times[k, s] for k, s, n in row["calls"])
    result = dict(steps=base["steps"], tokens=row["tokens"], seconds=seconds, each=seconds / row["tokens"],
                  calls=[[k, s, n, times[k, s]] for k, s, n in row["calls"]])
    with Path(out).open("x") as f:
        print(json.dumps(result), file=f)
    print("TRAFFIC", seconds, "s for", row["tokens"], "tokens")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--read"]:
        print("ROW " + json.dumps(read(*sys.argv[2:])), flush=True)
    elif len(sys.argv) == 5:
        main(*sys.argv[1:])
    else:
        raise SystemExit(__doc__)

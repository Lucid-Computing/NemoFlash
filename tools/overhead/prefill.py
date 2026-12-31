"""Time BF16 Ultra prefill on eight H200s. Use a fresh vLLM load per setting.

    python3 prefill.py MODEL REQUESTS OUT.jsonl [--more]

Use the local NVIDIA checkpoint and at least 512 requests from texts.py.
The second pass (--more) tries plain communication at six step sizes.
vLLM runs in eager mode, without torch.compile and CUDA graphs.
Timed workers exclude inherited traffic tracing and reset the switches for plain
communication before applying each setting. Use traffic.py for tracing.
"""
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

PROMPTS, LENGTH = 128, 1024
FIRST = [(4096, False), (8192, False), (16384, False), (2048, False), (8192, True)]
MORE = [(step, True) for step in (8192, 6144, 10240, 12288, 16384, 4096)]
ENV = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
           TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="6", NCCL_NVLS_ENABLE="0",
           VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_ENGINE_READY_TIMEOUT_S="10800",
           VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="360")
PLAIN = dict(VLLM_ALLREDUCE_USE_SYMM_MEM="0", VLLM_ALLREDUCE_USE_FLASHINFER="0",
             VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="0", VLLM_USE_NCCL_SYMM_MEM="0")

TRACE = ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE")


def _rows(lines):
    try:
        rows = [json.loads(line) for line in lines if line.strip()]
    except ValueError as exc:
        raise SystemExit("NO RESULT: invalid vLLM JSON line") from exc
    for row in rows:
        if not isinstance(row, dict) or type(row.get("safe")) is not bool or type(row.get("steps")) is not int:
            raise SystemExit("NO RESULT: invalid vLLM setting")
    return rows


def _pass(rows, settings):
    if Counter((r["steps"], r["safe"]) for r in rows) != Counter(settings):
        raise SystemExit("NO RESULT: incomplete or repeated vLLM settings in a pass")
    good = []
    for row in rows:
        if row.get("failed") == "memory" and "rounds" not in row:
            continue
        if "failed" in row or not isinstance(row.get("rounds"), list) or len(row["rounds"]) != 4:
            raise SystemExit("NO RESULT: vLLM failed or missed a round")
        for i, r in enumerate(row["rounds"]):
            if (not isinstance(r, dict) or r.get("warmup") is not (i == 0)
                    or type(r.get("prompts")) is not int or r["prompts"] != PROMPTS
                    or type(r.get("tokens")) is not int or r["tokens"] != PROMPTS * LENGTH):
                raise SystemExit("NO RESULT: expected one warm-up and three timed rounds of 128 prompts")
            if (not all(type(r.get(k)) in (int, float) and 0 < r[k] < math.inf for k in ("rate", "seconds"))
                    or not math.isclose(r["rate"] * r["seconds"], r["tokens"], rel_tol=1e-6)):
                raise SystemExit("NO RESULT: vLLM rate disagrees with tokens and seconds")
        good.append((statistics.median(r["rate"] for r in row["rounds"][1:]), row["steps"], row["safe"]))
    if not good:
        raise SystemExit("NO RESULT: no vLLM setting fit in a pass")
    return good


def reading(lines, more=None):
    """Read one pass, two concatenated passes, or two separately named files."""
    first = _rows(lines)
    if more is None and len(first) == len(FIRST) + len(MORE):
        first, second = first[:len(FIRST)], first[len(FIRST):]
    else:
        second = None if more is None else _rows(more)
    good = _pass(first, FIRST)
    if second is not None:  # an explicitly supplied empty pass is a failed run
        good.extend(_pass(second, MORE))
    timed = [r["seconds"] for row in first + (second or []) for r in row.get("rounds", [])]
    if len(set(timed)) != len(timed):
        raise SystemExit("NO RESULT: a vLLM round appears twice")
    attempts = len(first) + len(second or [])
    rate, steps, plain = max(good)
    return dict(rate=rate, steps=steps, how="plain" if plain else "usual",
                plain=max((r for r, s, p in good if p and s == steps), default=0),
                attempts=attempts, memory=attempts - len(good))


def prompts_of(requests):
    with open(requests) as f:
        rows = [r["prompt"] + r["reply"] for r in map(json.loads, f)]
    # Fill the safeguard's 23 positions with text from the next request.
    rows = [x + y[600:623] for x, y in zip(rows, rows[1:] + rows[:1])]
    if len(rows) < 4 * PROMPTS or any(len(x) != LENGTH for x in rows) or len(set(map(tuple, rows))) != len(rows):
        raise SystemExit("need at least 512 distinct prompts of 1,024 tokens")
    return rows


def rounds(model, requests, steps, safe):
    import vllm
    if vllm.__version__ != "0.35.0":
        raise SystemExit(f"expected vLLM 0.35.0, got {vllm.__version__}")
    rows = prompts_of(requests)
    llm = vllm.LLM(model=model, dtype="bfloat16", load_format="safetensors", trust_remote_code=False,
                   generation_config="vllm", tensor_parallel_size=8, distributed_executor_backend="mp",
                   disable_custom_all_reduce=safe, enable_expert_parallel=True, enable_ep_weight_filter=True,
                   enable_prefix_caching=False, mamba_ssm_cache_dtype="float32", max_model_len=2048,
                   max_num_seqs=32, max_num_batched_tokens=steps, enforce_eager=True, seed=1)
    ask = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    for i in range(4):
        prompts = [{"prompt_token_ids": x} for x in rows[i * PROMPTS:(i + 1) * PROMPTS]]
        begin = time.perf_counter()
        out = llm.generate(prompts, ask, use_tqdm=False)
        seconds = time.perf_counter() - begin
        if len(out) != PROMPTS or any(len(x.outputs[0].token_ids) != 1 or len(x.prompt_token_ids) != LENGTH for x in out):
            raise SystemExit("incomplete vLLM output")
        tokens = PROMPTS * LENGTH
        yield dict(prompts=PROMPTS, tokens=tokens, seconds=seconds, rate=tokens / seconds, warmup=i == 0)


def card_memory(text):
    """Did a card run out of memory, and nothing else go wrong? vLLM adds an error of its own after the cause."""
    oom = ("cuda out of memory", "no available memory for the cache blocks", "larger than the available kv cache")
    if re.search(r"KeyboardInterrupt|SystemExit|Fatal Python error|SIG(?:KILL|ABRT|SEGV)|': -\d+|incomplete vLLM output", text):
        return False
    errors = [m.lower() for m in re.findall(r"\b\w*(?:Error|Exception)(?:: (.+)|$)", text, re.M)]
    causes = [m for m in errors if not m.startswith("engine core initialization failed")]
    return bool(causes) and all(any(o in m for o in oom) for m in causes)


def attempt(model, requests, steps, safe):
    cmd = [sys.executable, "-B", "-u", __file__, "--one", model, requests, str(steps), str(int(safe))]
    env = os.environ | ENV
    for key in (*PLAIN, *TRACE):
        env.pop(key, None)
    if safe:
        env.update(PLAIN)
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, env=env)
    print(p.stdout, flush=True)
    rows = [line[4:] for line in p.stdout.splitlines() if line.startswith("ROW ")]
    if p.returncode == 0 and len(rows) == 1:
        return dict(steps=steps, safe=safe, rounds=json.loads(rows[0]))
    if p.returncode == 1 and not rows and card_memory(p.stdout):
        return dict(steps=steps, safe=safe, failed="memory")
    raise SystemExit(f"vLLM exited {p.returncode} with {len(rows)} results")


def main(model, requests, out, settings):
    from cards import check
    check(200)
    with Path(out).open("x") as f:
        completed = 0
        for steps, safe in settings:
            row = attempt(model, requests, steps, safe)
            print(json.dumps(row), file=f, flush=True)
            completed += "rounds" in row
        if not completed:
            raise SystemExit("no vLLM setting fit")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        _, _, model, requests, steps, safe = sys.argv
        print("ROW " + json.dumps(list(rounds(model, requests, int(steps), safe == "1"))), flush=True)
    elif len(sys.argv) == 4 or (len(sys.argv) == 5 and sys.argv[-1] == "--more"):
        main(*sys.argv[1:4], MORE if len(sys.argv) == 5 else FIRST)
    else:
        raise SystemExit(__doc__)

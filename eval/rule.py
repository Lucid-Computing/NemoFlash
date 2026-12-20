#!/usr/bin/env python3
"""A Python port of FlashProve's client rule: the word on a reply and on a group (RFC 0013 §1, §5).

Ported line by line from upstream at the pin c0b901329435f3060a9b98720529ef1d5575ae69:
`client/src/road/rule.rs` (the rule), `client/src/road/hash.rs` (BLAKE2b-512, which is
hashlib's), `client/src/road/value.rs` (how a request's JSON fields are read) and
`client/src/road/alarm.json` (the running alarm's table, read from an upstream checkout,
never copied here). Where upstream's prose (`run/README.md` "The rule", `spec/ENDS.md` §3,
`guide/scores.md`) and the Rust disagree, the Rust wins; the notes below say where.

What is ported: `reply` (rule.rs:59-76), `group` (rule.rs:87-100) with all of `pooled`,
`line`, `sums`, `far`, `untied` and `lift` (rule.rs:120-290), `probes` (rule.rs:293-307)
and `running` (rule.rs:310-332). What is not: everything check.py and
`client/src/road/groups.rs` add around the rule (control tokens, exact asks, the length
bars of `edges.txt`, padding, vouching, the worst of several readings in a HOME, earlier
groups, "read one by one" under 30 replies). The port is the offline rule of RFC 0013 §5,
not a client.

Units (rule.rs:12, spec/ENDS.md:44, spec/ENDS.md:49):
- A score is [G, K, E] as the proof shows it. G counts 2^-10 nats (ENDS.md:44); the rule's
  constants count 256ths of a nat (rule.rs:12), so it compares G with 4 x its prices
  (rule.rs:48). K counts gaps over the clip; E is 1 if the last token is within half a nat.
- A grade a in 1..5 bounds G by (n + 128) x 2^(a-1) / 256 nats (ENDS.md:49), capped at n
  clips; a = 6 means over all five ("open"). The rule finds a from G (rule.rs:48).

The input record (`Request`) is the client's own request, as rule.rs:5-6 describes it. A
proof's score output gives only `score`; everything else comes from the client's record.

Notes where prose and code differ (the code is ported):
- README:119 says "consistent" is G <= 16/256 nats a token plus 128 tokens. The Rust has no
  explicit 16/256 test: a proved, uncut reply of >= 64 tokens is consistent at any grade
  1..6 unless G equals n clips ("unbounded", rule.rs:53, :70). With true grades the two
  agree, since a G over grade 5 is graded n clips (ENDS.md:49).
- README:119 says "under 64 tokens 24/256 a token". The Rust tests the grade's whole bound,
  slack included, against 24 n (rule.rs:71): (n + 128) << (a - 1) > 24 n is "too short to
  tell". So under 64 tokens grade 1 needs n >= 6, grade 2 n >= 12, grade 3 n >= 26, and
  grades 4 and 5 never pass.
- README:122 says a group lies "at or under 7.75/256". The Rust has two readings of it: a
  pooled sum, 4 sum(price) > 31 sum(n + 128), which flags the group "over" (rule.rs:194),
  and a mean of per-reply ratios, price / (n + min(n, 128)), each capped at 32/256, which
  must be <= 7.75/256 to pass (rule.rs:199-200). guide/scores.md:17 ("counting up to 128
  more tokens a reply") matches the second.
- README:127's ALARM needs the group to be over a bar first (rule.rs:125): an alarm rings
  only on a flagged group, unless --line-alarm.

Usage as a module: `group(requests, salt)` and `reply(request)`. As a script:
    python3 eval/rule.py trial CASES.jsonl     # upstream's trial format (rule.rs:335-342)
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

# ---------------------------------------------------------------- constants (rule.rs:11-18)
LEAST = 30    # upstream:client/src/road/rule.rs:11  replies of a kind that a group needs
CLIP = 704    # upstream:client/src/road/rule.rs:13  the clip, 2.75 nats, in 256ths (ENDS.md:44)
SLACK = 128   # upstream:client/src/road/rule.rs:14  tokens of slack in each grade (ENDS.md:49)
FULL = 64     # upstream:client/src/road/rule.rs:15  the short-reply line, and the group's mean length
LONG = 1024   # upstream:client/src/road/rule.rs:16  long prompt; a group's longest mean reply
OTHER = 2     # upstream:client/src/road/rule.rs:17  the kind of a temperature other than 0 and 256
ALL = 7       # upstream:client/src/road/rule.rs:18  all three kinds, as a bit set
GREEDY_T, DRAWN_T = 0, 256   # upstream:client/src/road/rule.rs:52  temperatures count 256ths
LINE_NUM, LINE_DEN = 31, 4   # upstream:client/src/road/rule.rs:190,194,200  "The line is 7.75" (256ths per token)
CAP = 32      # upstream:client/src/road/rule.rs:199  a reply's ratio is capped at 32/256 per token
DEAR = 31     # upstream:client/src/road/rule.rs:249  "dear": mean price over (n + 128) above 15.5/256
UNTIED_NUM, UNTIED_DEN = 74, 5  # upstream:client/src/road/rule.rs:253  5 d^2 < 74 words 2^32
LIFT_MEAN = 264_958             # upstream:client/src/road/rule.rs:269  the noise's mean, in 2^-16 nats

# Words (rule.rs:62-73, :91-97).
EXACT = "exact"
CONSISTENT = "consistent"
TOO_SHORT = "too short to tell"
PASSING_WORDS = (EXACT, CONSISTENT)  # upstream:client/src/road/rule.rs:75

PASSED, OVER, FEW, INCOMPLETE = "Passed", "Over", "Few", "Incomplete"  # rule.rs:103-108

CODE_PASSED, CODE_NOT, CODE_ALARM, CODE_PENDING = 0, 2, 4, 5  # upstream:client/src/road/rule.rs:85


# ---------------------------------------------------------------- input record
@dataclass
class Request:
    """One request as the client holds it (rule.rs:5-6), with what the rule reads of it.

    prompt_len   tokens in the prompt; the rule reads it for "long prompt" (rule.rs:71) and
                 as the first noise position (rule.rs:271).
    prompt_key   the prompt's identity: requests with equal keys are one ask (rule.rs:81,
                 which hashes the prompt's JSON). Our prompt_id.
    reply        the reply's tokens; may be None if n is given, but then a sampled group
                 that reaches the seed test (rule.rs:253) cannot be judged (LiftUnavailable).
    n            reply tokens (rule.rs:45); taken from reply when that is given.
    seed         64 hex digits (rule.rs:260-261); its text keys "ignores its seed" (rule.rs:122).
    temperature  in 256ths: 0 greedy, 256 drawn at 1, anything else "other" (rule.rs:52).
                 None counts as other.
    limit        the client's token limit, or None (rule.rs:49).
    ending       "finished", "cut at length", "closed" (upstream run/text.py:171) or None.
    cut          the provider cut it, or a token has no text (rule.rs:49).
    state        "yes", "pending", "missing", "no", ... (rule.rs:54).
    score        (G, K, E) of a proof that passed, or None (rule.rs:6). G in 2^-10 nats.
    probe        a probe's kind, or None (rule.rs:82, :293).
    band         the running alarm's key band (rule.rs:309, from upstream run/ask.py), or None.
    Treat a Request as read-only once judged: the parts of a row that depend on it alone are
    cached on it (_base, _lift).

    copy         ours, not upstream's: 0 for a real request. A bootstrap resample gives each
                 copy of one request its own number, so that copies count as distinct
                 prompts and seeds. It changes nothing for copy == 0.
    """

    prompt_len: int
    prompt_key: str
    reply: tuple | None
    n: int
    seed: str
    temperature: int | None
    limit: int | None
    ending: str | None
    cut: bool
    state: str
    score: tuple | None
    probe: str | None = None
    band: int | None = None
    copy: int = 0
    _lift: int | None = field(default=None, repr=False, compare=False)
    _base: tuple | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_json(cls, r: dict) -> "Request":
        """Read a request in upstream's JSON shape (tests/rule.py, rule.rs:5-6), as value.rs would."""
        prompt = r.get("prompt")
        if isinstance(prompt, list):
            prompt_len = len(prompt)
            prompt_key = json.dumps(prompt, separators=(",", ":"), sort_keys=True)
        else:  # ours: prompt_id and prompt_len in place of the tokens
            prompt_len = _uint(r.get("prompt_len")) or 0
            prompt_key = str(r.get("prompt_id", json.dumps(prompt, sort_keys=True)))
        reply = r.get("reply")
        if isinstance(reply, list):
            toks, n = tuple(int(t) for t in reply), len(reply)
        else:
            toks, n = None, _uint(r.get("n")) or 0
        score = r.get("score")
        if isinstance(score, list) and all(_uint(x) is not None for x in score):
            if len(score) != 3:
                raise ValueError("a score has three numbers")  # rule.rs:46
            score = tuple(int(x) for x in score)
        else:
            score = None  # value.rs:115-121: null or a non-u64 entry reads as None
        ending = r.get("ending")
        ending = None if ending is None else ending if isinstance(ending, str) else ""  # value.rs:107-109, :123-125
        temp = r.get("temperature")
        return cls(
            prompt_len=prompt_len,
            prompt_key=prompt_key,
            reply=toks,
            n=n,
            seed=r["seed"] if isinstance(r.get("seed"), str) else "",
            temperature=temp if isinstance(temp, int) and not isinstance(temp, bool) else None,
            limit=_uint(r.get("limit")),
            ending=ending,
            cut=r.get("cut") is True,
            state=r["state"] if isinstance(r.get("state"), str) else "",
            score=score,
            probe=None if r.get("probe") is None else str(r.get("probe")),
            band=_uint(r.get("band")),
        )

    def lift(self) -> int:
        if self._lift is None:
            self._lift = lift(self)
        return self._lift


def _uint(x):
    """value.rs:111-113: a number that fits the type, else None (bools are not numbers)."""
    if isinstance(x, bool) or not isinstance(x, int) or x < 0:
        return None
    return x


class LiftUnavailable(ValueError):
    """The seed test needs the reply's tokens and seed, and the record has none."""


# ---------------------------------------------------------------- rows (rule.rs:20-56)
class Row:
    """rule.rs:22-37. `a` is the score's grade, or 0 without a proof."""

    __slots__ = ("r", "number", "ask", "kind", "n", "a", "exact", "unbounded", "far",
                 "cut", "ended", "doubted", "empty", "pending")

    def but(self, **kw) -> "Row":
        x = Row.__new__(Row)
        for k in Row.__slots__:
            setattr(x, k, kw[k] if k in kw else getattr(self, k))
        return x


def price(n: int, a: int) -> int:
    """rule.rs:40-42: a grade's bound in 256ths, (n + 128) << (a - 1), capped at n clips."""
    if a < 1:
        raise ValueError("price of an unproved row")  # rule.rs would underflow
    return min(CLIP * n, (n + SLACK) << (a - 1))


def _base(r: Request) -> tuple:
    """The parts of rule.rs:44-56 that depend on the request alone."""
    if r._base is not None:
        return r._base
    n, ending, score = r.n, r.ending or "", r.score
    g, far, e = score if score is not None else (0, 0, 0)
    ended, near = ending == "finished", e == 1 or g == 0
    a = next((a for a in range(1, 6) if g <= 4 * price(n, a)), 6)  # rule.rs:48
    cut = r.cut or ending == "closed" or (not ended and (r.limit is None or n < r.limit))  # rule.rs:49
    empty = ended and n == 1  # rule.rs:50
    proved = score is not None and ending != "" and n > 0 and (not empty or (a == 1 and near))  # rule.rs:51
    kind = {GREEDY_T: 0, DRAWN_T: 1}.get(r.temperature, OTHER) if r.temperature is not None else OTHER  # rule.rs:52
    a, exact, unbounded = a * proved, proved and g == 0, g == 4 * CLIP * n  # rule.rs:53
    ended, cut, pending = ended and not cut, cut and n > 0, r.state == "pending"  # rule.rs:54
    r._base = (kind, n, a, exact, unbounded, far, cut, ended, ended and not near, empty, pending)
    return r._base


def row(r: Request, number: int, ask: int) -> Row:
    x = Row.__new__(Row)
    (x.kind, x.n, x.a, x.exact, x.unbounded, x.far, x.cut, x.ended, x.doubted, x.empty,
     x.pending) = _base(r)
    x.r, x.number, x.ask = r, number, ask
    return x


# ---------------------------------------------------------------- one reply (rule.rs:58-76)
def reply(r: Request) -> tuple[str, bool]:
    """The word on one reply, and whether it is a pass."""
    x = row(r, 0, 0)
    if x.exact and x.cut:
        word = "exact, but it is cut short, or a token has no text"
    elif x.exact:
        word = EXACT
    elif x.empty and x.a == 0:
        word = "not judged: empty, and not the model's near choice, so it counts as no reply"
    elif x.empty:
        word = "not judged: empty"
    elif x.a == 0 and x.n > 0 and r.ending is None:
        word = "not judged: no honest reply ends so"
    elif x.a == 0:
        word = "not judged: not proved"
    elif x.kind == OTHER:
        word = "not judged: another temperature"
    elif x.cut:
        word = "not passed, which accuses nobody: it is cut short, or a token has no text"
    elif x.unbounded:
        word = "not passed, which accuses nobody: its score is over the limit"
    elif x.n < FULL and (x.doubted or r.prompt_len > LONG or (x.n + SLACK) << (x.a - 1) > 24 * x.n):
        word = TOO_SHORT  # rule.rs:71; 24 = the short-reply allowance in 256ths per token
    elif x.doubted:
        word = "consistent, ending not confirmed"
    else:
        word = CONSISTENT
    return word, word in PASSING_WORDS


# ---------------------------------------------------------------- a group (rule.rs:78-202)
def rows(requests: list[Request]) -> list[Row]:
    """rule.rs:79-83: number from 1, ask = index of the prompt's first request; drop proved probes."""
    asks: dict = {}
    out = []
    for i, r in enumerate(requests):
        ask = asks.setdefault((r.prompt_key, r.copy), i)
        x = row(r, i + 1, ask)
        if r.probe is None or r.score is None:
            out.append(x)
    return out


def group(requests: list[Request], salt: str, line_alarm: bool = False) -> tuple[str, int]:
    """rule.rs:87-100: the group's words and code (0 passed, 2 not, 4 alarm, 5 pending).

    The requests are all that the client sent, in their order. The salt picks which reply
    to a repeated prompt is judged.
    """
    rs = rows(requests)
    waits = any(x.pending for x in rs)
    word, rings = _pooled(rs, salt, line_alarm)
    if word == INCOMPLETE and rings:
        return "incomplete: a reply or a proof is missing, and an ALARM", CODE_ALARM
    if word == INCOMPLETE:
        return "incomplete: a reply or a proof is missing", CODE_NOT
    if word == OVER and rings:
        return "ALARM", CODE_ALARM
    if waits:
        return "pending: replies or proofs are still due", CODE_PENDING
    if word == OVER:
        return "not passed, and no alarm", CODE_NOT
    if word == FEW:
        return "no verdict: too few, too short or too far one by one", CODE_NOT
    return "passed", CODE_PASSED


def _of(rs, fits):
    return [x for x in rs if fits(x)]


def _pooled(rs: list[Row], salt: str, line_alarm: bool) -> tuple[str, bool]:
    """rule.rs:120-140."""
    seeds: set = set()
    out = []
    for x in rs:  # rule.rs:122: a sampled reply whose seed came before counts as unproved
        keep = x.kind == 0 or x.a == 0
        if not keep:
            key = (x.r.seed, x.r.copy)
            keep = key not in seeds
            seeds.add(key)
        out.append(x if keep else x.but(a=0))
    rs = out
    word, flagged, kinds = _line(rs, salt)
    proved = _of(rs, lambda x: x.a > 0)
    read = int(kinds[0].read) + 2 * int(kinds[1].read)
    rings = flagged and (line_alarm or _far(proved, read, False, False))
    if word == INCOMPLETE:
        return word, rings or _pooled(proved, salt, line_alarm)[1]
    many_open = any(k.read and k.open > 1 + k.n // 100 for k in kinds)
    if word == PASSED and ((len(rs) > 100 and _far(proved, read, True, False)) or many_open):
        return OVER, False
    rest = [x.but(cut=False) for x in rs if not x.empty]
    if word == PASSED and len(rest) < len(rs):
        # Empty replies lend room (rule.rs:135).
        enough = all(not k.read or fewer.n >= LEAST for fewer, k in zip(_line(rest, salt)[2], kinds))
        return (PASSED if enough and _pooled(rest, salt, line_alarm)[0] == PASSED else FEW), False
    return word, rings


def _hash(b: bytes) -> bytes:
    """hash.rs:46-48: the first 32 bytes of plain BLAKE2b-512."""
    return hashlib.blake2b(b, digest_size=64).digest()[:32]


def _line(rs: list[Row], salt: str):
    """rule.rs:143-167: the word by the line alone, whether a bar is passed, and the sums."""
    drawn = _of(rs, lambda x: x.kind != OTHER)
    if len({x.ask for x in drawn}) == len(drawn):
        picks = {x.ask: x.number for x in drawn}  # one reply a prompt: the salt picks nothing
    else:
        drawn.sort(key=lambda x: _hash(f"pick\n{salt}\nrequest-{x.number:08}\t".encode()))
        picks = {}
        for x in drawn:
            picks.setdefault(x.ask, x.number)
    live = _of(rs, lambda x: not x.pending)
    proved = _of(rs, lambda x: x.a > 0)
    kinds = [_sums(_of(proved, lambda x, k=k: x.kind == k and picks[x.ask] == x.number)) for k in (0, 1)]
    beside = _of(proved, lambda x: x.kind == OTHER or picks[x.ask] != x.number or not kinds[x.kind].read)

    def once(every: bool) -> int:
        return len({(x.kind, x.ask if x.kind == 0 else x.number)
                    for x in live if x.kind != OTHER and (every or x.cut)})

    flagged = (any(k.over for k in kinds)
               or _opened(beside) > 1 + 64 * len(beside) // 1000
               or _doubtful(beside)
               or _doubtful(proved)
               or once(False) > 1 + once(True) // 1000)
    good = all(k.n < LEAST or k.good for k in kinds) and any(k.read for k in kinds) and _few_open(proved)
    if len(proved) < len(live):
        word = INCOMPLETE
    elif flagged:
        word = OVER
    elif good:
        word = PASSED
    else:
        word = FEW
    return word, flagged, kinds


def _opened(rs) -> int:
    """rule.rs:169-171: how many are open (grade 6)."""
    return sum(x.a // 6 for x in rs)


def _doubtful(rs) -> bool:
    """rule.rs:173-176: over 3 + 2.4% of ended, judged replies have doubted endings."""
    ended = _of(rs, lambda x: x.ended and x.kind != OTHER)
    return sum(x.doubted for x in ended) > 3 + 24 * len(ended) // 1000


def _few_open(rs) -> bool:
    """rule.rs:178-180: open replies hold at most 5% of the tokens."""
    return 1000 * sum(x.a // 6 * x.n for x in rs) <= 50 * sum(x.n for x in rs)


@dataclass
class Sums:
    n: int
    open: int
    read: bool
    over: bool
    good: bool


def _sums(rs) -> Sums:
    """rule.rs:190-202. "The line is 7.75" (256ths of a nat a token)."""
    n, words, open_ = len(rs), sum(x.n for x in rs), _opened(rs)
    read, longer = n >= LEAST and words >= FULL * n, words > LONG * n
    over = (LINE_DEN * sum(price(x.n, x.a) for x in rs) > LINE_NUM * (words + SLACK * n)
            or sum(x.a // 6 * x.n for x in rs) > 1024 + 4 * words // 1000
            or (not longer and 100 * sum(min(x.far, 1) for x in rs) > 80 * n)
            or open_ > 1 + 64 * n // 1000
            or _doubtful(rs))
    means = sum(min(-(-price(x.n, x.a) * 4096 // (x.n + min(x.n, SLACK))), CAP * 4096) for x in rs)
    good = read and not longer and _few_open(rs) and means <= LINE_NUM * 1024 * n
    return Sums(n, open_, read, read and over, good)


# ---------------------------------------------------------------- the alarm (rule.rs:204-256)
def _kinds(rs, kset: int):
    return [x for x in rs if (kset >> x.kind) & 1 == 1]


def _mean(rs, f) -> list[int]:
    """rule.rs:225-232: one number a prompt, floored, in the order of asks."""
    by: dict = {}
    for x in rs:
        t = by.get(x.ask)
        if t is None:
            by[x.ask] = [f(x), 1]
        else:
            t[0] += f(x)
            t[1] += 1
    return [by[k][0] // by[k][1] for k in sorted(by)]


def _open_prompts(rs) -> int:
    """rule.rs:234-236."""
    return sum(_mean(rs, lambda x: x.a // 6 * 1024)) // 1024


def _many(rs) -> bool:
    """rule.rs:211: over two thirds of the prompts are open (more under 30)."""
    n = len(_mean(rs, lambda x: 0))
    return _open_prompts(rs) > max(2 * n // 3, 10 + n // 3)


def _newest(rs):
    """rule.rs:238-242: the replies to the last 100 prompts, if there are more."""
    seen: set = set()
    for i in range(len(rs) - 1, -1, -1):
        new = rs[i].ask not in seen
        seen.add(rs[i].ask)
        if new and len(seen) > 100:
            return rs[i + 1:]
    return []


def _far(rs, read: int, newest_only: bool, again: bool) -> bool:
    """rule.rs:204-222: the proved replies lie far past the line."""
    def is_open(x):
        return x.unbounded and (again or x.kind == OTHER)

    every = [x.but(a=6) if is_open(x) else x for x in rs]
    full = [] if again else _of(every, lambda x: x.n >= FULL)
    drawn = _kinds(every, 2)
    if not newest_only and ((sum(x.n for x in drawn) < FULL * len(drawn)) if again else read < 2):
        drawn = []

    def parts(sets):
        return [_kinds(its, k) for its in (every, full) for k in sets]

    rest = _of(rs, lambda x: x.n > 1 or not x.ended)
    return ((not newest_only and (_many(_kinds(every, ALL - read))
                                  or any(_many(p) for p in parts([1, 2, 4, ALL]))
                                  or _untied(drawn, 0)))
            or _untied(_newest(drawn), FULL * (not newest_only))
            or any(_many(_newest(p)) for p in parts([1, 2, ALL]))
            or (len(rest) < len(rs) and _far(rest, 0, newest_only, True)))


def _untied(rs, least: int) -> bool:
    """rule.rs:244-256: dear or often open, and the noise at their tokens no higher than chance."""
    prices = sorted(zip(_mean(rs, lambda x: price(x.n, x.a)), _mean(rs, lambda x: x.n)))
    n, words = len(prices), sum(w for _, w in prices)

    def dear(k):
        return sum(2 * p - DEAR * (w + SLACK) for p, w in prices[:k]) > 0

    if not (n >= LEAST and words >= least * n):
        return False
    if not ((dear(n) and dear(n - 3)) or _open_prompts(rs) > 8 + 64 * n // 1000):
        return False
    d = sum(_mean(rs, lambda x: min(x.r.lift(), x.n << 16)))
    return d < 0 or UNTIED_DEN * d * d < (UNTIED_NUM * words) << 32


def lift(r: Request) -> int:
    """rule.rs:258-272: the noise at a reply's tokens, less its mean, in 2^-16 nats."""
    if r.reply is None or len(r.seed) < 64:
        raise LiftUnavailable("the seed test needs the reply's tokens and its 64-digit seed")
    seed = bytes.fromhex(r.seed[:64])
    last = (1 << 31) - 1  # u32::MAX >> 1

    def noise(v: int, t: int) -> int:
        block = hashlib.blake2b(seed + t.to_bytes(4, "little") + (v >> 4).to_bytes(4, "little") + b"@",
                                digest_size=64).digest()
        word = int.from_bytes(block[8 * (v % 16 // 2): 8 * (v % 16 // 2) + 8], "little")
        w = (word >> (v % 2 * 32)) & 0xFFFF_FFFF
        x = min(w, w ^ 0xFFFF_FFFF)
        k = min(x, last - x)
        low = (1 << max(0, 21 - (32 - k.bit_length()))) - 1
        ends = [gumbel((last - kk) if x >> 30 == 1 else kk) for kk in (k & ~low & 0xFFFF_FFFF, k | low)]
        return ((ends[0] + ends[1]) >> 33) - LIFT_MEAN

    start = r.prompt_len - 1
    return sum(noise(v, (start + i) & 0xFFFF_FFFF) for i, v in enumerate(r.reply))


def gumbel(x: int) -> int:
    """rule.rs:274-290, as in upstream functions/ends/gumbel.py."""
    def rnd(y):
        cut = y.bit_length() - 24  # 104 - leading_zeros(u128)
        if cut >= 1:
            return ((y + (1 << (cut - 1)) - 1 + ((y >> cut) & 1)) >> cut) << cut
        return y

    def minus_ln(y, point):
        log2 = y.bit_length() - 1
        log, w = log2, y << (63 - log2)
        for _ in range(48):
            w *= w
            top = w >> 127
            log, w = 2 * log + top, w >> (63 + top)
        return (195_103_586_505_167 * ((point << 48) - log)) >> 48

    u = max(rnd(rnd(x) * 0xFF_FFFF), 0xFF_FFFF)
    if u < 1 << 39:
        return minus_ln(u, 60)
    return minus_ln(minus_ln((1 << 55) - u, 55), 53)


# ---------------------------------------------------------------- probes and the running alarm
def probes(requests: list[Request]) -> str | None:
    """rule.rs:292-307: a count of probes; no verdict."""
    counts: dict = {}
    for r in requests:
        if r.probe is None:
            continue
        x = row(r, 0, 0)
        word = ("pending" if x.pending else "missing" if r.score is None else "went on" if not x.empty
                else "shown" if x.a == 1 else "far")
        counts[(r.probe, word)] = counts.get((r.probe, word), 0) + 1
    told = [f"{kind} {word} {n}" for (kind, word), n in sorted(counts.items())]
    return f"ends probed: {', '.join(told)}; after a drawn end an honest model often goes on" if told else None


def load_alarm_table(path: str | Path) -> dict:
    """Read upstream's client/src/road/alarm.json from a checkout; it is not copied into NemoFlash."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def running(requests: list[Request], table: dict) -> tuple[str, int]:
    """rule.rs:309-332: the running alarm (check.py --running-alarm), sums in request order."""
    sums = [0] * len(table["sums"])
    seen: set = set()
    missed = -20
    rs = _of(rows(requests), lambda x: not x.pending and x.kind != OTHER)
    i = 0
    for x in rs:
        key = (x.ask, x.kind, "" if x.kind == 0 else (x.r.seed, x.r.copy))
        if key in seen:
            continue
        seen.add(key)
        i, this = i + 1, i
        if x.a == 0 and this - missed < 20:
            continue
        missed = this if x.a == 0 else missed
        if x.r.band is None:
            return "no running alarm without the texts", CODE_NOT
        far = 3 if x.a == 0 else min(x.far, 1) + int(x.far > 1 + x.n // LONG)
        for j, weights in enumerate(table["sums"]):
            own = weights[0 if x.n <= FULL else 1 + x.r.band]
            at = far if len(own) == 3 else (x.a + 6) % 7
            weight = own[at] if at < len(own) and isinstance(own[at], int) else 0
            sums[j] = max(sums[j] + weight, 0)
            if sums[j] >= table["most"]:
                return f"running ALARM at request {x.number}", CODE_ALARM
    return "no running alarm", CODE_NOT


# ---------------------------------------------------------------- upstream's trial format
def trial(lines) -> list[str]:
    """rule.rs:334-342: each line is {"salt", "rows"}; prints plain|strict|reply words."""
    out = []
    for line in lines:
        if not line.strip():
            continue
        case = json.loads(line)
        reqs = [Request.from_json(r) for r in case["rows"]]
        plain, strict = (group(reqs, case["salt"], flag)[0] for flag in (False, True))
        out.append("|".join([plain, strict] + [reply(r)[0] for r in reqs]))
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "trial":
        opener = __import__("gzip").open if argv[1].endswith(".gz") else open
        with opener(argv[1], "rt", encoding="utf-8") as f:
            for line in trial(f):
                print(line)
        return 0
    print(__doc__.split("\n\n")[0], file=sys.stderr)
    print("usage: python3 eval/rule.py trial CASES.jsonl[.gz]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

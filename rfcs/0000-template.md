---
rfc: NNNN
title: <short imperative title>
status: draft            # draft | review | accepted | implemented | superseded | rejected
authors: [<handle>]
created: YYYY-MM-DD
updated: YYYY-MM-DD
depends-on: []           # e.g. [0001, 0003]
supersedes: []
milestone: M?            # see docs/SPEC.md §12
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69   # FlashProve commit this RFC was written against
---

# RFC NNNN: <title>

## Summary

One paragraph. What changes, and why it matters for proving Nemotron 3 Ultra.

## Motivation

The problem, with evidence. Cite upstream FlashProve by path and line at the
pinned commit (`upstream:spec/MIXED.md` §3), and our own research notes
(`docs/research/...`). Separate what is **measured**, **documented upstream**,
and **estimated by us**.

## Goals / Non-goals

## Design

The proposal, precise enough that an engineer (or agent) can implement it
without asking. Interfaces, file formats, sizes, invariants. If it changes a
protocol, constraint system, or anything Lean reasons about, say so in bold.

## Soundness, hiding and trust impact

Which guarantee (soundness in the ROM, completeness, hiding, binding) this
touches, which Lean theorems or runs must be redone, and what becomes trusted
that was not before. "None" is a valid answer only with a reason.

## Resource impact

GPU HBM, host RAM, disk, wall time, proof size. Show the arithmetic.

## Test and acceptance plan

Exact commands, toys, and pass criteria. What "done" means.

## Alternatives considered

## Risks and open questions

Numbered. Each with an owner action (measure, ask upstream, prototype).

## Implementation status

None yet. Once code exists for this RFC, say here what is written, what has run (with run IDs and logs), and what the implementation found that the design above got wrong.

## References

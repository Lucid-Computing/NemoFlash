---
name: write-rfc
description: Use when writing a new RFC, revising an existing one, or moving an RFC's status in rfcs/. Triggers include "write an RFC for", "update RFC NNNN", "design how we will", a change that moves a decision in docs/SPEC.md, or preparing an RFC for review.
---

# Writing an RFC

An RFC says **how** one part of `docs/SPEC.md` is built, precisely enough that an engineer or agent can implement it without asking. Process: `rfcs/README.md`. Template: `rfcs/0000-template.md`.

## 1. Start

1. Read `docs/SPEC.md` (at least the sections your RFC implements) and the RFCs in `depends-on`.
2. Take the next free number, or the number the index already reserves. Copy the template to `rfcs/NNNN-kebab-title.md`.
3. Fill the front matter:
   - `rfc: NNNN` must match the file name.
   - `title` must be identical to the index row.
   - `status: draft`.
   - `created`/`updated` are today's date.
   - `depends-on: [NNNN, …]` may name only existing RFCs, and must form no cycle.
   - `milestone` is M0–M6 from SPEC §9.
   - `upstream-pin` is the commit you read.
4. The heading line must be exactly `# RFC NNNN: <title>`.
5. Add or update the row in `rfcs/README.md`'s index: same title, same status.

## 2. Fill every section

"None" needs a reason.

- **Summary.** One paragraph: what changes and why it matters for proving Ultra.
- **Motivation.** Evidence with tags:
  - `[up]` — `upstream:path:line` at the pin, opened and checked (`upstream-flashprove` skill);
  - `[hf]` — a Hugging Face file at the pinned revision;
  - `[ours]` — a tool or test here; quote its command;
  - `[est]` — assumptions written beside it;
  - `[measured]` — run ID and log path.

  Keep what is documented, computed and estimated visibly apart.
- **Design.** Interfaces, file paths in the fork, sizes, invariants, and the patch series it lands as. Say in **bold** if it changes the protocol, a constraint system, or anything Lean reasons about.
- **Soundness, hiding and trust impact.** Answer each of these:
  - Which guarantee is touched: soundness (ROM), completeness, hiding, binding?
  - Which Lean definitions and theorems change, and which runs must be redone (keep, seals, klq, spec-check)?
  - What becomes trusted that wasn't before?
  - Does Fiat–Shamir or the error budget move?

  Have the `soundness-reviewer` agent check this section.
- **Resource impact.** Show the arithmetic for HBM, host RAM, disk, wall time and proof size. Use `tools/hbm_estimate.py` and the `resource-estimate` skill. Every derived number is `[est]` with its inputs.
- **Test and acceptance plan.** Exact commands, toys, and pass criteria, with the upstream test names (`tests/takes.py`, `tests/suite/run.sh short`, …) and the rung of RFC 0014's ladder. "Done" must be checkable by someone else.
- **Alternatives considered.** Include the ones rejected and why: a reader must not re-propose them.
- **Risks and open questions.** Numbered, each with an action (measure / ask upstream / prototype) and an owner role.
- **References.** Upstream paths, HF URLs with revision, papers.

## 3. Quality bar

- No invented numbers, citations or upstream behaviour. Unknown is written "unknown" and becomes an open question.
- Terms of art are used exactly: "not run" ≠ "unsupported"; "only tested" ≠ "proved"; "kept", "listed".
- Numbers that a tool computes are pasted from the tool's output.
- Consistent with SPEC. If the RFC must move a SPEC decision, change `docs/SPEC.md` in the same commit and say so in the Summary.
- Short sentences. Tables for anything with more than three comparable items.

## 4. Check

```
python3 tools/check_docs.py                      # front matter, index, links
python3 -m unittest discover -s tests -v
```

Both must be clean.

## 5. Review

1. Set `status: review`.
2. Run the multi-lens review: Workflow `rfc-review` with `args: "rfcs/NNNN-….md"`.
3. Treat its report as input, not approval. Fix confirmed findings; answer refuted ones only if a reader might raise them again.
4. A human maintainer sets `accepted`. Agents never set `accepted` or `implemented` on their own.

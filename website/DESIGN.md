# NemoFlash Documentation Site — Design System

## Visual Direction: Observatory Ledger

Built for technical comprehension, cryptographic provenance, and calm long-form reading across light (**Paper Ledger**) and dark (**Observatory Night**) themes. Inspired by technical standards bulletins and scientific observatory monographs: hairline rules, tabular figures, zero marketing chrome, and strict provenance tagging.

## Color Tokens (`src/styles/tokens.css`)

| Role | Light (`[data-theme="light"]`) | Dark (`[data-theme="dark"]`) | Usage |
|---|---|---|---|
| Canvas | `#F7F8FA` | `#0D1117` | Outer page ground, figure caption rails |
| Surface | `#FFFFFF` | `#131922` | Masthead, reading sheets, data tables, figures |
| Subtle | `#EFF2F6` | `#1A222E` | Provenance strip, table headers, hover rows |
| Ink Primary | `#11161D` | `#EAF0F6` | Headings, prose body, primary figures (≥15:1) |
| Ink Secondary | `#424D5C` | `#A8B5C6` | Descriptions, metadata, table subtitles (≥8:1) |
| Ink Muted | `#596678` | `#8292A6` | Captions, axis ticks, hashes (≥5.3:1 AA) |
| Verify Accent | `#0A5E4D` | `#38CFAF` | Primary CTA, verified `PASSED`/`G = 0`, `[measured]` |
| Link Accent | `#144EB8` | `#79B2FF` | Hyperlinks, focus rings, `[ours]`, milestone badges |
| Caveat Accent | `#8C4908` | `#F0B254` | Explicit limits, `[est]` extrapolations, warnings |
| Refusal Accent | `#A81E17` | `#F57B73` | Negative tamper-refusal verdicts (`NO`), overflow bars |

## Typography

Self-hosted variable fonts via `@fontsource-variable/*` (zero external font CDN dependency):

- **Editorial display & section headings (`h1`, `h2`):** `Source Serif 4 Variable` (600 weight, `-0.025em` to `-0.018em` tracking, balanced wrapping).
- **Body prose, navigation, tables, labels:** `Source Sans 3 Variable` (16.5px / 1.72 line-height, `68ch` reading measure).
- **Digests, CLI blocks, tabular numbers, SVG annotations:** `JetBrains Mono Variable` (`font-variant-numeric: tabular-nums`).

## Layout Grammars

- **Overview (`/`):** Asymmetric hero (thesis + Proof Receipt Ledger sheet), 6-column tabular metrics strip, interactive 6-stage SVG architecture pipeline with inspector, two-proof specification table, primary-source ZKML landscape, explicit boundaries grid, and flat publication directory.
- **Editorial Blog (`/blog/`):** Centered `68ch` reading column + sticky right-margin TOC (`15.5rem`) with scrollspy, KaTeX math, Shiki dual-theme code blocks, and companion inline SVG figures.
- **Technical Reference (`/verify/`, `/benchmarks/`):** `58rem` wide content shell for multi-column tables and full-width SVG charts while constraining running paragraphs to `68ch`, paired with a sticky right-margin TOC.
- **Documentation & RFCs (`/spec/`, `/roadmap/`, `/research/*`, `/rfcs/*`):** Three-column documentation shell (`16.5rem` left repository rail + `68ch` prose column + `15.5rem` right TOC rail), collapsing cleanly below `1180px` and `860px`.

## Structural Discipline

- Single elevation layer: `1px solid` hairline borders and tonal surface steps (no ghost shadows, no nested cards).
- No eyebrow kickers above headings, no one-sided colored left borders on rounded boxes, no gradient text, no emoji icons (uniform 1.5px–1.75px stroke geometric SVGs).
- Evidence micro-taxonomy (`[measured]`, `[ours]`, `[up]`, `[hf]`, `[est]`, `[web]`) auto-styled inline at `12px` fixed rem across all ingested repository documentation.

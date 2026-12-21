"""NemoFlash calibration tooling (RFC 0008): the fitted ranges, streaming statistics,
decision rules, output files and the float32 layer-major reference forward.

Modules:
  ranges   - RFC 0008 §1's inventory as data, each range with its upstream citation
  stats    - streaming, mergeable per-(layer, quantity, slice) accumulators (stdlib only)
  decide   - §6's decision rules and §7's writers (summary.json, gain_bits_by_layer.json,
             verdict.md, manifest.json, histograms.json and, with numpy, histograms.npz)
  forward  - §3's driver in torch, import-guarded; its dry plan needs no torch
             (written, not run: its first run is the Nano test on P3)

How to run (from the repository root; tools/ has no __init__.py, so `tools` is a
namespace package and this one is importable as tools.calibrate):
  python3 -m tools.calibrate plan configs/nemotron-3-ultra.json
  python3 -m tools.calibrate merge OUT.json IN.json...
  python3 -m tools.calibrate decide STATS.json --control SUPER.json --out DIR
  python3 tools/calibrate/__main__.py ...          # the same, from anywhere

Everything but forward's torch part is pure Python 3.10+ with no dependencies.
"""
VERSION = "0.1.0"

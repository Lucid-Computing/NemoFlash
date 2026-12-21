"""Tests for tools/ultra_preflight.py on a made-up checkpoint: headers and zero bytes only, no real weights.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from math import prod
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import ultra_preflight as up  # noqa: E402

BIAS = "backbone.layers.1.mixer.gate.e_score_correction_bias"
# Two tiny shards: a norm and one expert's pair (the stacks), then the F32 bias and an MTP tensor.
SHARDS = {
    "model-00001-of-00002.safetensors": {
        "backbone.layers.0.norm.weight": ("BF16", [8]),
        "backbone.layers.1.mixer.experts.0.up_proj.weight": ("BF16", [4, 2]),
        "backbone.layers.1.mixer.experts.0.down_proj.weight": ("BF16", [2, 4]),
    },
    "model-00002-of-00002.safetensors": {BIAS: ("F32", [4]), "mtp.layers.0.norm.weight": ("BF16", [8])},
}
COUNT = {"backbone_params": 24, "parts": {"router_bias_fp32": 4}, "stored_params_hf": 32}


def shard(tensors, pad=8):
    head, at = {"__metadata__": None}, 0
    for name, (dtype, shape) in tensors.items():
        size = prod(shape) * up.ITEM[dtype]
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % pad)
    return len(text).to_bytes(8, "little") + text + bytes(at)


def made(folder, shards=SHARDS, **more):
    """Writes the checkpoint and returns its pin, as pinned() reads one."""
    files = {name: shard(t, **more) for name, t in shards.items()}
    where = {tensor: name for name, t in shards.items() for tensor in t}
    files["model.safetensors.index.json"] = json.dumps({"metadata": {"total_size": 80}, "weight_map": where}).encode()
    files["config.json"] = b"{}"
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.object(up.nemotron_params, "count", return_value=COUNT)
        patch.start()
        self.addCleanup(patch.stop)

    def refused(self, pin, word):
        with self.assertRaisesRegex(up.Refused, word):
            up.check(self.dir, pin)

    def test_pass_and_counts(self):
        n = up.check(self.dir, made(self.dir))
        self.assertEqual((len(n["shards"]), n["small"], n["tensors"]), (2, 2, 5))
        self.assertEqual((n["backbone"], n["bias"], n["bf16"], n["data_bytes"], n["stack_bytes"]), (24, 4, 32, 80, 32))

    def test_truncated_and_grown_shards(self):
        pin = made(self.dir)
        path = self.dir / "model-00001-of-00002.safetensors"
        whole = path.read_bytes()
        for data in (whole[:-1], whole + b"\0"):   # the pin's hash is not read: sizes alone refuse both
            path.write_bytes(data)
            self.refused(pin, "bytes on disk")

    def test_missing_shard_and_changed_small_file(self):
        pin = made(self.dir)
        (self.dir / "config.json").write_bytes(b"{} ")
        self.refused(pin, "config.json differs")
        (self.dir / "model-00002-of-00002.safetensors").unlink()
        self.refused(pin, "missing")

    def test_dtype(self):
        wrong = {k: dict(v) for k, v in SHARDS.items()}
        wrong["model-00002-of-00002.safetensors"][BIAS] = ("BF16", [8])
        self.refused(made(self.dir, wrong), "is BF16, and the release has it in F32")

    def test_off_grid(self):
        self.refused(made(self.dir, pad=1), "off its")   # an unpadded header of odd length

    def test_gap_and_index(self):
        pin = made(self.dir)
        path = self.dir / "model-00002-of-00002.safetensors"
        start, head = up.header(path)
        head[BIAS]["data_offsets"] = [8, 24]
        text = json.dumps(head).encode().ljust(start - 8)
        path.write_bytes(len(text).to_bytes(8, "little") + text + bytes(32))
        self.refused(pin, "lies at")
        pin = made(self.dir)
        index = json.loads((self.dir / "model.safetensors.index.json").read_text())
        index["weight_map"][BIAS] = "model-00001-of-00002.safetensors"
        (self.dir / "model.safetensors.index.json").write_text(json.dumps(index))
        pin["model.safetensors.index.json"] = hashlib.sha256((self.dir / "model.safetensors.index.json").read_bytes()).hexdigest()
        self.refused(pin, "the index puts")

    def test_counts_against_the_config(self):
        pin = made(self.dir)
        with mock.patch.object(up.nemotron_params, "count", return_value=COUNT | {"backbone_params": 25}):
            self.refused(pin, "backbone BF16 elements: 24 in the headers, 25 expected")

    def test_pin_lines(self):
        self.assertEqual(up.pinned("# note\n" + "a" * 64 + "  x.json\n"), {"x.json": "a" * 64})
        for bad in ("zz  x.json", "a" * 64 + "  ../x.json", ("a" * 64 + "  x\n") * 2):
            with self.assertRaises(up.Refused):
                up.pinned(bad)

    def cli(self, pin, *more):
        """(exit code, lines) of a call; a traceback would fail the call itself."""
        (self.dir / "pin").write_text("".join(f"{sha}  {name}\n" for name, sha in pin.items()))
        with contextlib.redirect_stdout(out := io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = up.main([str(self.dir), "--pin", str(self.dir / "pin"), *more])
        return code, out.getvalue().splitlines()

    def test_one_wrong_byte_of_the_right_length(self):
        pin = made(self.dir)
        code, lines = self.cli(pin, "--hash-shards")   # authentic: the only call that may say all hashes match
        self.assertEqual(code, 0)
        self.assertIn("ALL 4 FILE HASHES MATCH the pin", lines[-1])
        path = self.dir / "model-00001-of-00002.safetensors"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1                                   # a tensor's last byte; the length stays
        path.write_bytes(data)
        code, lines = self.cli(pin)                     # fast: passes, and says what it did not read
        self.assertEqual(code, 0)
        self.assertIn("HEADERS AND SIZES ONLY", lines[-1])
        self.assertIn("NOT checked", lines[-1])
        self.assertNotIn("MATCH the pin", " ".join(lines))
        code, lines = self.cli(pin, "--hash-shards")    # full: refuses, and names the shard
        self.assertEqual(code, 1)
        self.assertIn("REFUSED: 1 of 2 shards differ from the pin by SHA-256: model-00001-of-00002.safetensors", lines[-1])

    def test_site_is_a_lower_bound(self):
        code, lines = self.cli(made(self.dir), "--site", str(self.dir))
        self.assertEqual(code, 0)
        self.assertIn("does not show that the whole site fits", lines[-2])
        with mock.patch.object(up.shutil, "disk_usage", return_value=mock.Mock(free=31)):
            code, lines = self.cli(made(self.dir), "--site", str(self.dir))
        self.assertEqual((code, len(lines)), (1, 2))
        self.assertIn("under the lower bound of 32", lines[-1])

    def test_malformed_headers_refuse_in_one_line(self):
        name = "model-00002-of-00002.safetensors"
        good = {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}
        for bad in (
            b"{not json", b"[1, 2]", b'{"a": 1, "a": 2}', b"\xff\xfe",
            *(json.dumps({BIAS: good | change}).encode() for change in (
                {"dtype": 7}, {"dtype": []}, {"dtype": {}}, {"dtype": "F64"}, {"shape": [-4]}, {"shape": [4.0]}, {"shape": "4"}, {"shape": [True]},
                {"data_offsets": [0.0, 16.0]}, {"data_offsets": ["0", "16"]}, {"data_offsets": [0]}, {"data_offsets": [-16, 0]})),
            json.dumps({BIAS: "tensor"}).encode(),
        ):
            pin = made(self.dir)
            (self.dir / name).write_bytes(len(bad).to_bytes(8, "little") + bad + bytes(16))
            code, lines = self.cli(pin, "--hash-shards")
            self.assertEqual((code, len(lines)), (1, 1), bad)
            self.assertRegex(lines[0], r"^ultra_preflight: REFUSED: model-00002-of-00002\.safetensors", bad)
            self.assertLess(len(lines[0]), 300)
        for size in (0, 2**40):                          # no header, and one longer than the fork reads
            (self.dir / name).write_bytes(size.to_bytes(8, "little"))
            self.assertEqual(self.cli(pin)[0], 1)

    def test_malformed_small_files(self):
        for name, bad in (("model.safetensors.index.json", b"{"), ("model.safetensors.index.json", b'{"weight_map": [1]}'),
                          ("config.json", b"[")):
            pin = made(self.dir)
            (self.dir / name).write_bytes(bad)
            code, lines = self.cli(pin | {name: hashlib.sha256(bad).hexdigest()})
            self.assertEqual((code, len(lines)), (1, 1), bad)
            self.assertIn("REFUSED", lines[0])
        pin = made(self.dir)
        del pin["config.json"]
        self.assertIn("the pin names no config.json", self.cli(pin)[1][0])

    def test_a_config_the_parameter_model_cannot_read(self):
        pin = made(self.dir)
        with mock.patch.object(up.nemotron_params, "count", side_effect=KeyError("hidden_size")):
            code, lines = self.cli(pin)
        self.assertEqual(code, 1)
        self.assertIn("config.json is no NemotronH config", lines[0])

    def test_committed_pin_parses(self):
        pin = up.pinned((ROOT / "configs" / "ultra-checkpoint.sha256").read_text())
        self.assertEqual((len(pin), sum(n.endswith(".safetensors") for n in pin)), (232, 225))


if __name__ == "__main__":
    unittest.main()

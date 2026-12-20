"""tools/writer_v1.py: RFC 0012 V1's check, without the writer venv (issue #34).

The libraries are faked: these tests check the plumbing (offline, no remote code, local paths) and the
pattern comparison, not what transformers 5.19 or vLLM 0.32 do. V1 itself runs in the writer venv.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import writer_v1  # noqa: E402
from nemotron_params import pattern  # noqa: E402

ULTRA = ROOT / "configs" / "nemotron-3-ultra.json"
RAW = json.loads(ULTRA.read_text())
WANT = pattern(RAW)


def quiet(f, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = f(*args, **kw)
    return code, out.getvalue()


def absent(name):
    raise ImportError(f"No module named {name!r}")


class FakeLibs:
    """transformers and vllm.config stand-ins that record how they were called."""

    def __init__(self, cfg, version=("5.19.0", "0.32.0"), vllm_cfg=None, fail=None):
        self.calls, self.cfg, self.vllm_cfg = [], cfg, vllm_cfg or cfg
        libs = self

        class AutoConfig:
            @staticmethod
            def from_pretrained(path, **kw):
                libs.calls.append(("auto", path, kw, os.environ.get("HF_HUB_OFFLINE")))
                assert Path(path, "config.json").is_file()
                if fail == "auto":
                    raise ValueError("model type `nemotron_h` is not recognised")
                return libs.cfg

        class ModelConfig:
            def __init__(self, **kw):
                libs.calls.append(("vllm", kw["model"], kw, os.environ.get("HF_HUB_OFFLINE")))
                self.hf_config = libs.vllm_cfg
                self.hf_text_config = libs.vllm_cfg

        self.mods = {"transformers": SimpleNamespace(__version__=version[0], AutoConfig=AutoConfig),
                     "vllm": SimpleNamespace(__version__=version[1]),
                     "vllm.config": SimpleNamespace(ModelConfig=ModelConfig)}

    def __call__(self, name):
        return self.mods[name] if name in self.mods else absent(name)


class Pattern(unittest.TestCase):
    def test_expected_is_108(self):
        self.assertEqual(len(WANT), 108)
        self.assertEqual((WANT.count("M"), WANT.count("E"), WANT.count("*")), (48, 48, 12))

    def test_each_known_attribute(self):
        lst = SimpleNamespace(layers_block_type=RAW["layers_block_type"])
        self.assertEqual(writer_v1.extract(lst), [("layers_block_type", WANT)])
        self.assertEqual(writer_v1.extract(SimpleNamespace(hybrid_override_pattern=WANT)),
                         [("hybrid_override_pattern", WANT)])
        renamed = [{"mamba": "linear_attention", "attention": "full_attention"}.get(x, x)
                   for x in RAW["layers_block_type"]]
        self.assertEqual(writer_v1.extract(SimpleNamespace(layer_types=renamed)), [("layer_types", WANT)])
        both = SimpleNamespace(layers_block_type=RAW["layers_block_type"], hybrid_override_pattern=WANT,
                               layer_types=None)
        self.assertEqual([n for n, _ in writer_v1.extract(both)], ["layers_block_type", "hybrid_override_pattern"])

    def test_property_that_raises_is_skipped(self):
        class Cfg:
            hybrid_override_pattern = WANT

            @property
            def layers_block_type(self):
                raise AttributeError("derived only on save")
        self.assertEqual(writer_v1.extract(Cfg()), [("hybrid_override_pattern", WANT)])

    def test_judge(self):
        ok = writer_v1.judge("transformers", SimpleNamespace(layers_block_type=RAW["layers_block_type"]), WANT)
        self.assertEqual(ok[0][0], "PASS")
        self.assertIn("48 Mamba, 48 MoE, 12 attention", ok[0][1])
        swapped = list(RAW["layers_block_type"])
        swapped[0], swapped[1] = swapped[1], swapped[0]
        bad = writer_v1.judge("vllm", SimpleNamespace(layers_block_type=swapped), WANT)
        self.assertEqual(bad[0][0], "FAIL")
        self.assertIn("block 0 is 'E', not 'M'", bad[0][1])
        short = writer_v1.judge("vllm", SimpleNamespace(hybrid_override_pattern=WANT[:-1]), WANT)
        self.assertIn("107 blocks, not 108", short[0][1])
        self.assertEqual(writer_v1.judge("x", SimpleNamespace(), WANT)[0][0], "FAIL")
        odd = writer_v1.judge("x", SimpleNamespace(layers_block_type=["mamba", "sliding_attention"]), WANT)
        self.assertIn("sliding_attention", odd[0][1])


class Runs(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)  # the tool sets HF_HUB_OFFLINE and others: keep them to each test
        env.start()
        self.addCleanup(env.stop)

    def test_absent_exits_3(self):
        code, out = quiet(writer_v1.main, [str(ULTRA)], importer=absent)
        self.assertEqual(code, 3)
        self.assertIn("MISSING transformers is not importable", out)
        self.assertIn("MISSING vllm is not importable", out)
        self.assertEqual(out.splitlines()[-1], "V1: MISSING")

    @unittest.skipIf(importlib.util.find_spec("transformers") or importlib.util.find_spec("vllm"),
                     "this python has transformers or vllm")
    def test_absent_exits_3_as_a_program(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "writer_v1.py"), str(ULTRA)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertEqual(p.stdout.splitlines()[-1], "V1: MISSING")

    def test_pass_offline_no_remote_code(self):
        libs = FakeLibs(SimpleNamespace(layers_block_type=RAW["layers_block_type"]))
        code, out = quiet(writer_v1.main, [str(ULTRA)], importer=libs)
        self.assertEqual(code, 0, out)
        self.assertEqual(out.splitlines()[-1], "V1: PASSED")
        (auto, path, kw, offline), (vllm, vpath, vkw, voffline) = libs.calls
        self.assertEqual((kw["trust_remote_code"], kw["local_files_only"], offline), (False, True, "1"))
        self.assertEqual((vkw["trust_remote_code"], voffline), (False, "1"))
        self.assertFalse(Path(path).exists())  # a file is copied to a temporary folder, then removed

    def test_folder_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(ULTRA.read_text())
            renamed = SimpleNamespace(hybrid_override_pattern=WANT.replace("*", "M", 1))
            libs = FakeLibs(SimpleNamespace(layers_block_type=RAW["layers_block_type"]), vllm_cfg=renamed)
            code, out = quiet(writer_v1.main, [tmp], importer=libs)
            self.assertEqual(code, 1)
            self.assertIn("FAIL    vllm: hybrid_override_pattern gives", out)
            self.assertEqual(libs.calls[0][1], tmp)
            code, out = quiet(writer_v1.main, [tmp], importer=FakeLibs(None, fail="auto"))
            self.assertEqual(code, 1)
            self.assertIn("FAIL    AutoConfig.from_pretrained: ValueError: model type", out)

    def test_versions(self):
        libs = FakeLibs(SimpleNamespace(layers_block_type=RAW["layers_block_type"]), version=("4.57.0", "0.32.0"))
        code, out = quiet(writer_v1.main, [str(ULTRA)], importer=libs)
        self.assertEqual(code, 1)
        self.assertIn("FAIL    transformers 4.57.0, not the writer pin 5.19.0", out)
        code, _ = quiet(writer_v1.main, [str(ULTRA), "--any-version"], importer=libs)
        self.assertEqual(code, 0)
        code, out = quiet(writer_v1.main, [str(ULTRA), "--any-version", "--no-vllm"], importer=libs)
        self.assertEqual(code, 3)

    def test_never_downloads(self):
        with self.assertRaisesRegex(SystemExit, "never downloads"):
            quiet(writer_v1.main, ["nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"], importer=absent)


if __name__ == "__main__":
    unittest.main()

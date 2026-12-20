"""tools/release.py and schemas/release.schema.json (RFC 0011 §3-§5; issue #54).

Everything here is synthetic: made-up digests, manifests made from the RFC 0016 fixture, and an
"upstream" tree of a few lines per list file in upstream's forms. The sample lines in UPSTREAM_SAMPLES
are copied from upstream at the pin, to hold each format to the real files.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import release  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "manifests" / "20270115T081500Z-P1-commit-ultra-bf16.json"
MODEL = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16@77df655d5e9f8362164ed14dd8b48f8bce657498"
LABEL = "F" * 48 + "f501000000000000"

# One line of each file at the pin (c0b90132), to hold the formats to upstream's own.
UPSTREAM_SAMPLES = {
    "client/kits.txt": "53831cea98f1a82955245841f33b741e39753d999656d396be2e5b59b77a8e34 hidden-bf16",
    "run/plans.sums": "plan abfca5{0} 43cf8a{0} a9f0e2{0} hidden 42591e{0} 99 38ddf3{0}".format("0" * 58),
    "run/lean.sums": "0ea3ff5a2fd5c1de9f28f6d64727f2e129bd8d39b9d21028e011613f300e479d own bf16 - "
                     "f2137f" + "0" * 58,
    "plan/compiled.txt": "f706e6923f537cdb97ee9dff8fe2001c4ffcd1d983b0005b67ea30e431b4d7d4 bf16-8K to1K batch",
    "plan/written.txt": "0d64ae5ebf07c6a77360a9c77c7c210efbabb9e8da105409324b515e401ac7cc "
                        "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFb004000000000000 "
                        "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFb004000000000000"
                        "266f0ab9bc1016ba859ed211d7a86b6d99b98a67f2f402aad6e7adcf9177fddd bf16-8K to1K",
    "client/src/road/labelled.txt": "11d83362256fcf0b38311a2e357c407374940b75a8454c370a449cbb154da514 program "
                                    "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFc800000000000000",
    "client/src/road/edges.txt": "8192 score 1 null 738c5cc1a7871a292378813e6a4ca412a5c19ae20f5d8bdaa7a19f6deb14457e "
                                 "2e3ebcba6e563d5370463161815e1140aafb544aeebf2306a1cb2fc18a90fc3e # bf16",
    "proved/programs.sums": "61598a72a6b229eff0b5fc5332385fcee0fac8e9a4962eebda24eeb8cdd0501a plan stored - "
                            "a768f90d7e54447d76ca2cb218faa63f6e8ec1365c93c9f208c85f4b754ff096",
}


def d(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def quiet(f, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = f(*args)
    return code, out.getvalue(), err.getvalue()


def key_input(name="ultra-bf16"):
    return {
        "name": name,
        "kits": [{"vk_digest": d(name + "vk"), "label": f"{name} for Nemotron 3 Ultra"}],
        "pins": [d(name + "pin")],
        "plans_sums": [f"plan {d(name + 'p')} {d(name + 's')} {d(name + 'vk')} {name} {d('code')} 99 {d(name + 'pin')}"],
        "lean_sums": [f"{d(name + 'kept')} kept {name}", f"{d(name + 'own')} own {name} - {d(name + 'prog')}",
                      f"{d(name + 'seal')} seal {name} ranges.index {d(name + 'ri')}"],
        "compiled": [f"{d(name + 'head')} {name} proof batch"],
        "written": [f"{d(name + 'w')} {LABEL} {LABEL}{d(name + 'i')} {name} proof"],
        "labelled": [f"{d(name + 'l')} program {LABEL}", f"{d(name + 'x')} index {LABEL}{d(name + 'i')}"],
        "edges": [f"1024 score 1 null {d(name + 'model')} # {name}"],
        "programs_sums": [f"{d(name + 'lowered')} plan {name} - {d(name + 'prog')}"],
        "gate_runs": {role: f"20270201T00000{i}Z-P2-{role.replace('_', '-')}-{name}" for i, role in enumerate(release.GATE)},
    }


def release_input():
    site = {"name": "ultra1", "key": "ultra-bf16", "weights_commitment": d("w"), "safeguard_commitment": d("g"),
            "text_digest": d("t"), "index_seals": {"ranges.index": d("ri-seal")}}
    return {
        "schema_version": 1, "tag": "nemoflash-v0.1.0", "fork_commit": "ab" * 20,
        "upstream_pin": "c0b901329435f3060a9b98720529ef1d5575ae69", "model": MODEL,
        "keys": [key_input()], "sites": [site],
        "voucher": {"who": "maintainer1", "statement": f"I watched {d('w')} committed from {MODEL}; TEXT {d('t')}."},
        "readable_check": {"outcome": "not run", "run_id": None,
                           "statement": "not run; clients rely on keep (RFC 0011 §5 path B)"},
    }


def write_manifests(runs: Path, r: dict, **change):
    base = json.loads(FIXTURE.read_text())
    steps = {"keep": "lean-keep", "klq": "klq", "keep_records": "lean-keep", "make": "make"}
    for k in r["keys"]:
        for role, run_id in k["gate_runs"].items():
            m = dict(base, run_id=run_id, step=steps[role], key=k["name"], last_line=f"{role} of {k['name']}: yes")
            m["hardware"] = dict(base["hardware"], machine="P2", gpus=[])
            m.update(change.get(role, {}))
            (runs / run_id).mkdir(parents=True, exist_ok=True)
            (runs / run_id / "MANIFEST.json").write_text(json.dumps(m))


def fake_upstream(top: Path):
    """A few lines per list file, in upstream's forms, with their headers where upstream has one."""
    heads = {"run/plans.sums": "# Plans that have passed all audits\n", "run/lean.sums": "# What run/lean.py writes\n",
             "plan/compiled.txt": "# The digest of a listed schedule's head\n",
             "plan/written.txt": "# Programs whose labels come from the text\n",
             "client/src/road/labelled.txt": "# The files that may have the header written\n",
             "proved/programs.sums": "# What run/lean.py offer --sums prints\n",
             "plan/pinned.py": '"""Results."""\nPINS = {\n    "bf16": (\n        "' + d("bf16pin") + '",\n    ),\n}\n'
                               'APART = {\n    "bf16 twin": "' + d("bf16twin") + '",\n}\n'}
    for path, line in UPSTREAM_SAMPLES.items():
        p = top / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(heads.get(path, "") + line + "\n")
    (top / "plan/pinned.py").write_text(heads["plan/pinned.py"])


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.runs, self.up, self.fork = self.tmp / "runs", self.tmp / "up", self.tmp / "fork"
        fake_upstream(self.up)
        self.input = release_input()

    def build(self, r=None, **change):
        r = r or self.input
        write_manifests(self.runs, r, **change)
        (self.tmp / "in.json").write_text(json.dumps(r))
        out = self.tmp / "RELEASE.json"
        code, _, err = quiet(release.main, ["build", str(self.tmp / "in.json"), "--runs", str(self.runs),
                                            "--upstream", str(self.up), "-o", str(out)])
        return code, out, err

    def make_fork(self, rel: dict):
        shutil.copytree(self.up, self.fork)
        for f in release.FILES:
            p = self.fork / f.path
            block = release.expected_block(rel, f, upstream=p.read_text())
            p.write_text(p.read_text() + "".join(x + "\n" for x in block))


class Formats(Case):
    def test_formats_hold_upstream_lines(self):
        for f in release.FILES:
            if f.field != "pins":
                self.assertRegex(UPSTREAM_SAMPLES[f.path], f"^(?:{f.line})$", f.path)

    def test_eight_files_and_one_more(self):
        self.assertEqual(sum(f.rfc0011 for f in release.FILES), 8)
        self.assertEqual([f.path for f in release.FILES if not f.marker],
                         ["plan/written.txt", "client/src/road/labelled.txt"])


class Build(Case):
    def test_build_and_validate(self):
        code, out, err = self.build()
        self.assertEqual(code, 0, err)
        r = json.loads(out.read_text())
        self.assertEqual(release.check_release(r), [])
        gate = r["keys"][0]["gate"]
        self.assertEqual(sorted(g["role"] for g in gate), sorted(release.GATE))
        self.assertTrue(all(g["last_line"].endswith(": yes") for g in gate))
        self.assertEqual(set(r["upstream_lists"]), {f.path for f in release.FILES})
        self.assertEqual(quiet(release.main, ["validate", str(out)])[0], 0)

    def test_t1_refusals(self):
        cases = {
            "missing": ({}, "missing"),
            "failed": ({"klq": {"status": "failed", "exit_code": 1}}, "is failed, not done"),
            "exit": ({"make": {"exit_code": 2, "status": "done"}}, "exit code 2"),
            "running": ({"keep": {"status": "running", "exit_code": None}}, "is running"),
            "key": ({"keep_records": {"key": "ultra-bf16-8k"}}, "is of key 'ultra-bf16-8k'"),
            "step": ({"make": {"step": "setup"}}, "is step setup"),
            "pin": ({"klq": {"upstream_pin": "1" * 40}}, "is on upstream"),
        }
        for name, (change, why) in cases.items():
            with self.subTest(name):
                shutil.rmtree(self.runs, ignore_errors=True)
                if name == "missing":
                    write_manifests(self.runs, self.input)
                    shutil.rmtree(self.runs / self.input["keys"][0]["gate_runs"]["make"])
                    (self.tmp / "in.json").write_text(json.dumps(self.input))
                    code, _, err = quiet(release.main, ["build", str(self.tmp / "in.json"), "--runs", str(self.runs),
                                                        "-o", str(self.tmp / "R.json")])
                    why = "no manifest"
                else:
                    code, _, err = self.build(**change)
                self.assertEqual(code, 1, name)
                self.assertIn(why, err)
                self.assertFalse((self.tmp / "R.json").exists())

    def test_a_key_without_a_role_is_refused(self):
        del self.input["keys"][0]["gate_runs"]["klq"]
        code, _, err = self.build()
        self.assertEqual(code, 1)
        self.assertIn("klq: no run named", err)

    def test_consistency(self):
        code, out, _ = self.build()
        good = json.loads(out.read_text())
        breaks = {
            "kit": (lambda k: k["kits"][0].update(vk_digest=d("other")), "which the key's kits.txt lines lack"),
            "pin": (lambda k: k.update(pins=[d("other")]), "a pin that plan/pinned.py does not"),
            "lean form": (lambda k: k["lean_sums"].append(f"{d('z')} kept"), "not of upstream's form"),
            "lean plan": (lambda k: k["lean_sums"].append(f"{d('z')} kept bf16"), "names plan 'bf16'"),
            "edge": (lambda k: k["edges"].__setitem__(0, k["edges"][0].replace("# ultra-bf16", "# bf16")), "edges.txt"),
            "written set": (lambda k: k["written"].__setitem__(0, k["written"][0].replace(" ultra-bf16 ", " bf16 ")),
                            "plan/written.txt line names set 'bf16'"),
            "label": (lambda k: k["labelled"].append(f"{d('q')} program short"), "not of upstream's form"),
            "vk": (lambda k: k["kits"][0].update(vk_digest="xyz"), "does not match"),
            "labels": (lambda k: k["labelled"].pop(), "not those plan/written.txt's lines imply"),
        }
        for name, (f, why) in breaks.items():
            with self.subTest(name):
                r = json.loads(json.dumps(good))
                f(r["keys"][0])
                self.assertTrue(any(why in e for e in release.check_release(r)), (name, release.check_release(r)))
        r = json.loads(json.dumps(good))
        r["voucher"]["statement"] = "I vouch."
        errors = release.check_release(r)
        self.assertTrue(any("weights_commitment" in e for e in errors) and any("revision" in e for e in errors))
        r = json.loads(json.dumps(good))
        r["sites"][0]["safeguard_commitment"] = d("g") + "+probe.v1:" + d("h")  # run/ask.py:54's form
        self.assertEqual(release.check_release(r), [])
        r["sites"][0]["key"] = "ultra-bf16-8k"
        self.assertTrue(any("not in the release" in e for e in release.check_release(r)))


class Lines(Case):
    def test_lines(self):
        _, out, _ = self.build()
        code, text, _ = quiet(release.main, ["lines", str(out)])
        self.assertEqual(code, 0)
        k = self.input["keys"][0]
        kits = text.split("== client/kits.txt")[1].split("\n==")[0].splitlines()
        self.assertIn(release.MARKER, kits)
        self.assertIn(f"{k['kits'][0]['vk_digest']} ultra-bf16 for Nemotron 3 Ultra", kits)
        written = text.split("== plan/written.txt")[1].split("\n== client")[0].splitlines()[1:]
        self.assertNotIn(release.MARKER, [x for x in written if not x.startswith("==")])
        self.assertIn(k["written"][0], written)
        self.assertIn(f'PINS["ultra-bf16"] = (\n    "{k["pins"][0]}",\n)', text)
        code, text, _ = quiet(release.main, ["lines", str(out), "--file", "client/kits.txt", "--no-marker"])
        self.assertNotIn(release.MARKER, text)
        self.assertEqual(quiet(release.main, ["lines", str(out), "nope"])[0], 1)

    def test_pinned_block_is_python(self):
        _, out, _ = self.build()
        r = json.loads(out.read_text())
        r["keys"][0]["twin_pin"] = d("twin")
        ns = {}
        exec((self.up / "plan/pinned.py").read_text() + "\n".join(
            release.expected_block(r, release.BY_PATH["plan/pinned.py"])) + "\n", ns)
        self.assertEqual(ns["PINS"]["ultra-bf16"], (d("ultra-bf16pin"),))
        self.assertEqual(ns["APART"]["ultra-bf16 twin"], d("twin"))
        self.assertEqual(ns["PINS"]["bf16"], (d("bf16pin"),))

    def test_upstream_lines_are_not_repeated(self):
        shared = UPSTREAM_SAMPLES["client/src/road/labelled.txt"]  # a program both share ("Sets share rows")
        self.input["keys"][0]["written"].append(f"{d('w2')} {shared.split()[2]} - ultra-bf16 proof2")
        self.input["keys"][0]["labelled"].append(shared)
        _, out, _ = self.build()
        r = json.loads(out.read_text())
        f = release.BY_PATH["client/src/road/labelled.txt"]
        block = release.expected_block(r, f, upstream=(self.up / f.path).read_text())
        self.assertNotIn(UPSTREAM_SAMPLES[f.path], block)
        self.assertEqual(len(block), 2)


class CheckLists(Case):
    def setUp(self):
        super().setUp()
        _, self.out, _ = self.build()
        self.rel = json.loads(self.out.read_text())
        self.make_fork(self.rel)

    def check(self, *more):
        return quiet(release.main, ["check-lists", str(self.fork), str(self.out), *more])

    def test_passes(self):
        code, text, _ = self.check()
        self.assertEqual(code, 0, text)
        self.assertTrue(text.splitlines()[-1].startswith("check-lists: PASSED"))
        self.assertEqual(self.check("--upstream", str(self.up))[0], 0)

    def test_upstream_line_touched(self):
        p = self.fork / "client/kits.txt"
        p.write_text(p.read_text().replace("hidden-bf16", "hidden-bf16 ", 1))
        code, text, _ = self.check()
        self.assertEqual(code, 1)
        self.assertIn("upstream's lines are not byte-identical", text)

    def test_unlisted_line(self):
        p = self.fork / "run/lean.sums"
        p.write_text(p.read_text() + f"{d('evil')} kept ultra-bf16\n")
        code, text, _ = self.check()
        self.assertEqual(code, 1)
        self.assertIn("RELEASE.json does not list", text)

    def test_missing_line_and_its_tie(self):
        p = self.fork / "client/kits.txt"
        p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n")
        code, text, _ = self.check()
        self.assertEqual(code, 1)
        self.assertIn("missing, e.g.", text)
        self.assertIn("is not in client/kits.txt", text)

    def test_no_marker_in_written(self):
        p = self.fork / "plan/written.txt"
        lines = p.read_text().splitlines()
        p.write_text("\n".join([*lines[:2], release.MARKER, *lines[2:]]) + "\n")
        self.assertEqual(self.check()[0], 1)

    def test_two_keys_in_order(self):
        r = release_input()
        r["keys"].append(key_input("ultra-bf16-8k"))
        _, out, err = self.build(r)
        rel = json.loads(out.read_text())
        shutil.rmtree(self.fork)
        self.make_fork(rel)
        self.assertEqual(quiet(release.main, ["check-lists", str(self.fork), str(out)])[0], 0)
        text = (self.fork / "client/kits.txt").read_text()
        self.assertEqual(text.count(release.MARKER), 1)
        self.assertLess(text.index("ultra-bf16 for"), text.index("ultra-bf16-8k for"))

    def test_cli(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "release.py"), "check-lists", str(self.fork),
                            str(self.out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(p.stdout.splitlines()[-1], r"^check-lists: PASSED: 0 error\(s\), 1 key\(s\)$")


@unittest.skipUnless(shutil.which("ssh-keygen"), "ssh-keygen is not installed")
class Signing(Case):
    def test_sign_and_verify(self):
        _, out, _ = self.build()
        key = self.tmp / "release_key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "test", "-f", str(key)], check=True)
        signers = self.tmp / "allowed_signers"
        signers.write_text(f'release@nemoflash namespaces="{release.NAMESPACE}" {(self.tmp / "release_key.pub").read_text()}')
        self.assertEqual(quiet(release.main, ["sign", str(out), "--key", str(key)])[0], 0)
        self.assertEqual(quiet(release.main, ["sign", str(out), "--key", str(key)])[0], 1)  # signed once
        args = ["verify", str(out), "--signers", str(signers), "--identity", "release@nemoflash"]
        self.assertEqual(quiet(release.main, args)[0], 0)
        out.write_text(out.read_text().replace("nemoflash-v0.1.0", "nemoflash-v0.1.1"))
        self.assertEqual(quiet(release.main, args)[0], 1)


if __name__ == "__main__":
    unittest.main()

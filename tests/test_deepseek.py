"""Check the experiment sources without a FlashProve checkout, weights or a GPU."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from deepseek import package


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "deepseek"


def split_modules(path):
    text = path.read_text()
    if path.suffix == ".sh":
        yield from re.findall(r"-m split\.(\w+)", text)
        return
    for node in ast.walk(ast.parse(text, filename=str(path))):
        if isinstance(node, ast.ImportFrom) and node.module == "split":
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("split."):
            yield node.module.split(".")[1]
        elif isinstance(node, ast.Import):
            yield from (n.name.split(".")[1] for n in node.names if n.name.startswith("split."))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Subprocess modules are separate arguments. Ignore mentions in prose and diagnostics.
            if match := re.fullmatch(r"split\.(\w+)|split/(\w+)\.py", node.value):
                yield match[1] or match[2]


class DeepSeek(unittest.TestCase):
    def test_patch(self):
        pin = json.loads((ROOT / "configs/flashprove-limits.json").read_text())["upstream_commit"]
        self.assertEqual(package.PIN, pin)
        stats = subprocess.check_output(["git", "apply", "--numstat", SOURCE / "flashprove.patch"],
                                        cwd=ROOT, text=True)
        self.assertEqual([line.split("\t")[-1] for line in stats.splitlines()],
                         ["cpu/chain/g127.h", "functions/exact/sites.py", "plan/function.py"])

    def test_scripts_and_closure(self):
        scripts = [*SOURCE.glob("one/*.sh"), *SOURCE.glob("say/*.sh")]
        for path in scripts:
            subprocess.run(["bash", "-n", path], check=True)
        writer = list((SOURCE / "say").rglob("*.py"))
        split = SOURCE / "split"
        for path in [*writer, *split.glob("*.py")]:
            compile(path.read_bytes(), str(path), "exec")
        pending = [*scripts, *writer, split / "test_edge.py", split / "test_bind.py"]
        seen = set()
        while pending:
            path = pending.pop()
            if path not in seen:
                seen.add(path)
                pending.extend(split / f"{name}.py" for name in split_modules(path))
        self.assertEqual(set(split.glob("*.py")), {p for p in seen if p.parent == split})

    def test_local_manifests(self):
        # Only the files added to the upstream export, including both copies of split.cu.
        for say, digest in (
            (False, "6df77e8c2c55bc4954abde9099cd6fcedc5e78d88f9ad7a396dcd5ebe33027c8"),
            (True, "5f4aa63ff468e056513ead88dcd9a028c3b1210a3bbe4cba384688c1df0ac63b"),
        ):
            with self.subTest(say=say), tempfile.TemporaryDirectory() as tmp:
                package.add_sources(Path(tmp), say=say)
                self.assertEqual(hashlib.sha256(package.manifest(Path(tmp))).hexdigest(), digest)

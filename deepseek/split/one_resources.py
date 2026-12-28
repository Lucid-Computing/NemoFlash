"""Conservative admission checks. On a tmpfs every new byte needs both memory and space."""
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

GB = 10**9


def available():
    if sys.platform == "darwin":
        # Include inactive cache. The sandbox may deny vm_stat, in which case report the physical ceiling.
        try:
            stats = sp.check_output(["vm_stat"], text=True, stderr=sp.DEVNULL)
            pages = dict(row.split(":") for row in stats.splitlines()[1:] if ":" in row)
            return sum(int(pages[k].strip(" .")) for k in ("Pages free", "Pages inactive", "Pages speculative")) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, sp.CalledProcessError, KeyError, ValueError):
            print("vm_stat unavailable, checking physical ceiling only", flush=True)
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    info = Path("/proc/meminfo").read_text().splitlines()
    left = next(int(s.split()[1])*1024 for s in info if s.startswith("MemAvailable:"))
    root = Path("/sys/fs/cgroup")
    # SLURM may impose a tighter limit at the parent job or step. Inactive file cache can be reclaimed.
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            current = root / line[3:].lstrip("/")
            while current.is_relative_to(root):
                limit = current / "memory.max"
                if limit.exists() and (s := limit.read_text().strip()) != "max":
                    stats = dict(x.split() for x in (current / "memory.stat").read_text().splitlines())
                    cached = min(int(stats["inactive_file"]), max(0, int(stats["file"])-int(stats["shmem"])))
                    left = min(left, int(s) - int((current / "memory.current").read_text()) + cached)
                current = current.parent
    return left


def cards_free(n):
    lines = sp.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                             "--format=csv,noheader,nounits"], text=True)
    devices = [[s.strip() for s in row.split(",")] for row in lines.splitlines()]
    names = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = names.split(",") if names is not None else [item[0] for item in devices]
    chosen = set()
    for name in visible[:n]:
        matches = [(u, int(free)) for i, u, free in devices if i == name or u.startswith(name)]
        if len(matches) != 1 or matches[0][1] * (1<<20) < 144*GB:
            raise ValueError(f"GPU {name} missing or under 144 GB free")
        chosen.add(matches[0][0])
    if len(chosen) != n:
        raise ValueError(f"need {n} distinct visible cards")


def room(name, path, disk=1, host=8, cards=0):
    free, ram = shutil.disk_usage(path).free / GB, available() / GB
    print(f"{name} free disk {free:.1f} GB, available RAM {ram:.1f} GB, need {disk:g} and {disk+host:g}", flush=True)
    if free < disk or ram < disk + host:
        raise OSError(f"{name} insufficient space or available RAM, resume with the same WORK")
    if cards:
        cards_free(cards)

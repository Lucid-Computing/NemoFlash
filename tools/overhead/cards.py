"""Check the GPU allocation and available host memory before a load."""
import os
import subprocess
import sys
from pathlib import Path


def check(gb):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    query = ["nvidia-smi", "--query-gpu=uuid,name,memory.used", "--format=csv,noheader,nounits"]
    cards = subprocess.check_output(query, text=True).splitlines()
    free = {uuid for uuid, name, used in (line.split(", ") for line in cards)
            if "H200" in name and int(used) < 1000}
    if len(set(visible)) != 8 or len(cards) != 8 or len(free) != 8:
        raise SystemExit("need eight free H200s")
    available = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                     if s.startswith("MemAvailable:"))
    if available < gb * 1_000_000:
        raise SystemExit(f"need {gb} GB of available host memory")


if __name__ == "__main__":
    check(int(sys.argv[1]))

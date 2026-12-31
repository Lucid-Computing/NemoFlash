"""Check the GPU allocation and available host memory before a load."""
import os
import subprocess
import sys
from pathlib import Path


def check(gb):
    query = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used", "--format=csv,noheader,nounits"]
    cards = [line.split(", ") for line in subprocess.check_output(query, text=True).splitlines()]
    named = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = [index for index, *_ in cards] if named is None else named.split(",")
    free = [(index, uuid) for index, uuid, name, used in cards if "H200" in name and int(used) < 1000]
    picked = {card for card in free for name in visible if name in card}
    if not len(visible) == len(cards) == len(picked) == 8:
        raise SystemExit("need eight free H200s")
    available = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                     if s.startswith("MemAvailable:"))
    if available < gb * 1_000_000:
        raise SystemExit(f"need {gb} GB of available host memory")


if __name__ == "__main__":
    check(int(sys.argv[1]))

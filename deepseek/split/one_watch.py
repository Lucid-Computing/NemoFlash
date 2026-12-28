"""One supervisor for the whole run, including long GPU calls and expansion workers."""
from contextlib import suppress
from multiprocessing import Pipe
from pathlib import Path
from time import monotonic
import math
import os
import shutil
import signal
import stat
import subprocess as sp
import sys

from split import one_resources as resources
from split.one_resources import GB

channel = None
PERIOD = 60
RESERVE = 250 * GB
SCRATCH = ("expanded", "profiles", "full", "small", "toy8", "toy2", "tmp", ".build", "build")


def report(name):
    if channel is not None:
        channel.send_bytes(name.encode())
        channel.recv_bytes()  # Wait for the supervisor to admit this stage.


def room(name, path, disk=1, host=8, cards=0):
    report(name)
    resources.room(name, path, disk, host, cards)


def used(root):
    """Allocated bytes like du, counting each inode once. The job creates and renames files as we walk."""
    seen = set()

    def visit(path):
        try:
            s = os.lstat(path)
            key = (s.st_dev, s.st_ino)
            if key in seen:
                return 0
            seen.add(key)
            total = s.st_blocks * 512
            if stat.S_ISDIR(s.st_mode):
                with os.scandir(path) as items:
                    total += sum(visit(e.path) for e in items)
            return total
        except (FileNotFoundError, NotADirectoryError):
            return 0

    return visit(root)


def memory():
    available = resources.available()
    if sys.platform == "darwin":
        return available, available
    lines = Path("/proc/meminfo").read_text().splitlines()
    free = next(int(s.split()[1])*1024 for s in lines if s.startswith("MemAvailable:"))
    return free, available


class Limit(Exception):
    pass


def log(*args, **kwargs):
    # A full log filesystem must not interrupt emergency cleanup.
    with suppress(OSError):
        print(*args, **kwargs, flush=True)


def supervise(root, command):
    if (root.name != "ds-one" or root != root.resolve() or root.stat().st_uid != os.geteuid()
            or not (root / ".scratch").is_file()):
        raise ValueError("use one.sh with its private WORK/ds-one")
    cap = float(os.environ["LIMIT_GB"]) * GB
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("LIMIT_GB must be a nonnegative, finite number of decimal GB")
    protected = {Path(os.environ[k]).resolve() for k in ("MODEL", "WALKED", "CHECKER", "BACK") if k in os.environ}
    start = monotonic()
    label = "start"

    def check(show=False, finished=False):
        size = used(root)
        free, ram = memory()
        reason = f"WORK reached LIMIT_GB ({size} B)" if size >= cap else (
            f"machine RAM below 250 GB free ({free} B)" if free < RESERVE else "")
        if show or reason:
            log(f"[{monotonic()-start:.0f} s] {label} WORK {root} used {size/GB:.3f}/{cap/GB:g} GB,"
                f" machine RAM free {free/GB:.6f} GB, available to job {ram/GB:.2f} GB")
        if reason and not finished:
            raise Limit(reason)
        return 0.2 if min(cap-size, free-RESERVE) < 64*GB else 1

    def interrupted(number, frame):
        raise SystemExit(128+number)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        interval = check(True)
        deadline = start + PERIOD
        parent, child = Pipe()
        with parent, child:
            job = sp.Popen([*command, str(child.fileno())], pass_fds=(child.fileno(),), start_new_session=True)
            child.close()
            try:
                while True:
                    event = parent.poll(max(0, min(interval, deadline-monotonic())))
                    if event:
                        try:
                            label = parent.recv_bytes().decode()
                        except EOFError:
                            break
                    tick = monotonic() >= deadline
                    interval = check(event or tick)
                    if tick:
                        deadline += PERIOD
                    if event:
                        parent.send_bytes(b"ok")
                status = job.wait()
            except BaseException:
                # The prover can mask SIGTERM. Stop its private process group before removing anything.
                with suppress(ProcessLookupError):
                    os.killpg(job.pid, signal.SIGKILL)
                job.wait()
                raise
        label = "exit"
        check(True)
        return status
    except Limit as error:
        log(f"STOP {error}. Removing ds-one scratch only.")
        for name in SCRATCH:
            path = root / name
            try:
                if path.is_symlink():
                    path.unlink()
                elif any(p.is_relative_to(path) for p in protected):
                    log("preserving input or return location under", path)
                elif path.is_dir():
                    shutil.rmtree(path)
            except OSError as exc:
                log("cleanup failed", path, exc, file=sys.stderr)
        label = "after cleanup"
        check(True, finished=True)
        return 75

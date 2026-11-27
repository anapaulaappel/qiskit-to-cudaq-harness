"""Runs untrusted Python code in an isolated subprocess, with a memory limit and a time limit.

Why the memory limit is mandatory: in CUDA-Q 0.16 (qpp-cpu), a gate whose control equals its target, for example
x.ctrl(q[0], q[0]), compiles and then consumes memory without bound during simulation. Several such candidates in
parallel have taken down a 36 GB machine.

macOS does not enforce RLIMIT_AS, so the watchdog samples instead: every 0.1 s we add up the memory of the process
and its children (phys_footprint, which includes compressed memory; RSS does not) and kill the tree if it goes over
the limit. Adapted from qiskit-to-cudaq-idiomatico/verify/runner.py.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from harness.prompts import P

MEMORY_LIMIT_MB = 3072
INTERVAL = 0.1


class _RUsage(ctypes.Structure):                  # rusage_info_v2 (sys/resource.h); only the first fields matter
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f, ctypes.c_uint64) for f in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint")] + [("rest", ctypes.c_uint64 * 40)]


try:
    _libproc = ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform == "darwin" else None
except OSError:
    _libproc = None


def _bytes(p: psutil.Process) -> int:
    if _libproc is not None:
        r = _RUsage()
        if _libproc.proc_pid_rusage(p.pid, 2, ctypes.byref(r)) == 0:
            return max(r.phys_footprint, r.resident_size)
    return p.memory_info().rss


def _memory_mb(proc: psutil.Process) -> float:
    total = 0
    try:
        for p in [proc, *proc.children(recursive=True)]:
            try:
                total += _bytes(p)
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total / 2**20


def _kill_tree(proc: psutil.Process) -> None:
    try:
        procs = [*proc.children(recursive=True), proc]
    except psutil.Error:
        procs = [proc]
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=5)


@dataclass
class Execution:
    status: str          # "ok", "error" (non-zero exit code), "timeout" or "memory"
    exit_code: int | None
    stdout: str
    stderr: str
    seconds: float


def run(cmd: list[str], cwd: str | Path, timeout: float = 60, limit_mb: float = MEMORY_LIMIT_MB) -> Execution:
    """Runs a watched command. stdout/stderr go to temporary files (no deadlock with large output)."""
    t0 = time.monotonic()
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=err, text=True)
        proc, deadline, reason = psutil.Process(p.pid), t0 + timeout, None
        while p.poll() is None:
            if _memory_mb(proc) > limit_mb:
                reason = "memory"
            elif time.monotonic() > deadline:
                reason = "timeout"
            if reason:
                _kill_tree(proc)
                p.wait()
                break
            time.sleep(INTERVAL)
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    status = reason or ("ok" if p.returncode == 0 else "error")
    return Execution(status, None if reason else p.returncode, stdout, stderr, time.monotonic() - t0)


def run_python(code: str, timeout: float = 60, limit_mb: float = MEMORY_LIMIT_MB,
               python: str = sys.executable) -> Execution:
    """Writes the code to a temporary directory and runs it with `python -I` (not inheriting the current directory).

    The file name comes from the prompt language (`codigo.py` in the measured runs): it appears in tracebacks the model
    reads.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / P.SCRIPT_FILE
        path.write_text(code, encoding="utf8")
        return run([python, "-I", "-W", "ignore", str(path)], tmp, timeout, limit_mb)

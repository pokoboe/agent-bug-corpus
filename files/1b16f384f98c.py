"""Fault-injection check for the cross-process GPU mutex (ADR-0030): several PROCESSES each enter
`gpu_lock()` and hold it briefly; their hold-intervals must NOT overlap (the host filelock
serializes across processes, which a bare asyncio.Lock could not). Also checks intra-process
serialization (two coroutines in one loop). No GPU / no stack needed — only the lock is exercised.

Run:  PYTHONPATH="worker;." worker/venv/Scripts/python tooling/verify_gpu_lock_unit.py
"""
import asyncio
import os
import subprocess
import sys
import tempfile
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)

from filelock import FileLock, Timeout  # noqa: E402

from app.core.gpu import gpu_lock  # noqa: E402

failures: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def _intervals_disjoint(intervals, tol=0.02) -> bool:
    """True if no two [t0,t1] hold-windows overlap (allowing a small scheduling tolerance)."""
    s = sorted(intervals, key=lambda x: x[0])
    return all(s[i][0] >= s[i - 1][1] - tol for i in range(1, len(s)))


# --- worker subprocess body: acquire the REAL gpu_lock, hold, append (pid, t0, t1) ---
_CHILD = (
    "import asyncio,os,sys,time\n"
    "root=os.environ['RT_ROOT']\n"
    "sys.path.insert(0,os.path.join(root,'worker'));sys.path.insert(0,root)\n"
    "from app.core.gpu import gpu_lock\n"
    "async def main():\n"
    "    async with gpu_lock():\n"
    "        t0=time.time();time.sleep(float(os.environ['RT_HOLD']));t1=time.time()\n"
    "        open(os.environ['RT_RESULTS'],'a').write(f'{os.getpid()} {t0:.5f} {t1:.5f}\\n')\n"
    "asyncio.run(main())\n"
)


def main() -> None:
    print("1. cross-process serialization (filelock)")
    results = os.path.join(_ROOT, "_gpu_lock_test_results.tmp")
    if os.path.exists(results):
        os.remove(results)
    hold = 0.3
    n = 3
    env = {**os.environ, "RT_ROOT": _ROOT, "RT_RESULTS": results, "RT_HOLD": str(hold)}
    procs = [subprocess.Popen([sys.executable, "-c", _CHILD], env=env) for _ in range(n)]
    for p in procs:
        p.wait(timeout=60)
    lines = []
    if os.path.exists(results):
        lines = [ln.split() for ln in open(results).read().splitlines() if ln.strip()]
        os.remove(results)
    intervals = [(float(a), float(b)) for _pid, a, b in lines]
    check(f"all {n} processes acquired the lock", len(intervals) == n, f"got {len(intervals)}")
    check("process hold-windows are disjoint (serialized)", _intervals_disjoint(intervals),
          str(sorted(intervals)))
    # sanity: total wall >= n*hold proves they did NOT run concurrently
    if intervals:
        span = max(b for _a, b in intervals) - min(a for a, _b in intervals)
        check("total span >= n*hold (no overlap)", span >= n * hold - 0.05, f"span={span:.2f}")

    print("2. intra-process serialization (asyncio.Lock)")

    async def _two_coros():
        marks: list[tuple[float, float]] = []

        async def hold_once():
            async with gpu_lock():
                t0 = time.time()
                await asyncio.sleep(0.1)
                marks.append((t0, time.time()))

        await asyncio.gather(hold_once(), hold_once())
        return marks

    marks = asyncio.run(_two_coros())
    check("two coroutines serialized", len(marks) == 2 and _intervals_disjoint(marks), str(marks))

    print("3. cross-thread release frees the lock (regression: 2026-06-28 GPU wedge)")
    # gpu_lock() acquires/releases the host filelock via asyncio.to_thread — i.e. on ARBITRARY
    # thread-pool threads. With filelock's default (thread_local=True) the OS handle lives in a
    # thread-local, so a release on a different thread than the acquire NO-OPs and the lock LEAKS,
    # wedging every later gpu_lock() forever. Guard both the config and the behaviour.
    import threading

    from app.core.gpu import _GPU_FLOCK  # noqa: PLC0415

    check("_GPU_FLOCK is NOT thread-local (else to_thread release leaks)",
          _GPU_FLOCK.is_thread_local() is False)

    # Behavioural check on an ISOLATED lockfile (NOT the shared host GPU lock — so a live worker
    # mid-transcribe can't make this flap), built with the SAME thread_local setting as _GPU_FLOCK.
    iso = os.path.join(tempfile.gettempdir(), "rt-gpu-threadlocal-regression.lock")
    fl = FileLock(iso, thread_local=_GPU_FLOCK.is_thread_local())
    t_acq = threading.Thread(target=fl.acquire)
    t_acq.start()
    t_acq.join()
    t_rel = threading.Thread(target=fl.release)  # DIFFERENT thread than the acquire
    t_rel.start()
    t_rel.join()
    probe = FileLock(iso, thread_local=False)
    freed = True
    try:
        probe.acquire(timeout=1)
        probe.release()
    except Timeout:
        freed = False
    check("lock freed after a cross-thread release (no leak)", freed)

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

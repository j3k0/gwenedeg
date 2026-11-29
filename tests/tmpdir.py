"""The suite's scratch directories on disk, removed even when a run is killed.

The suite writes ~10 GB of logits into a directory under `/var/tmp` (`GWENEDEG_DISK_TMP`, else `/var/tmp`;
tests/README.md, "Free memory"). Python's `TemporaryDirectory` removes it on a normal exit, but a run that
is killed (a timeout's SIGTERM, an OOM, `kill -9`) leaves it behind, and Debian's own `/var/tmp` cleanup
only looks at files older than 30 days: three killed runs left 31 GB behind and filled devbox3's root disk
on 2026-11-29 (FOV-3142).

`mkdtemp()` / `session()` make the suite's big directories here instead of with `tempfile`: each holds a
`.gwenedeg-run` file with the owning pid and its start time (a pid can be reused), and is removed on a
normal exit and on SIGTERM. A later run's `sweep()` (called by every `mkdtemp()`) also removes the
directories of runs whose process is gone, which covers a `kill -9`. A directory without the marker is
another tool's and is never touched.

Self-test: `python3 tests/tmpdir.py`.
"""
import atexit
import os
import shutil
import signal
import sys
import tempfile

OWNER = ".gwenedeg-run"
_MADE = []           # the directories this process made, in creation order
_ARMED = False
_SWEPT = set()       # the directories swept once in this process


def base():
    """the disk directory the suite's big files go to: GWENEDEG_DISK_TMP (deprecated: RUNQ_DISK_TMP), else
    /var/tmp (usually a disk; /tmp is often a tmpfs), else None (tempfile's default)"""
    return (os.environ.get("GWENEDEG_DISK_TMP") or os.environ.get("RUNQ_DISK_TMP")
            or ("/var/tmp" if os.access("/var/tmp", os.W_OK) else None))


def _starttime(pid):
    """the process's start time in clock ticks (Linux), or None: a pid alone can name another process
    after the first one exited"""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return int(f.read().rsplit(b")", 1)[1].split()[19])  # (field 22, after the command name)
    except (OSError, IndexError, ValueError):
        return None


def _owner_alive(d):
    """True / False / None: is the directory's owning process still running? None: no marker (not ours),
    or it cannot be checked (no /proc)"""
    try:
        with open(os.path.join(d, OWNER)) as f:
            pid, start = f.read().split()
        pid = int(pid)
    except (OSError, ValueError):
        return None
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    now = _starttime(pid)
    return now is None or start == "?" or str(now) == start


def sweep(parent=None):
    """remove the suite's directories under `parent` (default: `base()`) whose owning process is gone: a
    killed run's leftovers. Another tool's directory, and a live run's, are left alone. Returns the
    names removed"""
    parent = parent if parent is not None else base()
    if not parent or not os.path.isdir(parent):
        return []
    gone = []
    for name in sorted(os.listdir(parent)):
        d = os.path.join(parent, name)
        if os.path.isdir(d) and _owner_alive(d) is False:
            shutil.rmtree(d, ignore_errors=True)
            gone.append(name)
    return gone


def _cleanup():
    while _MADE:
        shutil.rmtree(_MADE.pop(), ignore_errors=True)


def _on_term(signum, frame):
    # (a killed run's leftovers are the disk filling up: remove ours before dying with the signal's status)
    _cleanup()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _arm():
    global _ARMED
    if _ARMED:
        return
    _ARMED = True
    atexit.register(_cleanup)
    try:  # (main thread only; a pool thread's directory is still removed by atexit and the sweep)
        if signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None):
            signal.signal(signal.SIGTERM, _on_term)
    except (ValueError, OSError):
        pass


def mkdtemp(prefix="gwenedeg-", parent=None):
    """tempfile.mkdtemp under the disk directory of `base()`, marked with this process's pid and removed on
    exit / SIGTERM (and swept by a later run if this one is killed hard). `parent` overrides the directory"""
    if parent is None:
        parent = base()
    if parent not in _SWEPT:
        _SWEPT.add(parent)
        sweep(parent)
    d = tempfile.mkdtemp(prefix=prefix, dir=parent)
    try:
        with open(os.path.join(d, OWNER), "w") as f:
            f.write(f"{os.getpid()} {_starttime(os.getpid()) or '?'}\n")
    except OSError:
        pass
    _MADE.append(d)
    _arm()
    return d


def session(prefix="gwenedeg-", parent=None):
    """`with tmpdir.session("gwenedeg-test-") as tmp:`: a scratch directory like `tempfile.TemporaryDirectory`
    but removed at exit / on SIGTERM too (so a kill cannot leave it behind)"""
    return _Session(mkdtemp(prefix, parent))


class _Session:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
        if self.path in _MADE:
            _MADE.remove(self.path)
        return False


def _self_test():
    """a small check of the sweep and the exit cleanup (no model, no disk-blowing writes)"""
    import subprocess
    fails = []

    def ok(cond, name, detail=""):
        print(f"{'PASS' if cond else 'FAIL'} {name}{'  ' + detail if detail else ''}")
        if not cond:
            fails.append(name)

    parent = tempfile.mkdtemp(prefix="tmpdir-test-")
    live = mkdtemp("live-", parent)
    dead = os.path.join(parent, "dead-00000000-deadbeef")
    os.makedirs(dead)
    open(os.path.join(dead, OWNER), "w").write("999999 1\n")  # (a pid that is not running)
    alien = os.path.join(parent, "other-tool")
    os.makedirs(alien)
    gone = sweep(parent)
    ok(os.path.isdir(live) and not os.path.exists(dead) and os.path.isdir(alien) and
       os.path.basename(dead) in gone, "sweep", f"removed {gone}")
    # (SIGTERM removes the directory and keeps the signal's exit status)
    script = (f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); import tmpdir; "
              f"print(tmpdir.mkdtemp('sig-', {parent!r})); sys.stdout.flush(); import time; time.sleep(30)")
    p = subprocess.Popen([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE)
    made = p.stdout.readline().decode().strip()
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=10)
    ok(rc == -signal.SIGTERM and bool(made) and not os.path.exists(made), "sigterm",
       f"exit {rc}, directory gone: {not os.path.exists(made)}")
    # (and the whole thing still works through a plain exit: atexit removes mkdtemp's, __exit__ the session's)
    script = (f"import sys, os; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); import tmpdir; "
              f"p = tmpdir.mkdtemp('ex-', {parent!r})\n"
              f"with tmpdir.session('sess-', {parent!r}) as s: print(s)\n"
              f"print(os.path.exists(s), p)")
    r = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True)
    lines = r.stdout.decode().split()
    sess, made = (lines[0], lines[2]) if len(lines) > 2 else ("", "")
    ok(r.returncode == 0 and bool(sess) and lines[1] == "False" and not os.path.exists(made), "exit",
       f"session removed at __exit__: {lines[1] == 'False'}; mkdtemp's at exit: {not os.path.exists(made)}")
    shutil.rmtree(parent, ignore_errors=True)
    print(f"\nSummary: {3 - len(fails)} passed, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_self_test())

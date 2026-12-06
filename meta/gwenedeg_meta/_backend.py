"""Exec a backend while holding the cross-supervisor singleton lock.

This is intentionally a tiny wrapper rather than a supervisor-held lock: the open file description and
its flock survive exec and remain held by the inference process even if the meta server itself dies.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
import signal
import sys


def _parent_death_signal(expected_parent: int) -> None:
    if sys.platform != "linux":
        return
    # PR_SET_PDEATHSIG is preserved across an ordinary exec. Checking getppid afterwards closes the
    # small race where the parent died between fork and prctl. Backends still get the normal SIGTERM
    # graceful-shutdown path; the global flock remains the authoritative singleton mechanism.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG = 1
        error = ctypes.get_errno()
        raise OSError(error, f"prctl(PR_SET_PDEATHSIG): {os.strerror(error)}")
    if os.getppid() != expected_parent:
        raise RuntimeError("meta server exited before the backend started")


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--parent-pid", required=True, type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("gwenedeg-meta backend: missing command", file=sys.stderr, flush=True)
        return 64

    try:
        fd = os.open(args.lock, os.O_RDWR | os.O_CREAT, 0o600)
        os.set_inheritable(fd, True)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("gwenedeg-meta backend: another model server holds the singleton lock", file=sys.stderr, flush=True)
            return 73
        _parent_death_signal(args.parent_pid)
        os.execvp(command[0], command)
    except Exception as exc:
        print(f"gwenedeg-meta backend: {exc}", file=sys.stderr, flush=True)
        return 126
    return 0  # unreachable


if __name__ == "__main__":
    raise SystemExit(main())

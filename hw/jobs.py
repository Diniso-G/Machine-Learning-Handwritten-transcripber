from __future__ import annotations
import signal
import os
import subprocess
import sys
import time

from . import config
from .status import read_status, write_status

_proc: subprocess.Popen | None = None

def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True

def is_running() -> bool:
    global _proc
    if _proc is not None:
        if _proc.poll() is  None:
            return True
        _proc = None
        return False
    try:
        return _pid_alive(int(config.PID_FILE.read_text().strip()))
    except Exception:
        return False
    
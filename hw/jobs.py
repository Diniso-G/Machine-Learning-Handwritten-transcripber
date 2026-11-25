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

def start_training(p: dict) -> tuple[bool, str]:
    global _proc
    config.ensure_dirs()
    if is_running():
        return False, "A training job is already running."

    cmd = [sys.executable, "-m", "hw.trainer",
           "--base-model", str(p["base_model"]),
           "--epochs", str(int(p["epochs"])),
           "--batch-size", str(int(p["batch_size"])),
           "--grad-accum", str(int(p.get("grad_accum", 1))),
           "--lr", str(float(p["lr"])),
           "--max-len", str(int(p.get("max_len", config.MAX_LABEL_LEN)))]

    if not p.get("augment", True):
        cmd.append("--no-augment")
    if p.get("quick_test"):
        cmd += ["--max-steps", "5", "--min-samples", "4"]
    log = open(config.TRAIN_LOG, "w", buffering=1, encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    kwargs = {"start_new_session": True} if os.name != "nt" else {}
    write_status(reset=True, state="starting", message="Launching training process...", total_epochs=int(p["epochs"]), history=[])
    _proc = subprocess.Popen(cmd, cwd=str(config.ROOT), stdout=log, stderr=subprocess.STDOUT, env=env, **kwargs)
    config.PID_FILE.write_text(str(_proc.pid))
    return True, "Training started."

def stop_training() -> str:
    global _proc
    if not is_running():
        return "No training job is running."
    try:
        if _proc is not None:
            _proc.terminate()
        else:
            os.kill(int(config.PID_FILE.read_text().strip()), signal.SIGTERM)
    except Exception as e:
        return f"Could not stop the job: {e}"
    write_status(state="stopped", message="Stopped by user.")
    return "Stop requested."

def tail_log(n: int = 40) -> str:
    try:
        text = config.TRAIN_LOG.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    return "\n".join(text.replace("\r", "\n").splitlines()[-n:])

def summarize() -> str:
    s = read_status()
    state = s.get("state", "idle")
    if state in ("training", "starting", "loading", "baseline", "saving") and not is_running():
        if time.time() - s.get("updated_at", 0) > 15:
            state = "error"
            s["error"] = s.get("error") or "Training process exited unexpectedly. See the log below."
    parts = [f"**State:** {state}"]
    if s.get("message") and state not in ("error",):
        parts.append(s["message"])
    if state == "training":
        ms = s.get("max_steps") or 0
        st = s.get("step") or 0 
        pct = int(100 * st / ms) if ms else 0
        parts.append(f"epoch {s.get('epoch', 0)}/{s.get('total_epochs', '?')} - step {st}/{ms} ({pct}%)")
        if s.get("loss") is not None:
            parts.append(f"loss {s['loss']}")
    if s.get("baseline_cer") is not None:
        parts.append(f"**baseline CER:** {s['baseline_cer']:.1%}")
    if s.get("val_cer") is not None:
        parts.append(f"**validation CER:** {s['val_cer']:.1%}")
    if s.get("test_cer") is not None:
        parts.append(f"**test CER:** {s['test_cer']:.1%}")
    if state == "error":
        parts.append(f"!! {s.get('error', 'Unknown error')}")
    return "  \n".join([" - ".join(parts[:2])] + parts[2:]) if len(parts) > 1 else parts[0]

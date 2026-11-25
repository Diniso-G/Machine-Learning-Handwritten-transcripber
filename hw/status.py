from __future__ import annotations
import json
import os
import time
from . import config

def read_status() -> dict:
    try:
        return json.loads(config.STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "idle"}

def write_status(reset: bool = False, **kw) -> None:
    config.ensure_dirs()
    cur = {} if reset else read_status()
    cur.update(kw)
    cur["updated_at"] = time.time()
    tmp = config.STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    os.replace(tmp, config.STATUS_FILE)
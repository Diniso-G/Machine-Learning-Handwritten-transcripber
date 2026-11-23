from __future__ import annotations
import argparse
import inspect
import json
import random
import signal
import sys
import time
import traceback
from datetime import datetime

from . import config
from .dataset import load_labels, split_dataset
from .metrics import cer as cer_fn
from .status import write_status


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fine-tune TrOCR on your handwriting")
    p.add_argument("--base-model", default=config.DEFAULT_BASE_MODEL)
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size",type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=config.MAX_LABEL_LEN)
    p.add_argument("--eval-beams", type=int, default=1, help="beams used for validation (1 = greedy, fast)")
    p.add_argument("--num-beams", type=int, default=4, help="beams saved for default in the model")
    p.add_argument("--no-argment", action="store_true")
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help=">0 = quick smoke test of this many steps")
    p.add_argument("--min-samples", type=int, default=config.MIN_SAMPLES)
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)

def augment(img, rng: random.Random):
    from PIL import Image, ImageEnhance, ImageFilter

    w, h = img.size
    if rng.random() < 0.7:
        img = img.rotate(rng.uniform(-2.0, 2.0), resample=Image.BILINEAR, expand = True, fillcolor=(255, 255, 255))
    if rng.random() < 0.5:
        s = rng.uniform(-0.12, 0.12)
        img = img.transform(img.size, Image.AFFINE, (1, s, -s * img.size[1] / 2, 0, 1, 0), resample=Image.BILINEAR, fillcolor=(255, 255, 255))
    if rng.random() < 0.5:
        nw = max(8, int(img.size[0] * rng.uniform(0.9, 1.1)))
        img = img.resize((nw, img.size[1]), Image.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.3))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    return img

def main(argv=None):
    a = parse_args(argv)
    config.ensure_dirs()
    run_name = a.run_name or datetime().now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.RUNS_DIR / run_name

    def _on_term(signum, frame):
        write_status(status="stopped", message="Stopped by user.")
        sys.exit(0)

    try:
        signal.signal(signal.SIGTERM, _on_term)
    except Exception:
        pass

    write_status(reset=True, state="starting", message="Starting...", run_dir=str(run_dir), started_at=time.time(), epoch=0, total_epochs=a.epochs, step=0, max_steps=0, loss=None, val_cer=None, baseline_cer=None, test_cer=None, history=[], error=None, quick_test=a.max_steps > 0)

    try:
        _run(a, run_dir)
    except SystemExit:
        raise
    except Exception as e:
        traceback.print_exc()
        write_status(state="error", error=f"{type(e).__name__}: {e}", message="Training failed. See the log")
        sys.exit(1)



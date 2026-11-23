from __future__ import annotations
import hashlib
import random
import re
import uuid

import numpy as np
import pandas as pd
from PIL import Image

from . import config

COLUMNS = ["file_name", "text", "page"]

def _sanitize(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_")
    return name or "page"

def load_labels(only_existing: bool = True) -> pd.DataFrame:
    if not config.LABELS_CSV.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(config.LABELS_CSV, dtype=str, keep_default_na=False)
    if "file_name" not in df or "text" not in df:
        raise ValueError("labels.csv must have the columns: file_name,text")
    if "page" not in df:
        df["page"] = df["file_name"].map(lambda f: re.sub(r"(_L\d+_P\d+)?\.[A_Za-z]+$", "", f))
    df = df[COLUMNS]
    df = df[df["text"].str.strip() != ""]
    if only_existing:
        df = df[df["file_name"].map(lambda f: (config.IMAGES_DIR / f).exists())]
    return df.reset_index(drop=True)

def add_samples(rows: list[dict]) -> int:
    config.ensure_dirs()
    existing = load_labels(only_existing=False)
    used = set(existing["page"])
    page_map: dict[str, str] = {}
    new = []
    for r in rows:
        text = " ".join(str(r["text"]).split())
        if not text:
            continue
        key = r["page"]
        if key not in page_map:
            name = _sanitize(key)
            if name in used or name in page_map.values():
                name = f"{name}_{uuid.uuid4().hex[:4]}"
            page_map[key] = name
        fname = f"{page_map[key]}_L{int(r['line']):03d}_P{int(r['part'])}.png"
        Image.fromarray(np.asarray(r["image"], dtype=np.uint8)).save(config.IMAGES_DIR / fname)
        new.append({"file_name": fname, "text": text, "page": page_map[key]})
    if new:
        out = pd.concat([existing, pd.DataFrame(new)], ignore_index=True)
        out.to_csv(config.LABELS_CSV, index=False)
    return len(new)

def split_dataset(df: pd.DataFrame, seed: int = 42):
    if df.empty:
        return df, df, df
    pages = sorted(df["page"].unique())
    bucket = df["page"].map(lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 10)
    train, val, test = df[bucket >= 2], df[bucket == 1], df[bucket == 0]
    if len(train) and len(val) and len(test):
        return train, val, test

    if len(pages) >= 3:
        rng = random.Random(seed)
        shuffled = pages[:]
        rng.shuffle(shuffled)
        n = max(1, round(0.1 * len(pages)))
        test_p, val_p = set(shuffled[:n]), set(shuffled[n:2 * n])
        is_test, is_val = df["page"].isin(test_p), df["page"].isin(val_p)
        return df[~is_test & ~is_val], df[is_val], df[is_test]

    shuf = df.sample(frac=1, random_state=seed)
    n = len(shuf)
    n_val = max(1, round(0.1 * n))
    n_test = max(1, round(0.1 * n)) if n >= 20 else 0
    return shuf.iloc[n_val + n_test:], shuf.iloc[:n_val], shuf.iloc[n_val:n_val + n_test]

def stats() -> dict:
    df = load_labels()
    tr, va, te = split_dataset(df)
    return {"lines": len(df), "pages": df["page"].nunique() if len(df) else 0, "train": len(tr), "val": len(va), "test": len(te), "chars": int(df["text"].str.len().sum()) if len(df) else 0}

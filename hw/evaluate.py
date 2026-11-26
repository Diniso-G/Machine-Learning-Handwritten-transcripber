from __future__ import annotations
import numpy as np
from PIL import Image

from . import config
from .dataset import load_labels, split_dataset
from .metrics import cer, wer
from .model import recognize

def get_split(name: str):
    df = load_labels()
    train, val, test = split_dataset(df)
    return {"test": test, "val": val, "train": train}[name]

def evaluate_models(model_refs: list[str], labels: dict[str, str], split: str = "test", num_beams: int = 4, progress=None):
    sub = get_split(split)
    if sub.empty:
        raise ValueError(f"The '{split}' split is empty. Add more labeled pages (test need ~10 pages / 20+ lines).")
    images = [np.array(Image.open(config.IMAGES_DIR / f).convert("L")) for f in sub["file_name"]]
    refs = list(sub["text"])
    rows, samples = [], []
    for k, ref in enumerate(model_refs):
        preds = recognize(images, ref, num_beams=num_beams)
        rows.append({"model": labels.get(ref, ref), "lines": len(refs), "CER": f"{cer(preds, refs):.1%}", "WER": f"{wer(preds, refs):.1%}"})
        errs = sorted(range(len(refs)), key=lambda i: -abs(len(preds[i]) - len(refs[i])) - sum(a != b for a, b in zip(preds[i], refs[i])))[:8]

        for i in errs:
            samples.append({"model": labels.get(ref, ref), "truth": refs[i], "prediction": preds[i]})
        if progress:
            progress((k + 1) / len(model_refs))
    return rows, samples

 
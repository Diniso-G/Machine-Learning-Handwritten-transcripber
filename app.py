from __future__ import annotations
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from hw import config, dataset, export, jobs
from hw.preprocess import prepare_page
from hw.segment import draw_boxes, segment_lines
from hw.status import read_status

config.ensure_dirs()


def _models():
    from hw.model import list_models
    return list_models()

def _model_update():
    ch = _models()
    return gr.update(choices=ch, value=ch[0][1])

def _need_model(ref):
    if not ref:
        raise gr.Error("Pick a model first.")

def do_convert(image, model_ref, lined, deskew, max_aspect, beams, progress=gr.Progress()):
    from hw.model import recognize
    if image is None:
        raise gr.Error("Upload a photo or scan of your handwritten page first.")
    _need_model(model_ref)
    progress(0.05, desc="Cleaning up the page...")
    prep = prepare_page(image, deskew=deskew)
    lines = segment_lines(prep, lined_paper=lined, max_aspect=max_aspect)
    if not lines:
        raise gr.Error("No text lines detected. Try a sharper, better-lit photo, or toggle 'ruled paper'.")
    progress(0.2, desc=f"Reading {len(lines)} line(s)... (first run downloads the model)")
    texts = recognize([l.image for l in lines], model_ref, num_beams=int(beams), progress=lambda f: progress(0.2 + 0.8 * f, desc="Reading lines..."))
    text = export.paragraphs_to_text(export.assemble_paragraphs(lines, texts))
    info = f"Detected **{len(lines)}** line piece(s); page rotated by {prep.angle:.1f}°. Fix any mistakes below, then create the file."
    return draw_boxes(prep, lines), text, info

def make_files(text, merge):
    if not text or not text.strip():
        raise gr.Error("There is no text tp export yet.")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = export.write_docx(text, config.OUTPUT_DIR / f"handwriting_{stamp}.docx", merge_lines=merge)
    t = export.write_txt(text, config.OUTPUT_DIR / f"handwriting_{stamp}.txt") 
    return [str(d), str(t)]

def dataset_md():
    s = dataset.stats()
    if s["lines"] == 0:
        return "**Dataset is empty.** Add pages below. Aim for 300+ lines for a clear improvement."
    verdict = ("[crrt] good size to start training" if s["lines"] >= 300 else
               "ok for a first test run; more lines will help" if s["lines"] >= 100 else
               "very small; fine for a smoke test, add more for real gains")
    return (f"**{s['lines']} labeled lines** from **{s['pages']} page(s)** -- "
            f"train {s['train']} - validation {s['val']} - test {s['test']}   \n{verdict}")


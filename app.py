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
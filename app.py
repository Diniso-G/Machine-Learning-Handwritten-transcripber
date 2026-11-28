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

def collect_detect(files, prelabel, model_ref, lined, deskew, max_aspect, progress=gr.Progress()):
    if not files:
        raise gr.Error("Upload one or more page photos first.")
    items, gallery, rows = [], [], []
    for k, f in enumerate(files):
        path = f if isinstance(f, str) else getattr(f, "name", str(f))
        page = Path(path).stem
        progress(k / len(files), desc=f"Processing {Path(path).name}...")
        prep = prepare_page(path, deskew=deskew)
        for ln in segment_lines(prep, lined_paper=lined, max_aspect=max_aspect):
            items.append({"page": page, "line": ln.line_id, "part": ln.part, "image": ln.image})
    if not items:
        raise gr.Error("No lines detected in the uploaded pages.")
    texts = [""] * len(items)
    if prelabel:
        from hw.model import recognize
        _need_model(model_ref)
        progress(0.5, desc="Pre-labeling with the model (you correct, not type)...")
        texts = recognize([it["image"] for it in items], model_ref, num_beams=2)
    for n, (it, t) in enumerate(zip(items, texts)):
        gallery.append((it["image"], f"#{n + 1}  {it['page']} - line {it['line']}.{it['part']}"))
        rows.append((it["page"], it["line"], it["part"], t))
    df = pd.DataFrame(rows, columns=["page", "line", "part", "text"])
    return gallery, df, items, f"Found **{len(items)}** lines. Correct the **text** column so it matches your handwriting exactly, then save."

def collect_save(df, items):
    if df is None or not items:
        raise gr.Error("Nothing to save. Detect lines first.")
    lookup = {(it["page"], int(it["line"]), int(it["part"])) : it for it in items}
    rows = []
    for _, r in pd.DataFrame(df).iterrows():
        key = (str(r["page"]), int(r["line"]), int(r["part"]))
        text = str(r["text"]).strip()
        if key in lookup and text:
            rows.append({**lookup[key], "text": text})
    if not rows:
        raise gr.Error("All text cells are empty. Type or correct the transcriptions first.")
    n = dataset.add_samples(rows)
    return f"[crrt] Saved **{n}** lines to the dataset (rows with empty text were skipped).", dataset_md()

def device_md():
    from hw.model import device_info
    return f"**Device:** {device_info()}"

def start_training(base_model, epochs, batch, lr, accum, augment, quick):
    s = dataset.stats()
    need = 4 if quick else config.MIN_SAMPLES
    if s["lines"] < need:
        raise gr.Error(f"Only {s['lines']} labeled lines; need at least {need}. Add more in 'Collect data'.")
    ok, msg = jobs.start_training(dict(base_model=base_model, epochs=epochs, batch_size=batch, lr=float(lr), grad_accum=accum, augment=augment, quick_test=quick))
    if not ok:
        gr.Warning(msg)
    return refresh_training()

def stop_training():
    gr.Info(jobs.stop_training())
    return refresh_training()

def refresh_training():
    s = read_status()
    hist = pd.DataFrame(s.get("history", []), columns=["epochs", "val_cer", "loss"])
    return jobs.summarize(), hist, jobs.tail_log(30)

def run_eval(model_refs, split, beams, progress=gr.Progress()):
    from hw.evaluate import evaluate_models
    if not model_refs:
        raise gr.Error("Select at least one model.")
    labels = {ref: lab for lab, ref in _models()}
    try:
        rows, samples = evaluate_models(model_refs, labels, split, int(beams), progress=lambda f: progress(f, desc="Evaluating..."))
    except ValueError as e:
        raise gr.Error(str(e))
    return pd.DataFrame(rows), pd.DataFrame(samples)

def build_ui():
    choices = _models()
    default_model = choices[0][1]

    with gr.Blocks(title="Handwriting -> Document") as demo:
        gr.Markdown("# Handwriting -> Document\nConvert handwritten pages to Word files, and fine-tune the model on **your** handwriting.")
        with gr.Tabs():
            with gr.Tab("1 - Convert"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img = gr.Image(label="Photo / scan of the page", type="numpy", scources=["upload", "webcam"])
                        model_dd = gr.Dropdown(choices=choices, value=default_model, label="Model")
                        refresh_models = gr.Button("Refresh model list", size="sm")
                        with gr.Accordion("Page options", open=False):
                            lined = gr.Checkbox(False, label="Ruled / lined papar (erase the printed rules)")
                            deskew = gr.Checkbox(True, label="Straighten tilted pages")
                            aspect = gr.Slider(6, 30, value=15, step=1, label="Split lines longer than (width / height)")
                            beams = gr.Slider(1, 8, value=4, step=1, label="Beam search width (higher = slower, slightly better)")
                        go = gr.Button("Convert", variant="primary")
                    with gr.Column(scale=1):
                        preview = gr.Image(label="Detected lines", interactive=False)
                        info = gr.Markdown()
                text = gr.Textbox(label="Recognised text (edit freely; blank line = new paragraph)", lines=14, interactive=True)
                with gr.Row():
                    merge = gr.Checkbox(False, label="Merge lines inside a paragraph into flowing text")
                    mk = gr.Button("Create .docx / .txt", variant="primary")
                files_out = gr.File(label="Download", file_count="multiple")
                go.click(do_convert, [img, model_dd, lined, deskew, aspect, beams], [preview, text, info])
                mk.click(make_files, [text, merge], files_out)
                refresh_models.click(_model_update, None, model_dd)

            with gr.Tab("2 - Collect data"):
                gr.Markdown("Upload photos of pages you wrote. The app cuts them into lines, "
                            "(Optionally) drafts the text with the current model, and **you correct it**. "
                            "Correcting is much faster than typing from scratch.") 
                ds_md = gr.Markdown(dataset_md())
                with gr.Row():
                    with gr.Column(scale=1):
                        up = gr.File(label="Page images", file_count="multiple", file_types=["images"], type="filepath")
                        pre = gr.Checkbox(True, label="Pre-label with the model (then correct)")
                        model_c = gr.Dropdown(choices=choices, value=default_model, label="Model used for pre-labeling")
                        with gr.Accordion("Page options", open=False):
                            lined_c = gr.Checkbox(False, label="Ruled / lined paper")
                            deskew_c = gr.Checkbox(True, label="Straighten tilted pages")
                            aspect_c = gr.Slider(6, 30, value=15, step=1, label="Split lines longer than (width / height)")
                        det = gr.Button("Detect lines", variant="primary")
                        cmsg = gr.Markdown()
                    with gr.Column(scale=2):
                        gal = gr.Gallery(label="Detected line images (same order as the table)", columns=3, height=360)
                tbl = gr.Dataframe(headers=["page", "line", "part", "text"], datatype=["str", "number", "number", "str"], interactive=True, wrap=True, label="Transcriptions: edit the 'text' column")
                items_state = gr.State([])
                save = gr.Button("Save to dataset", variant="primary")
                smsg = gr.Markdown()
                det.click(collect_detect, [up, pre, model_c, lined_c, deskew_c, aspect_c], [gal, tbl, items_state, cmsg])
                save.click(collect_save, [tbl, items_state], [smsg, ds_md])

            with gr.Tab("3 - Train"):
                gr.Markdown(device_md())
                ds_md2 = gr.Markdown(dataset_md())
                with gr.Row():
                    base = gr.Dropdown(choices=[(k, v) for k, v in config.BASE_MODELS.items()], value=config.DEFAULT_BASE_MODEL, label="Start from")
                    epochs = gr.Slider(1, 40, value=10, step= 1, label="Epochs")
                    batch = gr.Slider(1, 32, value=4, step= 1, label="Batch size (lower if you run out of GPU memory)")
                with gr.Row():
                    lr = gr.Dropdown(["5e-6", "1e-5", "2e-5", "5e-5"], value="2e-5", label="Learning rate")
                    accum = gr.Slider(1, 8, value=1, step=1, label="Graient accumulation")
                    aug = gr.Checkbox(True, label="Data augmentation")
                    quick = gr.Checkbox(False, label="Quick test (5 steps) to check everything works")
                with gr.Row():
                    start = gr.Button("Start training", varinat="primary")
                    stop = gr.Button("Stop")
                    manual = gr.Button("Refresh")
                status_md = gr.Markdown(jobs.summarize())
                hist = gr.Dataframe(headers=["epochs", "val_cer", "loss"], label="Validation CER after each epoch (lower is better)", interactive=False)
                logbox = gr.Textbox(label="Training log", lines=12, max_lines=12, interactive=False)
                outs = [status_md, hist, logbox]
                start.click(start_training, [base, epochs, batch, lr, accum, aug, quick], outs)
                stop.click(stop_training, None, outs)
                manual.click(refresh_training, None, outs)
                timer = gr.Timer(3.0)
                timer.tick(refresh_training, None, outs)
                gr.Markdown("When training finishes, the new model appears in the model lists (press **Refresh model list** on the Convert tab).")

            with gr.Tab("4 - Evaluate"):
                gr.Markdown("Compare the pretrained model with your fine-tuned ones on lines they have **not** trained on."
                            "CER = character error rate (lower is better).")
                ev_models = gr.CheckboxGroup(choices=choices, value=[c[1] for c in choices[:2]], label="Models to compare")
                with gr.Row():
                    ev_split = gr.Radio(["test", "val"], value="test", label="Lines to test on")
                    ev_beams = gr.Slider(1, 8, value=4, step=1, label="Beam width")
                ev_btn = gr.Button("Run evaluation", variant="primary")
                ev_tbl = gr.Dataframe(label="Results", interactive=False)
                ev_samples = gr.Dataframe(label="Largest mistakes", interactive=False, wrap=True)
                ev_btn.click(run_eval, [ev_models, ev_split, ev_beams], [ev_tbl, ev_samples])
                ev_refresh = gr.Button("Refresh model list", size="sm")
                ev_refresh.click(lambda: gr.upgrade(choices=_models()), None, ev_models)

        demo.load(lambda: (dataset_md(), dataset_md()), None, [ds_md, ds_md2])
    return demo

if __name__ == "__main__":
    build_ui().launch()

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

def _run(a, run_dir):
    df = load_labels()
    if len(df) < a.min_samples:
        raise RuntimeError(f"Only {len(df)} labeled lines found; need at least {a.min_samples}."
                           f"Add more in the 'Collect data' tab (aim for 300+).")
    train_df, val_df, test_df = split_dataset(df, a.seed)
    print(f"Lines: {len(df)} total | train {len(train_df)} | val {len(val_df)} | test {len(test_df)}", flush=True)
    if len(val_df) == 0:
        raise RuntimeError("Validation split is empty; add more labeled lines.")

    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, TrOCRProcessor, VisionEncoderDecoderModel, default_data_collator, set_seed)

    set_seed(a.seed)

    write_status(state="loading", message=f"Loading {a.base_model} (first run downloads it)...")
    processor = TrOCRProcessor.from_pretrained(a.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(a.base_model)
    tok = processor.tokenizer

    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = tok.eos_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    gc = model.generation_config
    gc.decoder_start_token_id = model.config.decoder_start_token_id
    gc.pad_token_id = model.config.pad_token_id
    gc.eos_token_id = model.config.eos_token_id
    gc.max_length = a.max_len
    gc.num_beams = a.num_beams
    gc.early_stopping = a.num_beams > 1
    if a.num_beams == 1:
        gc.length_penalty = 1.0

    too_long = [t for t in df["text"] if len(tok(t).input_ids) > a.max_len]
    if too_long:
        print(f"WARNING: {len(too_long)} labels exceed {a.max_len} tokens and will be truncated "
              f"(split those lines into shorter pieces).", flush=True)


    class LineDataset(Dataset):
        def __init__(self, frame, train):
            self.frame = frame.reset_index(drop=True)
            self.train = train and not a.no_augment
            self.rng = random.Random(a.seed)

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, i):
            row = self.frame.iloc[i]
            img = Image.open(config.IMAGES_DIR / row.file_name).convert("RGB")
            if self.train:
                img = augment(img, self.rng)
            pixel_values = processor(images=img, return_tensors="pt").pixel_values.squeeze(0)
            ids = tok(row.text, padding="max_length", max_length=a.max_len, truncation=True).input_ids
            labels = [t if t != tok.pad_token_id else -100 for t in ids]
            return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

    train_ds, val_ds = LineDataset(train_df, True), LineDataset(val_df, False)

    def compute_metrics(pred):
        pid, lid = pred.predictions, pred.label_ids
        if isinstance(pid, tuple):
            pid = pid[0]
        pid = np.where(pid < 0, tok.pad_token_id, pid)
        lid = np.where(lid == -100, tok.pad_token_id, lid)
        return {"cer": cer_fn(tok.batch_decode(pid, skip_special_tokens=True), tok.batch_decode(lid, skip_special_tokens=True))}

    class StatusCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            write_status(state="training", max_steps=int(state.max_steps), message="Training...")

        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                write_status(step=int(state.global_step), max_steps=int(state.max_steps), epoch=round(float(state.epoch or 0), 2), loss=round(float(logs["loss"]), 4))

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if metrics and "eval_cer" in metrics:
                st = json.loads(config.STATUS_FILE.read_text())
                hist = st.get("history", [])
                hist.append({"epoch": round(float(state.epoch or 0), 2), "val_cer": round(float(metrics["eval_cer"]), 4), "loss": st.get("loss")})
                write_status(val_cer=float(metrics["eval_cer"]), history=hist)
        

    quick = a.max_steps > 0  
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    use_cuda = torch.cuda.is_available()
    kw = dict(
        output_dir=str(run_dir / "checkpoints"),
        predict_with_generate=True,
        generation_max_length=a.max_len,
        generation_num_beams=a.eval_beams,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=max(1, a.batch_size * 2),
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps if quick else -1,
        weight_decay=0.01,
        warmup_ratio=0.05,
        fp16=use_cuda,
        logging_steps=a.logging_steps,
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        dataloader_num_workers=2 if sys.platform == "linux" else 0,
        seed=a.seed,
    )
    if quick:
        kw.update({eval_key: "no", "save_strategy": "no"})
    else:
        kw.update({eval_key: "epoch", "save_strategy": "epoch", "load_best_model_at_end": True, "metric_for_best_model": "cer", "greater_is_better": False, "save_total_limit": 2})

    dropped = [k for k in kw if k not in params]
    if dropped:
        print(f"Note: this transformers version has no TrainingArguments option(s) {dropped}; skipping them.", flush=True)
    kw = {k: v for k, v in kw.items() if k in params}

    trainer = Seq2SeqTrainer(model=model, args=Seq2SeqTrainingArguments(**kw), train_dataset=train_ds, eval_dataset=val_ds, compute_metrics=compute_metrics, data_collator=default_data_collator, callbacks=[StatusCallback()])

    baseline = None
    if not a.skip_baseline and not quick:
        write_status(state="baseline", message="Measuring accuracy of yje pretrained model on your validation lines...")
        baseline = float(trainer.evaluate()["eval_cer"])
        write_status(baseline_cer=baseline)
        print(f"Baseline validation CER: {baseline:.4f}", flush=True)

    trainer.train()

    write_status(state="saving", message="Saving the best mode...")
    best_dir = run_dir / "best"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))

    final_val = float(trainer.evaluate()["eval_cer"])
    test_cer = None
    if len(test_df) > 0:
        test_ds = LineDataset(test_df, False)
        test_cer = float(trainer.predict(test_ds, metric_key_prefix="test").metrics["test_cer"])
    report = {"base_model": a.base_model, "lines": len(df), "train": len(train_df), "val": len(val_df), "test": len(test_df), "baseline_val": baseline, "final_val_cer": final_val, "test_cer": test_cer, "args": vars(a)}
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_status(state="done", val_cer=final_val, test_cer=test_cer, baseline_cer=baseline, message=f"Done. Model saved to {best_dir}")
    print(f"Done. Saved to {best_dir} (val CER {final_val:.4f}, test CER {test_cer})", flush=True)

if __name__ == "__main__":
    main()
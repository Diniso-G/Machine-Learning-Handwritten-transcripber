# Handwriting -> Document

Convert photos of your handwritten pages into Word files, and **fine-tune the recognition model on your own handwriting** from a point-and-click UI.

```
photo -> clean up and straighten -> cut into lines -> TrOCR reads each line -> you review -> .docx

Or Collect data -> Train -> your fine-tuned -> TrOCR reads each line -> your review -> .docx
```

## 1. Install

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python run.py check
```

`python run.py check` tests the imports, page processing, Word export, and downloads the small TrOCR model to run one real inference. Run it before you spend time collecting data.

> **GPU:** converting pages works on a GPU. **Training needs a GPU** to be practical
> (a free Colab T4 is enough). With no GPU, use Colab (section 5).

## 2. Start the app

```bash
python run.py   # opens on http://127.0.0.1:7860
```

## 3. The workflow (follow the tabs left to right)

**- Convert** - upload a page photo, press *Convert*, fix any mistakes in the text box, press *Create .docx / .txt*. Works immediately with the pretrained model.

**- Collect data** - this is what makes fine-tuning work. 
1. Write (or use) pages in your normal handwriting. Vary the content: names, numbers, punctuation, different topics.
2. Upload the photos, press *Detect lines*. With *Pre-label* on, the model drafts the text for you.
3. **Correct the `text` column so it matches exactly what you wrote** (including punctuation and capitals). Clear a cell or delete a row to skip a bad line.
4. *Save to dataset*. Repeat until you have ~300+ lines (1,000+ is better).

**- Train** - pick the base model, leave the defaults, press **Start training**.
Tick *Quick test* first if you want to confirm everything works in about a minute.
Progress, loss, and validation CER update live. Training runs in a separate process, so the UI stays usable.

**- Evaluate** -compare the pretrained model against your fine-tuned one on held-out lines.
CER (character error rate) is the number to watch; lower is better. The *test* split is only trustworthy once you have roughly 10+ pages (see "How the split works").

Your new model shows up in the model dropdowns (press **Refresh model list**) and is selected by default.

## 4. Command lines (optional)
```bash
python run.py train --epochs 10 --batch_size 4 --lr 2e-5
python run.py train --base-model microsoft/trocr-small-handwritten -epochs 15
python run.py train --max-steps 5 --min-samples 4
```

## 5. Using Google Colab (free GPU)
Open `colab_start.ipynb` in Colab (Runtime -> change runtime type -> GPU), upload this project folder as a zip, and run the cells. It mounts Google Drive so your `data/` and `models/` survive when the Colab session ends, then starts the app with a public link.

## Project layout

```
run.py                  entry point (app / train / check)
app.py                  the Gradio UI 
hw/preprocess.py        illumination fix, deskew, binarise
hw/segment.py           page -> ordered line crops (handles ruled paper, long lines)
hw/model.py             load models, run recognition
hw/trainer.py           the fine-tuning script (also runnable on its own)
hw/jobs.py              starts/stops training as a background process
hw/dataset.py           data/images + data/labels.csv, train/val/test split
hw/evaluate.py          CER / WER comparison
hw/export.py            text -> .docx / .txt
tests/                  tests for everything that doesn't need a GPU 
data/                   your labeled lines (images/ + labels.csv)
models/runs/<time>/     each training run: best/ (the model) + report.json
logs/                   training log + status
```

### Bring your own labels

`data/labels.csv` has three columns, one rows per line image in `data/images/`:

```
file_name,text,page
my_page1_L000_P0.png, "Dear diary, today I went walking",my_page1
```

You can drop in your own cropped line images + CSV; keep the `page` column filled so lines from one page stay in the same split.

## How the split works

Lines are split **by page** (~80% train / 10% validation / 10% test) so the model never sees a neighbouring line of a test page during training. Assignment is a stable hash of the page name, so adding new pages doesn't shuffle old ones. With fewer than ~10 pages the hash can leave a split empty; then the app falls back to a seeded page shuffle (>= 3 pages) or a line-level split (< 3 pages).
Those small-data scores are only a rough guide.

## Tips for better results

- **Lighting and flatness matter as much as the model.** Photograph the page straight on, evenly lit, no shadows across the text.
- **Keep lines moderate.** TrOCR squeezes each crop to a square, so very long lines lose detail. The app auto-splits lines wider than the *"Split lines longer than"* ratio at word gaps; lower the slider if long lines read badly.
- **Ruled paper:** tick *Ruled / lined paper* so printed rules are erased before reading.
- **Quality over quantity:** a wrong label hurts more than a missing line. Skip lines you're unsure of.
- **Watch validation CER, not just loss.** If validation CER stops improving while training loss keeps dropping, you're overfitting: add more data or use fewer epochs.
- **Out of GPU memory?** Lower the batch size, raise gradient accumulation, or start from the small model.
- **Learning rate:** if results get worse or erratic, try `1e-5` or `5e-6`.
- **Non-English handwriting:** the pretrained TrOCR handwriting models are English-oriented; other scripts need a different base model (pass any compatible TrOCR checkpoint with `--base-model`).

## Troubleshooting

| Problem | Fix |
| --- | --- |
|`No text lines detected` | Better light, sharper photo; toggle *Ruled paper*; crop away table/desk edges |
| Lines merged or cut in half | Re-take the photo flatter; adjust *Split lines longer than*; leave a bit more space between lines |
| `TypeError: ... evaluation_strategy` or similar | Library version mismatch; `pip install -U transformers accelerate` (the code handles both names, but upgrade if another argument changed) |
| CUDA out of memory | Batch size 2, gradient accumulation 4, or the small model |
| Training says "need at least N labeled lines" | Save more lines in *Collect data* (Quick test needs only 4) |
| Training log shows a Python error | The Train tab shows the tail of `logs/train.log`; the full log is in that file |
| Stop button doesn't stop (Windows) | Close the terminal running the app; Windows can't signal the child process gracefully |

## Run the tests

```bash
python tests/test_pipeline.py       #or pip install pytest && pytest -q
```

# Author
Diniso Gwabeni
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from hw import config, dataset, export
from hw.metrics import cer, edit_distance, wer
from hw.preprocess import prepare_page
from hw.segment import segment_lines
from tests.synth import LINES, make_page

def _isolate(tmp):
    tmp = Path(tmp)
    config.DATA_DIR = tmp / "data"
    config.IMAGES_DIR = config.DATA_DIR / "images"
    config.LABELS_CSV = config.DATA_DIR / "labels.csv"
    config.OUTPUT_DIR = tmp / "outputs"
    config.RUNS_DIR = tmp / "runs"
    config.LOGS_DIR = tmp / "logs"
    config.STATUS_FILE = config.LOGS_DIR / "status.json"
    config.ensure_dirs()

def test_metrics():
    assert edit_distance("kitten", "sitting") == 3
    assert cer(["abc"], ["abc"]) == 0
    assert abs(cer(["abd"], ["abc"]) - 1 / 3) < 1e-9
    assert wer(["a b c"], ["a x c"]) == 1 / 3

def test_segmentation_variants():
    for ruled in (False, True):
        for angle in (0.0, 2.5, -3.0):
            page = make_page(ruled=ruled, angle=angle)
            prep = prepare_page(page)
            lines = segment_lines(prep, lined_paper=ruled)
            ids = sorted({l.line_id for l in lines})
            assert ids == list(range(len(LINES))), (ruled, angle, ids)
            assert abs(prep.angle + angle) < 0.6, (angle, prep.angle)

def test_long_lines_are_split():
    page = make_page(lines=["this is a really long line of text that should be cut into pieces " * 1], W=2400)
    lines = segment_lines(prepare_page(page), max_aspect=8)
    assert len(lines) >= 2 and all(l.line_id == 0 for l in lines)
    assert [l.part for l in lines] == list(range(len(lines)))

def test_paragraphs_and_docx():
    page = make_page(lines=LINES[:3] + LINES[3:], pitch=170)
    lines = segment_lines(prepare_page(page))
    texts = [f"line {l.line_id}" for l in lines]
    paras = export.assemble_paragraphs(lines, texts)
    assert sum(len(p) for p in paras) == len(LINES)
    text = export.paragraphs_to_text(paras)
    with tempfile.TemporaryDirectory() as d:
        out = export.write_docx(text + "\n\nA second paragraph.", Path(d) / "x.docx", merge_lines=True)
        from docx import Document
        doc = Document(str(out))
        assert any("second paragraph" in p.text for p in doc.paragraphs)

def test_dataset_roundtrip_and_split():
    with tempfile.TemporaryDirectory() as tmp:
        _isolate(tmp)
        rows = []
        for pg in range(12):
            for ln in range(5):
                rows.append({"page": f"page{pg}", "line": ln, "part": 0, "text": f"text {pg} {ln}, with comma", "image": np.full((40, 200), 255, np.uint8)})
        assert dataset.add_samples(rows) == 60
        df = dataset.load_labels()
        assert len(df) == 60 and "with comma" in df.text[0]
        tr, va, te = dataset.split_dataset(df)
        assert len(tr) + len(va) + len(te) == 60 and len(tr) and len(va) and len(te)
        assert not (set(tr.page) & set(va.page)) and not (set(tr.page) & set(te.page)) and not (set(va.page) & set(te.page))
        assert dataset.add_samples(rows[:2]) == 2
        assert len(dataset.load_labels()) == 62

def test_split_with_tiny_data():
    with tempfile.TemporaryDirectory() as tmp:
        _isolate(tmp)
        rows = [{"page": "only", "line": i, "part": 0, "text": f"t{i}", "image": np.zeros((20, 80), np.uint8)} for i in range(15)]
        dataset.add_samples(rows)
        tr, va, te = dataset.split_dataset(dataset.load_labels())
        assert len(tr) > 0 and len(va) > 0 and len(tr) + len(va) + len(te) == 15

def test_labels_keep_NA_text():
    with tempfile.TemporaryDirectory() as tmp:
        _isolate(tmp)
        dataset.add_samples([{"page": "p", "line": 0, "part": 0, "text": "NA", "image": np.zeros((20, 80), np.uint8)}])
        assert dataset.load_labels().text[0] == "NA" 

def test_status_and_jobs_summary():
    with tempfile.TemporaryDirectory() as tmp:
        _isolate(tmp)
        from hw import jobs
        from hw.status import write_status
        write_status(reset=True, state="done", val_cer=0.123, baseline_cer=0.4, message="ok")
        s = jobs.summarize()
        assert "12.3%" in s and "40.0%" in s

def test_ui_functions_with_fake_model(monkeypatch=None):
    with tempfile.TemporaryDirectory() as tmp:
        _isolate(tmp)
        import hw.model as hm
        orig = hm.recognize
        hm.recognize = lambda images, ref, **kw: [f"fake {i}" for i in range(len(images))]
        try:
            import app
            app.config = config
            page_path = Path(tmp) / "mypage.png"
            import cv2
            cv2.imwrite(str(page_path), make_page(ruled=True))
            gal, df, items, msg = app.collect_detect([str(page_path)], True, "x", True, True, 15)
            assert len(gal) == len(items) == len(df) == len(LINES)
            df.loc[0, "text"] = ""
            df = df.drop(index=1)
            saved_msg, _ = app.collect_save(df, items)
            assert "Saved **4**" in saved_msg, saved_msg
            prev, text, info = app.do_convert(make_page(), "x", False, True, 15, 1)
            assert text.count("fake") == len(LINES)
            files = app.make_files(text, False)
            assert all(Path(f).exists() for f in files)
        finally:
            hm.recognize = orig

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} passed")
from __future__ import annotations
import argparse
import sys
import tempfile
from pathlib import Path

def _ok(msg):
    print(f"  [ok]   {msg}", flush=True)

def _fail(msg):
    print(f"  [FAIL] {msg}", flush=True)

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="microsoft/trocr-small-handwritten", help="model to download for the check (small = quick)")
    p.add_argument("--skip-model", action="store_true", help="only check imports and image processing")
    a = p.parse_args(argv)
    failures = 0

    print("1) Python packages")
    for mod in ("torch", "transformers", "accelerate", "cv2", "docx", "gradio", "pandas", "PIL"):
        try:
            m = __import__(mod)
            _ok(f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            _fail(f"{mod}: {e}")
            failures += 1

    print("2) Device")
    from .model import device_info
    print("  ", device_info())

    print("3) Page processing + Word export")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from tests.synth import make_page
        from .preprocess import prepare_page
        from .segment import segment_lines
        from .export import write_docx
        page = make_page(ruled=True, angle=2.0)
        lines = segment_lines(prepare_page(page), lined_paper=True)
        assert len(lines) >= 4, f"only {len(lines)} lines found on the synthetic page"
        with tempfile.TemporaryDirectory() as d:
            out = write_docx("hello\nworld\n\nsecond paragraph", Path(d) / "t.docx")
            assert out.exists()
        _ok(f"found {len(lines)} lines on a synthetic page and wrote a .docx")

    except Exception as e:
        _fail(str(e))
        failures += 1

    if not a.skip_model:
        print(f"4) Model download + inference ({a.model})")
        try:
            from .model import recognize
            texts = recognize([l.image for l in lines[:2]], a.model, num_beams=1)
            _ok(f"model ran; sample output: {texts[:2]}  (synthetic font, so odd text is normal)")
        except Exception as e:
            _fail(f"{type(e).__name__}: {e}")
            failures += 1


    print("\nAll good." if not failures else f"\n{failures} problem(s) found. Fix them, then re-run `python run.py check`.")
    sys.exit(1 if failures else 0)

if __name__ == "__main__":
    main()
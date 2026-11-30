import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

try:
    import torch
    import transformers
    HAVE_ML = True
except Exception:
    HAVE_ML = False

def test_train_end_to_end():
    if not HAVE_ML:
        print("SKIP (torch/transformers not installed)")
        return

    from hw import config, dataset
    from tests.test_pipeline import _isolate
    from tests.tiny_trocr import build

    with tempfile.TemporaryDirectory as tmp:
        _isolate(tmp)
        model_dir = build(Path(tmp) / "tiny")

        rng = np.random.default_rng(0)
        rows = []
        for pg in range(8):
            for ln in range(4):
                img = np.full((64, 400), 255, np.uint8)
                img[20:40, 30:30 + 20 * (ln + 1)] = 40 + int(rng.intergers(0, 30))
                rows.append({"page": f"p{pg}", "line": ln, "part": 0, "text": f"line number {ln} okay", "image": img})
        assert dataset.add_samples(rows) == 32

        from hw import trainer
        from hw.status import read_status
        trainer.main(["--base-model", model_dir, "--run-name", "smoke", "--epochs", "2", "--batch-size", "4", "--max-len", "32", "--min-samples", "4"])

        st = read_status()
        assert st["state"] == "done", st
        assert st["baseline_cer"] is not None and st["val_cer"] is not None, st
        assert len(st["history"]) == 2, st["history"]
        best = config.RUNS_DIR / "smoke" / "best"
        assert (best / "config.json").exists() and (best / "tokenizer_config.json").exists()
        report = json.loads((config.RUNS_DIR / "smoke" / "report.json").read_text())
        assert report["train"] > 0 and report["val"] > 0

        from hw import model as hm
        out = hm.recognize([rows[0]["image"], rows[1]["image"]], str(best), num_beams=2, max_length=16)
        assert len(out) == 2 and all(isinstance(t, str) for t in out)
        labels = hm.list_models()
        assert labels[0][1].endswith("best") and "smoke" in labels[0][0]

        from hw.evaluate import evaluate_models
        res, samples = evaluate_models([str(best)], {str(best): "tiny"}, split="val", num_beams=1)
        assert res and "CER" in res[0]
        print("training smoke test OK:", {k: st.get(k) for k in ("baseline_cer", "val_cer", "test_cer")})

def test_quick_mode_and_error_status():
    if not HAVE_ML:
        print("SKIP (torch/transformers not installed)")
        return

    from hw import config
    from tests.test_pipeline import _isolate
    from tests.tiny_trocr import build
    from hw.status import read_status
    from hw import trainer

    with tempfile.TemporaryDirectory() as tmp:
        _isolate(tmp)
        model_dir = build(Path(tmp) / "tiny")

        try:
            trainer.main(["--base-model", model_dir])
        except SystemExit as e:
            assert e.code == 1
        st = read_status()
        assert st["state"] == "error" and "labeled lines" in st["error"], st

if __name__ == "__main__":
    test_train_end_to_end()
    test_quick_mode_and_error_status()
    print("done")

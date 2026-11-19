from __future__ import annotations
from pathlib import Path

import numpy as np
from .segment import Line

def assemble_paragraphs(lines: list[Line], texts: list[str], gap_factor: float = 1.7) -> list[list[str]]:
    order: list[int] = []
    joined: dict[int, list[str]] = {}
    centers: dict[int, float] = {}
    for ln, t in zip(lines, texts):
        if ln.line_id not in joined:
            order.append(ln.line_id)
            joined[ln.line_id] = []
            centers[ln.line_id] = (ln.box[1] + ln.box[3]) / 2
        if t.strip():
            joined[ln.line_id].append(t.strip())

    ids = [i for i in order if joined[i]]
    if not ids:
        return []
    gaps = np.diff([centers[i] for i in ids])
    pitch = float(np.median(gaps)) if len(gaps) else 0.0

    paragraphs: list[list[str]] = [[" ".join(joined[ids[0]])]]
    for k in range(1, len(ids)):
        text = " ".join(joined[ids[k]])
        if pitch > 0 and gaps[k - 1] > gap_factor * pitch:
            paragraphs.append([text])
        else:
            paragraphs[-1].append(text)
    return paragraphs


def paragraphs_to_text(paragraphs: list[list[str]]) -> str:
    return "\n\n".join("\n".join(p) for p in paragraphs)

def write_docx(text: str, path: str | Path, merge_lines: bool = False) -> Path:
    from docx import Document

    doc = Document()
    blocks = [b for b in text.replace("\r\n", "\n").split("\n\n") if b.strip()]
    for block in blocks:
        rows = [r.strip() for r in block.split("\n") if r.strip()]
        para = doc.add_paragraph()
        if merge_lines:
            para.add_run(" ".join(rows))
        else:
            for i, row in enumerate(rows):
                run = para.add_run(row)
                if i < len(rows) - 1:
                    run.add_break()
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


def write_txt(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
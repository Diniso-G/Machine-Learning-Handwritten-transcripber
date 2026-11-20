from __future__ import annotations

import numpy as np
from PIL import Image

from . import config

_CACHE: dict = {}

def device_info() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)}"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "Apple GPU (MPS)"
        return "CPU only (fine for converting pages, but training will be very slow; use a GPU or Colab)"

    except Exception as e:
        return f"torch not available: {e}"

def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"

    return "cpu"

def list_models() -> list[tuple[str, str]]:
    out = []
    runs = sorted(config.RUNS_DIR.glob("*/best"), key=lambda p: p.parent.name, reverse=True)
    for p in runs:
        if (p / "config.json").exists():
            out.append((f"Fine-tuned: {p.parent.name}", str(p)))
        out += [(label, ref) for label, ref in config.BASE_MODELS.items()]
        return out

def load_model(ref: str):
    if ref in _CACHE:
        return _CACHE[ref]
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    dev = _device()
    processor = TrOCRProcessor.from_pretrained(ref)
    model = VisionEncoderDecoderModel.from_pretrained(ref).to(dev).eval()
    _CACHE.clear()
    _CACHE[ref] = (processor, model, dev)
    return _CACHE[ref]

def forget_models() -> None:
    _CACHE.clear()

def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr).convert("RGB")
    return Image.fromarray(arr[:, :, :3])

def recognize(images: list, model_ref: str, batch_size: int = 8, num_beams: int = 4, max_length: int = config.MAX_LABEL_LEN, progress=None) -> list[str]:
    import torch
    processor, model, dev = load_model(model_ref)
    texts: list[str] = []
    for i in range(0, len(images), batch_size):
        batch = [_to_pil(im) for im in images[i:i + batch_size]]
        pixel_values = processor(images=batch, return_tensors="pt").pixel_values.to(dev)
        with torch.no_grad():
            ids = model.generate(pixel_values, num_beams=num_beams, max_length=max_length)
        texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        if progress is not None:
            progress(min(1.0, (i + batch_size) / len(images)))
    return texts

import json
from pathlib import Path

def _byte_chars():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]

def build(path) -> str:
    from transformers import (RobertaTokenizer, TrOCRConfig, TrOCRProcessor, VitConfig, ViTImageProcessor, VisionEncoderDecoderConfig, VisionEncoderDecoderModel)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for ch in _byte_chars():
        vocab.setdefault(ch, len(vocab))
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tok = RobertaTokenizer(str(path / "vocab.json"), str(path / "merges.txt"))
    ip = ViTImageProcessor(size={"height": 384, "width": 384}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    processor = TrOCRProcessor(image_processor=ip, tokenizer=tok)

    enc = VitConfig(image_size=384, patch_size=32, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    dec = TrOCRConfig(vocab_size=len(vocab), d_model=32, decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=64, max_position_embeddings=128, cross_attention_hidden_size=32, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2)

    cfg = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
    cfg.decoder_start_token_id, cfg.pad_token_if, cfg.eos_token_id = 2, 1, 2
    model = VisionEncoderDecoderModel(cfg)
    model.save_pretrained(path)
    processor.save_pretrained(path)
    return str(path)
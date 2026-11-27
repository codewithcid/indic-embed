"""Phase B teacher targets: BAAI/bge-m3 embeddings (1024-d, CLS, normalized, fp16) of the native-script side of
every training/dev pair, the English paragraphs, and two fixed word-aligned windows per training pair.

bge-m3 is a much stronger native-script model than multilingual-e5-small (MTEB(Indic) 0.686 vs 0.648) but weak on
romanized text, so it only ever sees native text; train_phase_b.py maps the romanized views onto these targets.

Output (data/train/): bge_native.npy (pairs then dev, as teacher_native_*.npy), bge_english.npy,
bge_crops.npy (row 2*i + c = window c of pair i; zero row if the pair has no aligned window), crops.json,
bge_english_crops.npy + english_crops.json (two 4-16 word windows per English paragraph, short-sentence targets).

    python precompute_bge.py
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from augment import aligned_crop

DATA = Path("data/train")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def crop_spans(pairs: list[dict]) -> list[list]:
    """Two windows per pair, as [native, roman] strings (or None), seeded by pair index so they are reproducible."""
    out = []
    for i, p in enumerate(pairs):
        for c in range(2):
            out.append(aligned_crop(p["native"], p["roman"], random.Random(2 * i + c)))
    return out


def english_windows(texts: list[str]) -> list[str]:
    out = []
    for i, t in enumerate(texts):
        w = t.split()
        for c in range(2):
            rng = random.Random(10_000_019 * i + c)
            k = rng.randint(min(4, len(w)), min(16, len(w)))
            s = rng.randint(0, len(w) - k)
            out.append(" ".join(w[s:s + k]))
    return out


@torch.no_grad()
def encode(model: SentenceTransformer, texts: list[str], name: str) -> np.ndarray:
    t0 = time.time()
    emb = model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=False).astype(np.float16)
    print(f"{name}: {emb.shape} in {time.time() - t0:.0f}s", flush=True)
    return emb


def main() -> None:
    pairs = read_jsonl(DATA / "pairs.jsonl")
    dev = read_jsonl(DATA / "dev.jsonl")
    english = [r["text"] for r in read_jsonl(DATA / "english.jsonl")]
    crops = crop_spans(pairs)
    (DATA / "crops.json").write_text(json.dumps(crops, ensure_ascii=False), encoding="utf-8")

    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    model.half()
    model.max_seq_length = 128  # as in training
    if not (DATA / "bge_english.npy").exists():
        np.save(DATA / "bge_english.npy", encode(model, english, "english"))
    if not (DATA / "bge_native.npy").exists():
        np.save(DATA / "bge_native.npy", encode(model, [p["native"] for p in pairs + dev], "native"))
    if not (DATA / "bge_crops.npy").exists():
        have = [i for i, c in enumerate(crops) if c]
        emb = np.zeros((len(crops), 1024), dtype=np.float16)
        emb[have] = encode(model, [crops[i][0] for i in have], f"crops ({len(have)} of {len(crops)})")
        np.save(DATA / "bge_crops.npy", emb)
    if not (DATA / "bge_english_crops.npy").exists():
        windows = english_windows(english)
        (DATA / "english_crops.json").write_text(json.dumps(windows, ensure_ascii=False), encoding="utf-8")
        np.save(DATA / "bge_english_crops.npy", encode(model, windows, "english windows"))


if __name__ == "__main__":
    main()

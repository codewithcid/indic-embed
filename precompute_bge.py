"""Phase B teacher targets: BAAI/bge-m3 embeddings (1024-d, CLS, normalized, fp16).

bge-m3 is a much stronger native-script model than multilingual-e5-small (MTEB(Indic) 0.686 vs 0.648) but weak on
romanized text, so it only ever sees native text; train_phase_b.py maps the romanized views onto these targets.

Output (data/train/, names prefixed with --prefix):
  bge_native.npy      native side of every pair in --pairs, then dev.jsonl
  crops.json          two word-aligned windows per pair, as [native, roman] (or null); bge_crops.npy row 2*i + c
  bge_english.npy, english_crops.json, bge_english_crops.npy   English paragraphs and two 4-16 word windows each
                      (shared by all prefixes)
  bge_web.npy, web_crops.json, bge_web_crops.npy   with --web: native web paragraphs and two windows each
  bge_par_en.npy, bge_par_native.npy   with --parallel: both sides of English<->Indic sentence pairs
  e5_english.npy, e5_english_crops.npy   with --e5-english: multilingual-e5-small ("query: ") embeddings of the
                      English paragraphs and windows, the second teacher for English similarity (shared)

    python precompute_bge.py                                           # v2 files
    python precompute_bge.py --pairs pairs_all.jsonl --prefix v3_ --web web.jsonl
"""

from __future__ import annotations

import argparse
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


def word_windows(texts: list[str]) -> list[str]:
    """Two 4-16 word windows per text, seeded by index."""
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
def encode(model: SentenceTransformer, texts: list[str], name: str, batch_size: int) -> np.ndarray:
    t0 = time.time()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=False).astype(np.float16)
    print(f"{name}: {emb.shape} in {time.time() - t0:.0f}s", flush=True)
    return emb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.jsonl")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--web", default=None, help="jsonl of native web paragraphs ({'lang', 'text'})")
    ap.add_argument("--parallel", default=None, help="jsonl of English<->Indic pairs ({'lang', 'en', 'native'})")
    ap.add_argument("--e5-english", action="store_true", help="also embed English with multilingual-e5-small")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--par-prefix", default=None, help="file prefix for the parallel targets (default: --prefix)")
    args = ap.parse_args()
    out = lambda name: DATA / (args.prefix + name)  # noqa: E731
    pairs = read_jsonl(DATA / args.pairs)
    dev = read_jsonl(DATA / "dev.jsonl")
    english = [r["text"] for r in read_jsonl(DATA / "english.jsonl")]

    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    model.half()
    model.max_seq_length = 128  # as in training
    enc = lambda texts, name: encode(model, texts, name, args.batch_size)  # noqa: E731
    if not (DATA / "bge_english.npy").exists():
        np.save(DATA / "bge_english.npy", enc(english, "english"))
    if not (DATA / "bge_english_crops.npy").exists():
        windows = word_windows(english)
        (DATA / "english_crops.json").write_text(json.dumps(windows, ensure_ascii=False), encoding="utf-8")
        np.save(DATA / "bge_english_crops.npy", enc(windows, "english windows"))
    if not out("bge_native.npy").exists():
        np.save(out("bge_native.npy"), enc([p["native"] for p in pairs + dev], "native"))
    if not out("bge_crops.npy").exists():
        crops = crop_spans(pairs)
        out("crops.json").write_text(json.dumps(crops, ensure_ascii=False), encoding="utf-8")
        have = [i for i, c in enumerate(crops) if c]
        emb = np.zeros((len(crops), 1024), dtype=np.float16)
        emb[have] = enc([crops[i][0] for i in have], f"crops ({len(have)} of {len(crops)})")
        np.save(out("bge_crops.npy"), emb)
    if args.web and not out("bge_web_crops.npy").exists():
        web = [r["text"] for r in read_jsonl(DATA / args.web)]
        np.save(out("bge_web.npy"), enc(web, "web"))
        windows = word_windows(web)
        out("web_crops.json").write_text(json.dumps(windows, ensure_ascii=False), encoding="utf-8")
        np.save(out("bge_web_crops.npy"), enc(windows, "web windows"))
    par_out = lambda name: DATA / ((args.prefix if args.par_prefix is None else args.par_prefix) + name)  # noqa: E731
    if args.parallel and not par_out("bge_par_native.npy").exists():
        par = read_jsonl(DATA / args.parallel)
        np.save(par_out("bge_par_en.npy"), enc([r["en"] for r in par], "parallel English"))
        np.save(par_out("bge_par_native.npy"), enc([r["native"] for r in par], "parallel native"))
    if args.e5_english and not (DATA / "e5_english_crops.npy").exists():
        del model
        torch.cuda.empty_cache()
        e5 = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda")
        e5.half()
        e5.max_seq_length = 128
        windows = json.loads((DATA / "english_crops.json").read_text(encoding="utf-8"))
        np.save(DATA / "e5_english.npy", encode(e5, ["query: " + t for t in english], "e5 english", args.batch_size))
        np.save(DATA / "e5_english_crops.npy",
                encode(e5, ["query: " + t for t in windows], "e5 english windows", args.batch_size))


if __name__ == "__main__":
    main()

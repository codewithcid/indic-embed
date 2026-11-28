"""English STS (STSB, SICK-R) and TanglishSTS with a paired bootstrap against a base model.

    python eval_extra.py intfloat/multilingual-e5-small models/release/indic-e5-small [more models...]

The first model is the bootstrap baseline. Device: cuda if free, else cpu (FORCE_CPU=1 to force).
"""

import json
import os
import sys

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

DEVICE = "cpu" if os.environ.get("FORCE_CPU") or not torch.cuda.is_available() else "cuda"


def cos(model: SentenceTransformer, x: list[str], y: list[str]) -> np.ndarray:
    a = model.encode(["query: " + t for t in x], batch_size=128, normalize_embeddings=True)
    b = model.encode(["query: " + t for t in y], batch_size=128, normalize_embeddings=True)
    return (a * b).sum(1)


def main() -> None:
    stsb = load_dataset("mteb/stsbenchmark-sts", split="test")
    sick = load_dataset("mteb/sickr-sts", split="test")
    path = hf_hub_download("vishnu-n/TanglishSTS", "tanglish_sts.jsonl", repo_type="dataset")
    tsts = [json.loads(line) for line in open(path, encoding="utf-8")]
    y = np.array([float(r["human_score"]) for r in tsts])

    sims = {}
    for m in sys.argv[1:]:
        model = SentenceTransformer(m, device=DEVICE)
        en = [spearmanr(cos(model, d["sentence1"], d["sentence2"]), d["score"]).statistic for d in (stsb, sick)]
        sims[m] = cos(model, [r["s1"] for r in tsts], [r["s2"] for r in tsts])
        print(f"{m}: STSB {en[0]:.4f}  SICK-R {en[1]:.4f}  TanglishSTS {spearmanr(sims[m], y).statistic:.4f}",
              flush=True)

    rng = np.random.default_rng(0)
    base = sys.argv[1]
    for m in sys.argv[2:]:
        d = []
        for _ in range(5000):
            i = rng.integers(0, len(y), len(y))
            d.append(spearmanr(sims[m][i], y[i]).statistic - spearmanr(sims[base][i], y[i]).statistic)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"TanglishSTS {m} - {base}: {np.mean(d):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()

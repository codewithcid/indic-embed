"""English<->Indic pairs from BPCC-Human (AI4Bharat, IndicTrans2; CC BY 4.0): the Wiki and Daily seed sets,
human-translated. Daily is conversational / assistant-style text, the domain where bitext mining is weakest.

Decontamination: every text in every split of the 20 MTEB(Indic, v1) tasks (IN22-Gen/Conv, Belebele = FLORES,
MTOP, ...) is normalized; a BPCC pair is dropped if either side equals a benchmark text or shares a word 8-gram with
one. Output: data/train/parallel_v4.jsonl = PMIndia pairs (its last 1000, the dev hold-out, stay last) + BPCC.

    HF_TOKEN=... python build_bpcc.py      # the dataset is gated: accept its terms on the Hub first
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import mteb
from datasets import Dataset
from huggingface_hub import hf_hub_download

LANGS = ["asm_Beng", "ben_Beng", "guj_Gujr", "hin_Deva", "kan_Knda", "mal_Mlym", "mar_Deva", "npi_Deva", "ory_Orya",
         "pan_Guru", "tam_Taml", "tel_Telu", "urd_Arab"]
DATA = Path("data/train")
N = 8


def norm(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in s)
    return s.split()


def grams(toks: list[str]) -> set[tuple]:
    return {tuple(toks[i:i + N]) for i in range(len(toks) - N + 1)}


def strings(obj, out: list[str]) -> None:
    """All text in a task's loaded data (Datasets, nested dicts/lists/Columns)."""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Dataset):
        for name, feat in obj.features.items():
            if "string" in str(feat):
                for v in obj[name]:
                    strings(v, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings(v, out)
    elif hasattr(obj, "__iter__") and not isinstance(obj, (bytes, int, float)):  # lists, datasets Columns
        for v in obj:
            strings(v, out)


def benchmark_index() -> tuple[set[str], set[tuple]]:
    exact, ngrams, n = set(), set(), 0
    for task in mteb.get_benchmark("MTEB(Indic, v1)").tasks:
        task.load_data()
        texts: list[str] = []
        for k, v in vars(task).items():  # dataset, or corpus/queries for retrieval tasks
            if k in ("dataset", "corpus", "queries", "instructions", "top_ranked"):
                strings(v, texts)
        n += len(texts)
        for t in texts:
            toks = norm(t)
            if toks:
                exact.add(" ".join(toks))
                ngrams |= grams(toks)
        print(f"{task.metadata.name}: {len(texts)} texts", flush=True)
    print(f"benchmark: {n} texts, {len(exact)} unique, {len(ngrams)} {N}-grams", flush=True)
    return exact, ngrams


def latin_share(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(1, len(letters))


def main() -> None:
    exact, ngrams = benchmark_index()
    rows, seen, stats = [], set(), {"read": 0, "filtered": 0, "contaminated": 0, "dup": 0}
    for subset in ["wiki", "daily"]:
        for lang in LANGS:
            path = hf_hub_download("ai4bharat/BPCC", f"{subset}/{lang}.tsv", repo_type="dataset")
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    stats["read"] += 1
                    en, nat = (r["src"] or "").strip(), (r["tgt"] or "").strip()
                    if not (3 <= len(en) <= 600 and 3 <= len(nat) <= 600) or latin_share(en) < 0.9 \
                            or latin_share(nat) > 0.5:
                        stats["filtered"] += 1
                        continue
                    te, tn = norm(en), norm(nat)
                    if any(" ".join(t) in exact or grams(t) & ngrams for t in (te, tn)):
                        stats["contaminated"] += 1
                        continue
                    key = (lang, " ".join(te), " ".join(tn))
                    if key in seen:
                        stats["dup"] += 1
                        continue
                    seen.add(key)
                    rows.append({"lang": lang, "en": en, "native": nat, "src": f"bpcc-{subset}"})
            print(f"{subset}/{lang}: {len(rows)} kept so far", flush=True)
    print(stats, flush=True)

    random.Random(0).shuffle(rows)
    pm = [json.loads(line) for line in open(DATA / "parallel.jsonl", encoding="utf-8")]
    hit = lambda r: any(" ".join(t) in exact or grams(t) & ngrams  # noqa: E731
                        for t in (norm(r["en"]), norm(r["native"])))
    pm_train = [r for r in pm[:-1000] if not hit(r)]
    print(f"PMIndia: {len(pm) - 1000 - len(pm_train)} of {len(pm) - 1000} training pairs overlap the benchmark "
          f"(dropped); dev hold-out overlaps: {sum(map(hit, pm[-1000:]))}", flush=True)
    out = pm_train + rows + pm[-1000:]  # train_phase_b holds out the last 1000 pairs for its dev metric
    pm = pm_train + pm[-1000:]
    with open(DATA / "parallel_v4.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"parallel_v4.jsonl: {len(pm)} PMIndia + {len(rows)} BPCC = {len(out)}", file=sys.stderr)


if __name__ == "__main__":
    main()

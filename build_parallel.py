"""English<->Indic sentence pairs from PMIndia v1 (Haddow & Kirefu 2020, CC BY 4.0), for cross-lingual (bitext)
alignment: the student embeds both sides where the teacher puts them.

Uses the sentence-aligned TSVs of the original release (data.statmt.org/pmindia/v1/parallel); the OPUS "v1b"
moses package is not line-aligned. Output: data/train/parallel.jsonl ({"lang", "en", "native"}), up to
--per-lang pairs per language, deduplicated. PMIndia has no Nepali.

    python build_parallel.py --per-lang 30000
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

CODES = {"hin_Deva": "hi", "ben_Beng": "bn", "tam_Taml": "ta", "tel_Telu": "te", "mal_Mlym": "ml", "mar_Deva": "mr",
         "guj_Gujr": "gu", "kan_Knda": "kn", "pan_Guru": "pa", "ory_Orya": "or", "asm_Beng": "as", "urd_Arab": "ur"}
URL = "https://data.statmt.org/pmindia/v1/parallel/pmindia.v1.{code}-en.tsv"
OUT = Path("data/train/parallel.jsonl")


def latin_share(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(1, len(letters))


def fetch(url: str) -> str:
    for attempt in range(5):
        try:
            return urllib.request.urlopen(url, timeout=300).read().decode("utf-8")
        except Exception:  # noqa: BLE001 - retry transient download failures
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def pairs(code: str) -> list[tuple[str, str]]:
    rows = [line.split("\t") for line in fetch(URL.format(code=code)).split("\n") if line.count("\t") == 1]
    # English column = the one that is mostly Latin script (checked on the whole file, not assumed)
    en_col = 0 if sum(latin_share(a) for a, _ in rows[:500]) > sum(latin_share(b) for _, b in rows[:500]) else 1
    return [(r[en_col].strip(), r[1 - en_col].strip()) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=30000)
    args = ap.parse_args()
    rng = random.Random(7)
    rows = []
    for lang, code in CODES.items():
        seen, keep = set(), []
        for e, x in pairs(code):
            if 10 <= len(e) <= 300 and 5 <= len(x) <= 400 and x not in seen and latin_share(e) > 0.9 \
                    and latin_share(x) < 0.3:
                seen.add(x)
                keep.append({"lang": lang, "en": e, "native": x})
        rng.shuffle(keep)
        rows += keep[: args.per_lang]
        print(f"{lang}: {len(keep)} usable, kept {min(len(keep), args.per_lang)}", flush=True)
    rng.shuffle(rows)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total {len(rows)}")


if __name__ == "__main__":
    main()

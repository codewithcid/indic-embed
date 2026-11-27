"""v3 training data, on top of build_data.py (Sangraha, CC BY 4.0):

pairs_v3.jsonl  aligned native/romanized paragraphs from two more synthetic shards per language (0016, 0048),
                deduplicated against pairs.jsonl and dev.jsonl
web.jsonl       native-script paragraphs from Sangraha's *verified* split (real web text: news, blogs, ...),
                for native-only views; filtered to mostly the language's own script, deduplicated

    python build_data_v3.py --pairs-per-lang 20000 --web-per-lang 20000
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata

from build_data import LANGS, OUT, paragraphs, read_dev_train_natives, shard_pairs

VERIFIED = {"hin_Deva": "hin", "ben_Beng": "ben", "tam_Taml": "tam", "tel_Telu": "tel", "mal_Mlym": "mal",
            "mar_Deva": "mar", "guj_Gujr": "guj", "kan_Knda": "kan", "pan_Guru": "pan", "ory_Orya": "ori",
            "asm_Beng": "asm", "urd_Arab": "urd", "npi_Deva": "nep"}
SCRIPT = {"Deva": "DEVANAGARI", "Beng": "BENGALI", "Taml": "TAMIL", "Telu": "TELUGU", "Mlym": "MALAYALAM",
          "Gujr": "GUJARATI", "Knda": "KANNADA", "Guru": "GURMUKHI", "Orya": "ORIYA", "Arab": "ARABIC"}


def script_share(text: str, script: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(unicodedata.name(c, "").startswith(script) for c in letters) / len(letters)


def web_paragraphs(lang: str, want: int, seen: set[str]):
    from datasets import load_dataset

    script = SCRIPT[lang.split("_")[1]]
    got = 0
    for part in range(3):
        f = f"verified/{VERIFIED[lang]}/data-{part}.parquet"
        try:
            rows = load_dataset("ai4bharat/sangraha", data_files=f, split="train", streaming=True)
        except Exception:  # noqa: BLE001 - fewer files for small languages
            break
        for row in rows:
            for p in paragraphs(row["text"]):
                if 40 <= len(p) <= 600 and p not in seen and script_share(p, script) >= 0.85:
                    seen.add(p)
                    yield p
                    got += 1
                    if got >= want:
                        return


def limit_prefix_repeats(rows: list[dict], k: int = 2, n: int = 40) -> list[dict]:
    """Drop boilerplate: keep at most k paragraphs that start with the same n characters."""
    seen: dict[str, int] = {}
    out = []
    for r in rows:
        key = r["text"][:n]
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= k:
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-per-lang", type=int, default=20000)
    ap.add_argument("--web-per-lang", type=int, default=20000)
    args = ap.parse_args()
    rng = random.Random(3)
    seen = read_dev_train_natives()
    pairs, web = [], []
    for lang in LANGS:
        got = 0
        for shard in ["0016", "0048"]:
            for a, b in shard_pairs(lang, shard, args.pairs_per_lang // 2):
                if a not in seen:
                    seen.add(a)
                    pairs.append({"lang": lang, "native": a, "roman": b})
                    got += 1
        w = list(web_paragraphs(lang, args.web_per_lang, seen))
        web += [{"lang": lang, "text": t} for t in w]
        print(f"{lang}: {got} new pairs, {len(w)} web paragraphs", flush=True)
    rng.shuffle(pairs)
    rng.shuffle(web)
    web = limit_prefix_repeats(web)
    for name, rows in [("pairs_v3.jsonl", pairs), ("web.jsonl", web)]:
        with (OUT / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total: {len(pairs)} new pairs, {len(web)} web paragraphs")


if __name__ == "__main__":
    main()

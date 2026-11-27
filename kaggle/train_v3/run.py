"""Kaggle runner for indic-e5-small v3: bge-m3 teacher targets on the GPU, then Phase B training.

Input: the private dataset cidcodes/indic-embed-v3 (flat files + manifest.json, see kaggle/make_bundle.py).
Output (/kaggle/working/out): the trained model, precompute/train logs, train_state.json.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TRAIN_ARGS = ["--init", "models/release/indic-e5-small", "--batch-size", "128", "--english-batch", "128",
              "--web-batch", "128", "--epochs", "2", "--eval-every", "1000", "--log-every", "100",
              "--parallel", "parallel.jsonl", "--par-batch", "128", "--en-e5-weight", "0.5"]
SESSION_HOURS = 5.6  # the GPU quota reports 21600 s; stay under it with the final eval/save included
T_START = time.time()

src = next(p.parent for p in Path("/kaggle/input").rglob("manifest.json"))
work = Path("/kaggle/working/indic-embed")
out = Path("/kaggle/working/out")
out.mkdir(parents=True, exist_ok=True)
for flat, rel in json.loads((src / "manifest.json").read_text()).items():
    (work / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / flat, work / rel)
os.chdir(work)
print("bundle:", src, "->", work, flush=True)
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)

with open("data/train/pairs_all.jsonl", "w", encoding="utf-8") as f:
    for name in ["pairs.jsonl", "pairs_v3.jsonl"]:
        f.write(Path("data/train", name).read_text(encoding="utf-8"))


def run(log: str, *args: str) -> None:
    t0 = time.time()
    with open(out / log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            f.flush()
            if not any(w in line for w in ("Warning", "warn", "it/s]")):
                print(line, end="", flush=True)
        if p.wait() != 0:
            raise SystemExit(f"{args[0]} failed (see {log})")
    print(f"== {args[0]} done in {(time.time() - t0) / 60:.0f} min", flush=True)


run("precompute.log", "precompute_bge.py", "--pairs", "pairs_all.jsonl", "--prefix", "v3_", "--web", "web.jsonl",
    "--parallel", "parallel.jsonl", "--e5-english", "--batch-size", "256")
budget = int((SESSION_HOURS * 3600 - (time.time() - T_START)) / 60 - 20)  # minutes left for training, with margin
print(f"training budget: {budget} min", flush=True)
run("train.log", "train_phase_b.py", "--pairs", "pairs_all.jsonl", "--prefix", "v3_", "--web", "web.jsonl",
    "--out", str(out / "indic-e5-small-v3"), "--max-minutes", str(budget), *TRAIN_ARGS)

"""Modal runner for Phase B: bge-m3 teacher targets and training on a cloud GPU.

Everything lives in the Volume "indic-embed" under /vol/w (same layout as the repo: data/train, models/...).
The code is baked into the image from this checkout, so local edits apply to the next run.

    modal run cloud/modal_app.py::upload                       # once: text data + init model (~1 GB)
    modal run --detach cloud/modal_app.py::precompute          # once: bge-m3 targets for the v3 data
    modal run cloud/modal_app.py::upload --files parallel_v4.jsonl
    modal run --detach cloud/modal_app.py::precompute --args="--prefix v3_ --pairs pairs_all.jsonl --parallel parallel_v4.jsonl --par-prefix v4_ --batch-size 256"
    modal run --detach cloud/modal_app.py::train --name v3-b128 --args "--batch-size 128 ..."
    modal run cloud/modal_app.py::download --name v3-b128      # -> models/indic-e5-small-v3-b128

Training is crash-safe (train_phase_b.py resumes from <out>.resume.pt), so a preempted container is retried and
continues where its last evaluation left off.
"""

import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
CODE = ["augment.py", "train_phase_a.py", "train_phase_b.py", "precompute_bge.py"]
DATA = ["pairs.jsonl", "pairs_v3.jsonl", "web.jsonl", "dev.jsonl", "english.jsonl", "lexicon.json", "parallel.jsonl"]
INIT = "models/release/indic-e5-small"
V3_PRECOMPUTE = ["--pairs", "pairs_all.jsonl", "--prefix", "v3_", "--web", "web.jsonl", "--parallel", "parallel.jsonl",
                 "--e5-english", "--batch-size", "256"]
V3_TRAIN = ["--pairs", "pairs_all.jsonl", "--prefix", "v3_", "--web", "web.jsonl", "--parallel", "parallel.jsonl",
            "--en-e5-weight", "0.5"]

app = modal.App("indic-embed")
vol = modal.Volume.from_name("indic-embed", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.13").pip_install(
    "torch==2.14.1", "transformers==5.24.1", "sentence-transformers==6.3.0", "numpy==2.5.5", "datasets==5.2.0",
    "huggingface_hub==2.5.0", "safetensors==0.8.0", "tokenizers==0.23.3", "scipy==1.18.1")
for f in CODE:
    image = image.add_local_file(ROOT / f, f"/root/code/{f}")
W = "/vol/w"


def run(log: str, script: str, *args: str) -> None:
    """Run a repo script with cwd = the Volume workspace, teeing output to a log there."""
    t0 = time.time()
    with open(f"{W}/{log}", "a", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", f"/root/code/{script}", *args], cwd=W, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in p.stdout:
            f.write(line)
            if "it/s]" not in line and "Warning" not in line:
                print(line, end="", flush=True)
        if p.wait() != 0:
            vol.commit()
            raise RuntimeError(f"{script} failed (see {log})")
    vol.commit()
    print(f"== {script} done in {(time.time() - t0) / 60:.0f} min", flush=True)


@app.function(image=image, volumes={"/vol": vol}, gpu="L4", timeout=4 * 3600)
def precompute_remote(args: list[str]) -> None:
    if args:  # e.g. only the parallel targets for a new parallel file (precompute_bge.py --par-prefix)
        run("precompute_extra.log", "precompute_bge.py", *args)
        return
    d = Path(W, "data/train")
    with open(d / "pairs_all.jsonl", "w", encoding="utf-8") as f:
        for name in ["pairs.jsonl", "pairs_v3.jsonl"]:
            f.write((d / name).read_text(encoding="utf-8"))
    run("precompute_v3.log", "precompute_bge.py", *V3_PRECOMPUTE)


@app.function(image=image, volumes={"/vol": vol}, gpu="L4", cpu=4.0, timeout=10 * 3600, retries=2)
def train_remote(name: str, args: list[str]) -> None:
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    run(f"train_{name}.log", "train_phase_b.py", "--init", INIT, "--out", f"models/indic-e5-small-{name}",
        *V3_TRAIN, *args)


@app.local_entrypoint()
def upload(files: str = "") -> None:
    """All of DATA + the init model, or only the given comma-separated data/train files."""
    with vol.batch_upload(force=True) as b:
        if files:
            for f in files.split(","):
                b.put_file(ROOT / "data/train" / f, f"/w/data/train/{f}")
            print("uploaded", files)
            return
        for f in DATA:
            b.put_file(ROOT / "data/train" / f, f"/w/data/train/{f}")
        for p in (ROOT / INIT).rglob("*"):
            if p.is_file() and "onnx" not in p.parts:
                b.put_file(p, "/w/" + p.relative_to(ROOT).as_posix())
    print("uploaded")


@app.local_entrypoint()
def precompute(args: str = "") -> None:
    print("spawned", precompute_remote.spawn(args.split()).object_id)


@app.local_entrypoint()
def train(name: str, args: str = "", gpu: str = "L4") -> None:
    # spawn, not remote: a killed client cancels a pending .remote() call even with --detach;
    # --detach keeps the app up until the spawned call finishes
    call = train_remote.with_options(gpu=gpu).spawn(name, args.split())
    print("spawned", call.object_id)


@app.local_entrypoint()
def download(name: str) -> None:
    src = f"w/models/indic-e5-small-{name}"
    dst = ROOT / "models" / f"indic-e5-small-{name}"
    for e in vol.listdir(src, recursive=True):
        if e.type == modal.volume.FileEntryType.FILE:
            out = dst / Path(e.path).relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "wb") as f:
                vol.read_file_into_fileobj(e.path, f)
    print("downloaded to", dst)

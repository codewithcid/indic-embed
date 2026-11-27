"""Flat Kaggle dataset bundle (Kaggle datasets do not keep folders reliably) + manifest.json to rebuild them."""
import json
import shutil
from pathlib import Path

FILES = ["augment.py", "train_phase_a.py", "train_phase_b.py", "precompute_bge.py",
         *[f"data/train/{f}" for f in ["pairs.jsonl", "pairs_v3.jsonl", "web.jsonl", "dev.jsonl", "english.jsonl",
                                       "lexicon.json", "parallel.jsonl"]],
         *[str(p.as_posix()) for p in Path("models/release/indic-e5-small").rglob("*")
           if p.is_file() and "onnx" not in p.parts]]
out = Path("kaggle/bundle")
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
manifest = {}
for f in FILES:
    flat = f.replace("/", "__")
    shutil.copy(f, out / flat)
    manifest[flat] = f
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
(out / "dataset-metadata.json").write_text(json.dumps(
    {"title": "indic-embed-v3", "id": "cidcodes/indic-embed-v3", "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
print(len(manifest), "files,", sum((out / k).stat().st_size for k in manifest) / 1e6, "MB")

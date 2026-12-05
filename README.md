# indic-embed

Training and evaluation code for [**indic-e5-small**](https://huggingface.co/cidcodes/indic-e5-small), a 47M-parameter
sentence-embedding model for 13 Indian languages and English that handles Indic text both in its native script and
typed in the Latin alphabet ("mujhe kal office jana hai"). [Try it in the browser](https://huggingface.co/spaces/cidcodes/indic-e5-small-demo).

| model | params | MTEB(Indic) | retrieval | Dakshina roman→native R@1 | native→roman R@1 | TanglishSTS |
|---|---|---|---|---|---|---|
| **indic-e5-small v2** | **47M** | **0.673** | **0.835** | **0.931** | **0.926** | **0.760** |
| indic-e5-small v1 | 47M | 0.651 | 0.780 | 0.827 | 0.905 | 0.699 |
| multilingual-e5-small | 118M | 0.648 | 0.768 | 0.396 | 0.498 | 0.729 |
| multilingual-e5-large | 560M | 0.680 | 0.826 | 0.435 | 0.556 | 0.721 |
| bge-m3 | 568M | 0.686 | 0.824 | 0.534 | 0.586 | 0.758 |
| L3Cube indic-sentence-similarity-sbert | 238M | 0.592 | 0.676 | 0.772 | 0.819 | 0.692 |

Full comparison of 14 models: [results/baselines.md](results/baselines.md). Dakshina and TanglishSTS are used only
for evaluation; checkpoints are chosen on a held-out split of the training data. All training text is decontaminated
against the 20 MTEB(Indic) tasks (exact match or a shared word 8-gram, see `build_bpcc.py`).

## How it is made

1. **Baselines** (`run_mteb.py`, `eval_codemix.py`, `compare.py`): MTEB(Indic, v1) and a romanized/code-mixed suite
   (Dakshina cross-script retrieval in 10 languages, TanglishSTS) for candidate teachers and competitors.
2. **Vocabulary trimming** (`vocab_counts.py`, `vocab_counts_sangraha.py`, `trim_vocab.py`, `verify_trim.py`):
   token frequencies from Wikipedia and Sangraha, balanced per language; 250K → 64K tokens, keeping every single
   character of the target scripts, then gathering the embedding rows. 118M → 47M parameters at -0.2% MTEB(Indic).
3. **Distillation** (`build_data.py`, `build_lexicon.py`, `augment.py`, `train_phase_a.py`): the original
   multilingual-e5-small is the frozen teacher. On 256K word-aligned native/romanized paragraph pairs from
   Sangraha, the student learns S(romanized) ≈ T(native), plus
   - casual spelling variation (vowel length, aspiration, doubled consonants, Dravidian `zh`),
   - code-mixing: native→English word pairs induced from the teacher's own embeddings (margin-based mutual nearest
     neighbours) are swapped into the romanized text,
   - short query-like inputs: the same 2-8 word window of each aligned pair, with the teacher run on the fly,
   - S(native) ≈ T(native) and S(English) ≈ T(English) so nothing else moves.

   One epoch takes about 75 minutes on a 4 GB laptop GPU (RTX 3050). This is v1.
4. **Distillation from bge-m3** (`build_data_v3.py`, `build_parallel.py`, `build_bpcc.py`, `precompute_bge.py`,
   `train_phase_b.py`) = v2: bge-m3 (568M, 1024-d) only embeds native-script text; every view of a pair (native,
   romanized, casual, code-mixed, short window) is trained towards it through a linear head (384→1024, dropped after
   training) plus a row-wise Pearson loss on the student's own in-batch similarities. Extra views: native web
   paragraphs (Sangraha verified), English paragraphs (targets blend bge-m3 and e5-small), and 870K English↔Indic
   sentence pairs (PMIndia, BPCC-Human Wiki + Daily). Two epochs on one L4 GPU (`cloud/modal_app.py`), about 4
   hours; training is crash-safe (full state incl. RNGs saved at every evaluation, resumed bit-exactly).
5. **Release** (`prepare_release.py`, `check_release.py`, `export_onnx.py`): a model folder that loads with
   identical vectors on sentence-transformers 5.x/transformers 4.x and 6.x/5.x, ONNX fp32 and int8 (53 MB, mean
   cosine 0.994; the FFN projections with activation outliers stay fp32, chosen on a calibration slice), checked
   against transformers.js (`demo/node-check`).
6. **MTEB submission** (`mteb_submission/`): the ModelMeta and the runner used for the leaderboard results.
   Both versions are on the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard): ModelMeta in
   [mteb#6014](https://github.com/embeddings-benchmark/mteb/pull/6014) and
   [mteb#6033](https://github.com/embeddings-benchmark/mteb/pull/6033), results in
   [results#880](https://github.com/embeddings-benchmark/results/pull/880).

## Reproduce

```sh
python -m venv .venv && .venv/Scripts/pip install torch sentence-transformers mteb datasets wordfreq
python build_data.py                         # Sangraha pairs -> data/train/
python train_phase_a.py --precompute         # teacher embeddings
python build_lexicon.py                      # induced native->English lexicon
python train_phase_a.py --mix --crops --out models/indic-e5-small-v1               # v1
python prepare_release.py models/indic-e5-small-v1 models/release/indic-e5-small

# v2: more data, bge-m3 targets, distillation (a 24 GB GPU; cloud/modal_app.py runs the last two on Modal)
python build_data_v3.py --pairs-per-lang 20000 --web-per-lang 20000
python build_parallel.py --per-lang 30000
HF_TOKEN=... python build_bpcc.py            # gated dataset: accept its terms on the Hub first
cat data/train/pairs.jsonl data/train/pairs_v3.jsonl > data/train/pairs_all.jsonl
python precompute_bge.py --pairs pairs_all.jsonl --prefix v3_ --web web.jsonl --parallel parallel_v4.jsonl     --par-prefix v4_ --e5-english --batch-size 256
python train_phase_b.py --init models/release/indic-e5-small --out models/indic-e5-small-v2     --pairs pairs_all.jsonl --prefix v3_ --web web.jsonl --parallel parallel_v4.jsonl --par-prefix v4_     --en-e5-weight 0.5 --epochs 2 --eval-every 1000
python prepare_release.py models/indic-e5-small-v2 models/release-v2/indic-e5-small

python run_mteb.py models/release-v2/indic-e5-small --like intfloat/multilingual-e5-small
python eval_codemix.py models/release-v2/indic-e5-small --like intfloat/multilingual-e5-small
python eval_extra.py intfloat/multilingual-e5-small models/release-v2/indic-e5-small   # English STS, TanglishSTS CI
```

The trimmed starting model comes from `vocab_counts*.py` and `trim_vocab.py --budget 65536 --out models/e5-small-indic-64k`.

## Data and licenses

Code: MIT. Base model: multilingual-e5-small (MIT). Teacher: bge-m3 (MIT). Training text:
[Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) (AI4Bharat, CC BY 4.0), PMIndia v1 (CC BY 4.0),
[BPCC-Human](https://huggingface.co/datasets/ai4bharat/BPCC) Wiki and Daily (AI4Bharat, CC BY 4.0). Evaluation only: Dakshina (CC BY-SA 4.0), TanglishSTS (CC BY 4.0), MTEB. No dataset is
redistributed here.

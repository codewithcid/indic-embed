"""Phase B: distill BAAI/bge-m3 (568M, 1024-d) into indic-e5-small (47M, 384-d), keeping romanized alignment.

bge-m3 only embeds native-script text (precompute_bge.py); every view of a pair (native, romanized, casual,
code-mixed, and the same short window) is trained towards the teacher's embedding of the native text. The
dimensions differ, so two losses are combined:
  proj: 1 - cos(P s, t) with a linear head P (384 -> 1024, least-squares init, dropped after training);
  rel:  the student's own cosine similarities, row by row, should correlate (Pearson) with the teacher's, against
        the batch's native paragraphs -- this acts directly on the 384-d space that is used at inference.
Windows are scored against whole paragraphs (teacher window x paragraph similarities), a retrieval-like signal.
With --web, native web paragraphs (real news/blog text) and their windows are added as native-only views.
Crash-safe: at every evaluation the full training state goes to <out>.resume.pt; rerunning the same command
continues from there (the file is removed when training finishes).
With --parallel, English<->Indic sentence pairs: both sides are pulled to the teacher's English embedding
(multilingual distillation), and each Indic sentence's similarities to the batch's English sentences follow the
teacher's (its own translation on top). --en-e5-weight blends multilingual-e5-small into the English targets.
English gets its own paragraphs and 4-16 word windows (short-sentence similarity), scored against English
paragraphs. Checkpoints are chosen on dev data only: mean teacher agreement on native dev paragraphs and
held-out English windows, subject to romanized R@1.

    python train_phase_b.py --init models/release/indic-e5-small --out models/indic-e5-small-phaseB
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from augment import aligned_crop, casual, code_mix
from train_phase_a import DATA, PREFIXES, embed, evaluate, read_jsonl


def zrows(m: torch.Tensor) -> torch.Tensor:
    return (m - m.mean(1, keepdim=True)) / (m.std(1, keepdim=True) + 1e-6)


def blend(bge_sim: torch.Tensor, e5_sim: torch.Tensor | None, w: float) -> torch.Tensor:
    """Row-standardized mix of two teachers' similarity rows (the Pearson loss is per-row scale-free)."""
    return bge_sim if e5_sim is None or w == 0 else (1 - w) * zrows(bge_sim) + w * zrows(e5_sim)


def row_pearson_loss(s: torch.Tensor, t: torch.Tensor, mask_diag: bool) -> torch.Tensor:
    """1 - mean over rows of corr(s_i., t_i.); s, t are (n, m) similarity matrices."""
    if mask_diag:
        keep = ~torch.eye(s.shape[0], s.shape[1], dtype=torch.bool, device=s.device)
        s, t = s[keep].view(s.shape[0], -1), t[keep].view(t.shape[0], -1)
    s = s - s.mean(1, keepdim=True)
    t = t - t.mean(1, keepdim=True)
    return 1 - F.cosine_similarity(s, t, dim=1).mean()


@torch.no_grad()
def teacher_agreement(model: SentenceTransformer, texts: list[str], t: np.ndarray) -> float:
    """Mean row Pearson between the student's and bge-m3's similarity matrices on held-out texts."""
    model.eval()
    s = torch.cat([embed(model, ["passage: " + x for x in texts[j:j + 256]]) for j in range(0, len(texts), 256)]).float()
    model.train()
    t = torch.tensor(np.asarray(t, dtype=np.float32), device=s.device)
    return 1 - row_pearson_loss(s @ s.T, t @ t.T, mask_diag=True).item()


@torch.no_grad()
def parallel_r1(model: SentenceTransformer, rows: list[dict]) -> float:
    """English -> Indic sentence retrieval R@1 among held-out parallel pairs (a dev stand-in for bitext mining)."""
    model.eval()
    e = torch.cat([embed(model, ["query: " + r["en"] for r in rows[j:j + 256]]) for j in range(0, len(rows), 256)])
    x = torch.cat([embed(model, ["query: " + r["native"] for r in rows[j:j + 256]]) for j in range(0, len(rows), 256)])
    model.train()
    return ((e.float() @ x.float().T).argmax(1) == torch.arange(len(rows), device=e.device)).float().mean().item()


@torch.no_grad()
def lstsq_head(model: SentenceTransformer, texts: list[str], targets: np.ndarray) -> torch.Tensor:
    model.eval()
    s = torch.cat([embed(model, texts[j:j + 256]).float() for j in range(0, len(texts), 256)])
    model.train()
    t = torch.tensor(targets, device=s.device, dtype=torch.float32)
    return torch.linalg.lstsq(s, t).solution.T  # (1024, 384) = nn.Linear(384, 1024).weight


def train(args) -> None:
    rng = random.Random(0)
    torch.manual_seed(0)
    pairs, dev = read_jsonl(DATA / args.pairs), read_jsonl(DATA / "dev.jsonl")
    pre = lambda name: DATA / (args.prefix + name)  # noqa: E731
    english = [r["text"] for r in read_jsonl(DATA / "english.jsonl")]
    eng_windows = json.loads((DATA / "english_crops.json").read_text(encoding="utf-8"))
    t_eng_win = np.load(DATA / "bge_english_crops.npy")
    n_eng = len(english) - args.english_dev  # the last english_dev paragraphs are held out for the dev metric
    dev_en = list(range(n_eng, len(english)))
    crops = json.loads(pre("crops.json").read_text(encoding="utf-8"))
    lexicon = json.loads((DATA / "lexicon.json").read_text(encoding="utf-8"))
    t_nat = np.load(pre("bge_native.npy"), mmap_mode="r")
    t_eng = np.load(DATA / "bge_english.npy")
    t_crop = np.load(pre("bge_crops.npy"), mmap_mode="r")
    par, t_par_en = [], None
    if args.parallel:  # English<->Indic pairs: both sides go where the teacher puts the English
        par = read_jsonl(DATA / args.parallel)
        t_par_en = np.load(DATA / ((args.prefix if args.par_prefix is None else args.par_prefix) + "bge_par_en.npy"),
                           mmap_mode="r")
    n_par = len(par) - (args.par_dev if par else 0)  # the last par_dev pairs are held out for the dev metric
    e5_eng = e5_win = None
    if args.en_e5_weight:
        e5_eng = np.load(DATA / "e5_english.npy")
        e5_win = np.load(DATA / "e5_english_crops.npy")
    web, t_web, web_win, t_web_win = [], None, [], None
    if args.web:  # native web text: native-only views
        web = [r["text"] for r in read_jsonl(DATA / args.web)]
        t_web = np.load(pre("bge_web.npy"), mmap_mode="r")
        web_win = json.loads(pre("web_crops.json").read_text(encoding="utf-8"))
        t_web_win = np.load(pre("bge_web_crops.npy"), mmap_mode="r")
    n_train = len(pairs)
    t_dev_bge = np.asarray(t_nat[n_train:], dtype=np.float32)
    e5_file = DATA / "teacher_native_1.npy"  # e5 drift report, only when it matches these pairs
    t_dev_e5 = np.load(e5_file, mmap_mode="r")[n_train:] if args.pairs == "pairs.jsonl" and e5_file.exists() else None
    agree_idx = list(range(0, len(dev), max(1, len(dev) // 2000)))[:2000]
    crng = random.Random(1)
    dev_crops = [(r["lang"], *c) for r in dev if (c := aligned_crop(r["native"], r["roman"], crng, 2, 5))]

    model = SentenceTransformer(args.init, device="cuda")
    model.max_seq_length = args.max_len
    model.train()
    sample = rng.sample(range(n_train), 20000)
    head = torch.nn.Linear(384, 1024, bias=False).cuda()
    head.weight.data = lstsq_head(model, ["passage: " + pairs[i]["native"] for i in sample],
                                  np.asarray(t_nat[sample], dtype=np.float32))
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": args.lr},
                             {"params": head.parameters(), "lr": args.head_lr}], weight_decay=0.01)
    steps = args.epochs * (n_train // args.batch_size)
    warmup = int(0.05 * steps)
    plan = {"steps": steps}  # with --max-minutes, shrunk after 50 steps so the LR decays to 0 within the budget
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (plan["steps"] - s) / max(1, plan["steps"] - warmup)))
    scaler = torch.amp.GradScaler("cuda")

    def report(step: int) -> dict:
        m = evaluate(model, dev, t_dev_e5, dev_crops)
        if "native_cos_to_teacher" in m:
            m["e5_cos"] = m.pop("native_cos_to_teacher")
        m["bge_agreement"] = teacher_agreement(model, [dev[i]["native"] for i in agree_idx], t_dev_bge[agree_idx])
        m["bge_agreement_en"] = teacher_agreement(model, [eng_windows[2 * i] for i in dev_en],
                                                  t_eng_win[[2 * i for i in dev_en]])
        if par:
            m["par_en_to_native_r1"] = parallel_r1(model, par[n_par:])
        print(f"eval step {step}: {m}", flush=True)
        return m

    print(f"{n_train} pairs, {steps} steps, warmup {warmup}", flush=True)
    best, step, t0, out_dir = -1.0, 0, time.time(), Path(args.out)
    resume_file = Path(str(out_dir) + ".resume.pt")
    start_epoch, start_b, order = 0, 0, None
    if resume_file.exists():  # continue a crashed run exactly where its last evaluation left it
        st = torch.load(resume_file, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        rng.setstate(st["rng"])
        torch.set_rng_state(st["torch_rng"].cpu())  # dropout
        torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        best, step, plan["steps"] = st["best"], st["step"], st["plan_steps"]
        start_epoch, start_b, order = st["epoch"], st["b"], st["order"]
        print(f"resumed from {resume_file} at step {step} (best {best:.4f})", flush=True)
    else:
        report(0)
    step0 = step

    def save_resume(epoch: int, b: int, order: list[int]) -> None:
        tmp = resume_file.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "best": best, "step": step, "plan_steps": plan["steps"], "epoch": epoch, "b": b,
                    "order": order}, tmp)
        tmp.replace(resume_file)

    for epoch in range(start_epoch, args.epochs):
        if order is None:
            order = list(range(n_train))
            rng.shuffle(order)
        for b in range(start_b, n_train - args.batch_size + 1, args.batch_size):
            idx = order[b:b + args.batch_size]
            prefix = PREFIXES[rng.randrange(2)]
            tn = torch.tensor(np.asarray(t_nat[idx], dtype=np.float32), device="cuda")
            lang = [pairs[i]["lang"] for i in idx]
            nat = [pairs[i]["native"] for i in idx]
            rom = [pairs[i]["roman"] for i in idx]
            mix = [code_mix(n, r, lexicon[g], rng, args.mix_p) for n, r, g in zip(nat, rom, lang)]
            # one fixed window per pair (window c of pair i is row 2i+c of bge_crops)
            ci = [(k, 2 * i + rng.randrange(2)) for k, i in enumerate(idx)]
            ci = [(k, r) for k, r in ci if crops[r]]
            tc = torch.tensor(np.asarray(t_crop[[r for _, r in ci]], dtype=np.float32), device="cuda")
            c_nat = [crops[r][0] for _, r in ci]
            c_rom = [crops[r][1] for _, r in ci]
            c_mix = [casual(code_mix(crops[r][0], crops[r][1], lexicon[lang[k]], rng, args.mix_p), rng, lang[k])
                     for k, r in ci]
            e_idx = rng.sample(range(n_eng), args.english_batch)
            te = torch.tensor(t_eng[e_idx], dtype=torch.float32, device="cuda")
            eng = [english[i] for i in e_idx]
            w_idx = [2 * i + rng.randrange(2) for i in e_idx]
            tw = torch.tensor(t_eng_win[w_idx], dtype=torch.float32, device="cuda")
            eng_win = [eng_windows[r] for r in w_idx]
            if web:
                wi = rng.sample(range(len(web)), args.web_batch)
                twp = torch.tensor(np.asarray(t_web[wi], dtype=np.float32), device="cuda")
                wwi = [2 * i + rng.randrange(2) for i in wi]
                tww = torch.tensor(np.asarray(t_web_win[wwi], dtype=np.float32), device="cuda")
            if par:
                pi = rng.sample(range(n_par), args.par_batch)
                tpe = torch.tensor(np.asarray(t_par_en[pi], dtype=np.float32), device="cuda")
            if e5_eng is not None:
                e5e = torch.tensor(e5_eng[e_idx], dtype=torch.float32, device="cuda")
                e5w = torch.tensor(e5_win[w_idx], dtype=torch.float32, device="cuda")
            eng_sim = blend(te @ te.T, e5e @ e5e.T if e5_eng is not None else None, args.en_e5_weight)
            win_sim = blend(tw @ te.T, e5w @ e5e.T if e5_eng is not None else None, args.en_e5_weight)
            tnn = tn @ tn.T  # teacher paragraph x paragraph
            tcn = tc @ tn.T  # teacher window x paragraph

            # (texts, projection target, teacher similarity rows, mask diagonal, compare against, store as):
            # student similarities are taken against the batch's own paragraphs (native or English), detached
            # after their view; None = against the view itself
            views = [
                (nat, tn, tnn, True, None, "nat"), (rom, tn, tnn, False, "nat", None),
                ([casual(r, rng, g) for r, g in zip(rom, lang)], tn, tnn, False, "nat", None),
                ([casual(m, rng, g) if rng.random() < 0.5 else m for m, g in zip(mix, lang)], tn, tnn, False, "nat", None),
                (c_nat, tc, tcn, False, "nat", None), (c_rom, tc, tcn, False, "nat", None),
                (c_mix, tc, tcn, False, "nat", None),
                (eng, te, eng_sim, True, None, "eng"), (eng_win, tw, win_sim, False, "eng", None),
            ]
            if par:  # rows: Indic sentence i vs English sentences j, teacher English x English (diagonal = 1)
                views += [([par[i]["en"] for i in pi], tpe, tpe @ tpe.T, True, None, "par"),
                          ([par[i]["native"] for i in pi], tpe, tpe @ tpe.T, False, "par", None)]
            if web:
                views += [([web[i] for i in wi], twp, twp @ twp.T, True, None, "web"),
                          ([web_win[r] for r in wwi], tww, tww @ twp.T, False, "web", None)]
            opt.zero_grad(set_to_none=True)
            loss, refs = 0.0, {}
            for texts, target, t_sim, diag, against, store in views:
                with torch.autocast("cuda", dtype=torch.float16):
                    s = embed(model, [prefix + x for x in texts])
                s = s.float()  # losses in fp32
                proj = (1 - F.cosine_similarity(head(s), target, dim=1)).mean()
                rel = row_pearson_loss(s @ (s if against is None else refs[against]).T, t_sim, diag)
                part = proj + args.rel_weight * rel
                scaler.scale(part).backward()
                if store:
                    refs[store] = s.detach()
                loss += part.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step == 50 and args.max_minutes:
                per_step = (time.time() - t0) / step
                evals = 60 * (steps // args.eval_every + 1)  # rough allowance for the periodic evaluations
                fit = int((args.max_minutes * 60 - evals) / per_step)
                if fit < plan["steps"]:
                    plan["steps"] = max(fit, warmup + 100)
                    print(f"time budget: {per_step:.2f}s/step -> {plan['steps']} of {steps} steps", flush=True)
            if step % args.log_every == 0:
                print(f"step {step}/{steps} loss {loss:.4f} ({(time.time() - t0) / (step - step0):.2f}s/step)",
                      flush=True)
            out_of_time = (args.max_minutes and (time.time() - t0) / 60 > args.max_minutes) or step >= plan["steps"]
            if step % args.eval_every == 0 or step == plan["steps"] or out_of_time:
                m = report(step)
                ok = m["roman_to_native_r1"] >= args.min_r1 and m["short_roman_to_native_r1"] >= args.min_short_r1
                parts = [m["bge_agreement"], m["bge_agreement_en"]] + ([m["par_en_to_native_r1"]] if par else [])
                score = sum(parts) / len(parts)
                if ok and score > best:
                    best = score
                    model.max_seq_length = 512  # save with e5's limit, not the training length
                    model.save(str(out_dir))
                    model.max_seq_length = args.max_len
                    (out_dir / "train_state.json").write_text(json.dumps({"step": step, **m, **vars(args)}, indent=1))
                    print(f"  saved (selection score {best:.4f})", flush=True)
                save_resume(epoch, b + args.batch_size, order)
            if (args.max_steps and step >= args.max_steps) or out_of_time:
                print(f"stopping at step {step} ({'time budget' if out_of_time else 'max steps'})", flush=True)
                resume_file.unlink(missing_ok=True)
                return
        order, start_b = None, 0
    resume_file.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="models/release/indic-e5-small")
    p.add_argument("--out", default="models/indic-e5-small-phaseB")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--rel-weight", type=float, default=1.0)
    p.add_argument("--mix-p", type=float, default=0.6)
    p.add_argument("--english-batch", type=int, default=64)
    p.add_argument("--pairs", default="pairs.jsonl", help="aligned pairs file in data/train")
    p.add_argument("--prefix", default="", help="teacher file prefix (precompute_bge.py --prefix)")
    p.add_argument("--web", default=None, help="native web paragraphs (jsonl) for native-only views")
    p.add_argument("--web-batch", type=int, default=64)
    p.add_argument("--parallel", default=None, help="English<->Indic pairs (jsonl) for cross-lingual views")
    p.add_argument("--par-batch", type=int, default=64)
    p.add_argument("--par-prefix", default=None, help="teacher file prefix for the parallel targets (default: --prefix)")
    p.add_argument("--par-dev", type=int, default=1000, help="parallel pairs held out for the dev metric")
    p.add_argument("--en-e5-weight", type=float, default=0.0,
                   help="weight of multilingual-e5-small in the English similarity targets (0 = bge-m3 only)")
    p.add_argument("--english-dev", type=int, default=1000, help="English paragraphs held out for the dev metric")
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0, help="stop (after a final eval/save) past this budget")
    p.add_argument("--min-r1", type=float, default=0.97, help="dev roman->native R@1 a checkpoint must keep")
    p.add_argument("--min-short-r1", type=float, default=0.88, help="dev short-window R@1 a checkpoint must keep")
    train(p.parse_args())


if __name__ == "__main__":
    main()

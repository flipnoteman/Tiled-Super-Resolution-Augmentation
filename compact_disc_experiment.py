"""Tile detectors for the x2 residual ESPCN: compact RGB discriminator vs Sobel on LR RGB.

Re-creates the artifacts that the notebook's Phase 3 results reader expects (see "Reproducing the artifacts"
in experiment.ipynb). The original script was not in the repository, so this is a reconstruction from the
notebook's reader code and the training cells kept at commit dc03724. Same data, split, labels and training
recipe as there:

  labels    per-tile MSE (32x32 HR tiles) of the 8-bit residual ESPCN output vs the 640x480 frame;
            a tile is poor if its error is above the 80th percentile of all training tiles
  compact   CompactTileDiscriminator(in_ch=3, tile_lr=16), 7,177 params, BCE with pos_weight 4, Adam 1e-3,
            cosine schedule, 30 epochs, batch 8, random horizontal flip, best validation AP kept, seed 0
  sobel     mean Sobel magnitude of LR luma per tile (no training)
  budget    exactly 60 of 300 tiles flagged per frame
  CIs       moving-block bootstrap over test frames, 10-frame blocks, stratified by game, 1000 resamples, seed 0
  latency   CUDA, FP32 (+ FP16 autocast rows, unused by the reader), 1x3x240x320 input on device, cuDNN benchmark,
            50 warm-up rounds, 1000 frames per method, methods interleaved in rotating order, synced timing,
            each call = score + top-60 indices

Outputs (never the historical archive):
  results/<out-tag>/      summary_x2.json, bootstrap_x2_test.json, perframe_<method>.csv, test_scores_x2.npz,
                          latency_x2.csv, latency_raw_x2.npz, history_compact_rgb.json, label_check.json,
                          reuse_check.json, run_x2.log
  checkpoints/<out-tag>/  compact_rgb_x2.pt
  checkpoints/            tile_err_espcn_color_x2_blocks_{train,val,test}.pt (label cache, shared)

Usage (from the project root):
  python compact_disc_experiment.py --selftest              # quick checks, writes nothing
  python compact_disc_experiment.py                         # train + eval + latency
  python compact_disc_experiment.py --stages eval latency   # reuse checkpoints/<out-tag>/
  python compact_disc_experiment.py --stages eval latency --compact-ckpt-dir checkpoints/compact_disc
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

import discriminator as disc
import espcn
import sr_data

SCALE = 2
TILE, TILE_LR = 32, 16
POOR_FRAC = 0.2
K = 60                       # tiles flagged per frame (top 20% of 300)
DEFAULT_METHODS = ["sobel_color", "compact_rgb"]
ARCHIVE_TAG = "compact_disc"
N_BOOT, BLOCK, BOOT_SEED = 1000, 10, 0
LAT_WARMUP, LAT_FRAMES = 50, 1000

RES = Path("results")
CKPT = Path("checkpoints")


###### Logging ########
class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


def log(*a):
    print(*a, flush=True)


###### Data ########
def load_lr_rgb(game, n):
    return TF.to_tensor(Image.open(sr_data.RAW / f"{game}{sr_data.LR_RES}" / f"frame{n}.sim.ppm").convert("RGB"))


class LazyLR:
    """LR frames of a split, read from disk on demand (nothing is preloaded, so memory stays low).
    Indexing with an int, slice, list or index tensor returns a uint8 batch (B, 3, 240, 320)."""
    def __init__(self, pairs):
        self.pairs = list(pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            idx = range(*idx.indices(len(self.pairs)))
        elif isinstance(idx, torch.Tensor):
            idx = idx.tolist()
        elif isinstance(idx, int):
            idx = [idx]
        return torch.stack([self._load(*self.pairs[i]) for i in idx])

    @staticmethod
    def _load(g, n):
        img = Image.open(sr_data.RAW / f"{g}{sr_data.LR_RES}" / f"frame{n}.sim.ppm").convert("RGB")
        return torch.from_numpy(np.array(img)).permute(2, 0, 1)


def load_lr_u8(pairs):
    return LazyLR(pairs)


def u8_to_float(x):
    return x.float() / 255.0      # identical to TF.to_tensor on the same 8-bit pixels


###### Labels ########
def load_espcn(device):
    model = espcn.ESPCN(upscale_factor=SCALE, in_channels=3).to(device)
    ckpt = CKPT / f"espcn_color_x{SCALE}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"{ckpt} is missing: run Phase 2 of experiment.ipynb first")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def compute_tile_errors(pairs, sr_model, device):
    frames = sr_data.SRFrames(pairs, use_features=False)
    errs = []
    for i in range(len(frames)):
        lr, hr = frames[i]
        sr = sr_data.quantize(sr_model(lr[None].to(device)))
        errs.append(disc.tile_error(sr, hr[None].to(device), TILE)[0].cpu())
        if (i + 1) % 500 == 0:
            log(f"    {i + 1}/{len(frames)} frames")
    return torch.stack(errs)


def get_labels(splits, device, out_dir):
    """Per-tile errors for every split, cached in checkpoints/. A cached file is only reused after a fresh
    ESPCN pass on a sample of its frames reproduces it (label_check.json)."""
    sr_model = load_espcn(device)
    errs, check = {}, {}
    for name, pairs in splits.items():
        cache = CKPT / f"tile_err_espcn_color_x{SCALE}_{sr_data.SPLIT}_{name}.pt"
        e = torch.load(cache, weights_only=True) if cache.is_file() else None
        if e is not None and len(e) == len(pairs):
            idx = np.linspace(0, len(pairs) - 1, min(20, len(pairs))).astype(int)
            fresh = compute_tile_errors([pairs[i] for i in idx], sr_model, device)
            diff = float((fresh - e[idx]).abs().max())
            ok = diff < 1e-6
            check[name] = {"cache": str(cache), "frames_checked": len(idx), "max_abs_diff": diff, "reused": ok}
            if ok:
                log(f"  labels {name}: reused {cache} (max diff {diff:.2e} on {len(idx)} frames)")
                errs[name] = e
                continue
            log(f"  labels {name}: cache does not match the current ESPCN (max diff {diff:.2e}); recomputing")
        log(f"  labels {name}: computing {len(pairs)} frames")
        e = compute_tile_errors(pairs, sr_model, device)
        CKPT.mkdir(exist_ok=True)
        torch.save(e, cache)
        check.setdefault(name, {"cache": str(cache), "reused": False})
        errs[name] = e
    (out_dir / "label_check.json").write_text(json.dumps(check, indent=2))
    return errs


###### Detectors ########
def make_compact():
    return disc.CompactTileDiscriminator(in_ch=3, tile_lr=TILE_LR)


def sobel_scores(x):
    return disc.sobel_tile_scores(disc.luma(x[:, :3]), TILE_LR)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def score_frames(fn, lr_u8, device, batch=16):
    out = []
    for i in range(0, len(lr_u8), batch):
        out.append(fn(u8_to_float(lr_u8[i:i + batch]).to(device)).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def train_compact(lr_train, err_train, lr_val, err_val, thresh, device, ckpt, epochs=30, lr=1e-3, batch=8):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    model = make_compact().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - POOR_FRAC) / POOR_FRAC, device=device))
    history = {"epoch": [], "loss": [], "val_auroc": [], "val_ap": []}
    best, t0 = -np.inf, time.time()
    n = len(lr_train)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = torch.randperm(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, e = u8_to_float(lr_train[idx]), err_train[idx]
            flip = torch.tensor([random.random() < 0.5 for _ in range(len(idx))])
            x[flip], e[flip] = x[flip].flip(-1), e[flip].flip(-1)
            x, poor = x.to(device), (e > thresh).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), poor)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        model.eval()
        s_val = score_frames(model, lr_val, device)
        m = disc.detection_metrics(s_val, err_val.numpy(), thresh, POOR_FRAC)
        for k, v in (("epoch", epoch), ("loss", total / n), ("val_auroc", m["auroc"]), ("val_ap", m["ap"])):
            history[k].append(v)
        mark = ""
        if m["ap"] > best:
            best, mark = m["ap"], " *"
            torch.save(model.state_dict(), ckpt)
        log(f"  epoch {epoch:3d} | loss {total / n:.4f} | val AUROC {m['auroc']:.3f} AP {m['ap']:.3f}{mark} "
            f"| {(time.time() - t0) / 60:.1f} min")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    log(f"  best val AP {best:.4f} -> {ckpt}")
    return model.eval(), history


def find_compact_ckpt(d):
    d = Path(d)
    for name in (f"compact_rgb_x{SCALE}.pt", "compact_rgb.pt", f"compact_rgb_espcn_color_x{SCALE}.pt"):
        if (d / name).is_file():
            return d / name
    hits = sorted(p for p in d.glob("*compact_rgb*.pt") if "rgbg" not in p.name)
    if not hits:
        raise FileNotFoundError(f"no compact RGB checkpoint (compact_rgb*.pt) in {d}")
    return hits[0]


###### Metrics ########
def top_k(scores):
    """(N, rows, cols) -> (N, K) indices of each frame's K highest scores. Stable sort, so ties go to the
    lower tile index; this is the order the notebook's reader re-derives from test_scores_x2.npz."""
    return np.argsort(-scores.reshape(len(scores), -1), axis=1, kind="stable")[:, :K]


def group_metrics(scores, errors, thresh):
    """scores, errors: (N, rows, cols) float32 for one group of frames."""
    e64 = errors.reshape(len(errors), -1).astype(np.float64)
    poor = e64 > thresh
    top = top_k(scores)
    ef = np.take_along_axis(e64, top, axis=1).sum(1)
    et = e64.sum(1)
    pf = np.take_along_axis(poor, top, axis=1).sum(1)
    base = disc.detection_metrics(scores, errors, thresh, POOR_FRAC)   # pooled; global top-20% threshold
    return {
        "frames": int(len(scores)),
        "poor_rate": float(poor.mean()),
        "ap": base["ap"], "auroc": base["auroc"], "spearman": base["spearman"],
        "err_captured_at60_pooled": float(ef.sum() / et.sum()),
        "err_captured_at60_frame_mean": float(np.mean(ef / np.maximum(et, 1e-12))),
        "precision_at60": float(pf.sum() / (K * len(scores))),
        "recall_at60": float(pf.sum() / max(poor.sum(), 1)),
        "global20_err_captured": base["err_captured"],
        "global20_precision": base["precision"],
        "global20_recall": base["recall"],
    }, ef, et, pf


def block_bootstrap(games, n_boot=N_BOOT, block=BLOCK, seed=BOOT_SEED):
    """Moving-block bootstrap over frames, stratified by game. Same scheme and RNG sequence as the notebook's
    block_resamples, so the reader reproduces these CIs exactly."""
    rng = np.random.default_rng(seed)
    by_game = [np.flatnonzero(games == g) for g in np.unique(games)]
    for _ in range(n_boot):
        parts = []
        for ids in by_game:
            starts = rng.integers(0, len(ids) - block + 1, size=int(np.ceil(len(ids) / block)))
            parts.append(np.concatenate([ids[s:s + block] for s in starts])[:len(ids)])
        yield np.concatenate(parts)


def bootstrap(scores, errors, games, perframe, thresh, methods):
    poor = errors > thresh
    stats = {m: {"ap": [], "auroc": [], "err60": []} for m in methods}
    for sample in block_bootstrap(games):
        lab = poor[sample].ravel()
        for m in methods:
            s = scores[m][sample].ravel()
            stats[m]["ap"].append(disc.average_precision(s, lab))
            stats[m]["auroc"].append(disc.auroc(s, lab))
            stats[m]["err60"].append(perframe[m]["ef"][sample].sum() / perframe[m]["et"][sample].sum())
    ci = lambda a: [float(v) for v in np.percentile(a, [2.5, 97.5])]
    out = {"n_boot": N_BOOT, "block_frames": BLOCK, "seed": BOOT_SEED, "stratified_by": "game",
           "per_method": {m: {k: ci(v) for k, v in st.items()} for m, st in stats.items()}, "paired_diff": {}}
    point = {m: {"ap": disc.average_precision(scores[m].ravel(), poor.ravel()),
                 "auroc": disc.auroc(scores[m].ravel(), poor.ravel()),
                 "err60": perframe[m]["ef"].sum() / perframe[m]["et"].sum()} for m in methods}
    if "compact_rgb" in methods:
        for m in methods:
            if m == "compact_rgb":
                continue
            d = {}
            for k in ("ap", "auroc", "err60"):
                diffs = np.array(stats["compact_rgb"][k]) - np.array(stats[m][k])
                d[k] = {"mean": float(point["compact_rgb"][k] - point[m][k]),   # test-set point estimate
                        "boot_mean": float(diffs.mean()), "ci95": ci(diffs),
                        "share_positive": float((diffs > 0).mean())}
            out["paired_diff"][f"compact_rgb - {m}"] = d
    return out


###### Stages ########
def stage_eval(methods, splits, errs, thresh, models, device, out_dir, history):
    test_pairs = splits["test"]
    games = np.array([g for g, _ in test_pairs])
    frames = np.array([n for _, n in test_pairs])
    errors = errs["test"].numpy().astype(np.float32)
    lr_test, lr_val = load_lr_u8(test_pairs), load_lr_u8(splits["val"])
    fns = {"sobel_color": sobel_scores, "compact_rgb": models.get("compact_rgb")}

    scores, perframe, summary_methods = {}, {}, {}
    for m in methods:
        s = score_frames(fns[m], lr_test, device)
        scores[m] = s
        sv = score_frames(fns[m], lr_val, device)
        val = disc.detection_metrics(sv, errs["val"].numpy(), thresh, POOR_FRAC)
        test = {}
        for g in ["all", *sr_data.GAMES]:
            sel = np.ones(len(games), bool) if g == "all" else games == g
            test[g], ef, et, pf = group_metrics(s[sel], errors[sel], thresh)
            if g == "all":
                perframe[m] = {"ef": ef, "et": et, "pf": pf}
        summary_methods[m] = {
            "params": 0 if m == "sobel_color" else n_params(models[m]),
            "input_channels": 3, "input": "LR RGB (luma)" if m == "sobel_color" else "LR RGB",
            "val_ap": val["ap"], "val_auroc": val["auroc"], "test": test,
        }
        with open(out_dir / f"perframe_{m}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["game", "frame", "err_flagged60", "err_total", "poor_flagged60", "err_share60"])
            for i in range(len(games)):
                w.writerow([games[i], int(frames[i]), repr(float(perframe[m]["ef"][i])),
                            repr(float(perframe[m]["et"][i])), int(perframe[m]["pf"][i]),
                            repr(float(perframe[m]["ef"][i] / max(perframe[m]["et"][i], 1e-12)))])
        t = test["all"]
        log(f"  {m:12s} AP {t['ap']:.4f} AUROC {t['auroc']:.4f} err@60 pooled {t['err_captured_at60_pooled']:.4f} "
            f"(val AP {val['ap']:.4f})")

    np.savez(out_dir / f"test_scores_x{SCALE}.npz", errors=errors, games=games, frames=frames,
             **{m: scores[m] for m in methods})

    log("  bootstrap (1000 resamples)...")
    boot = bootstrap(scores, errors, games, perframe, thresh, methods)
    (out_dir / f"bootstrap_x{SCALE}_test.json").write_text(json.dumps(boot, indent=2))

    # Sobel needs no training, so it must reproduce the notebook's saved Phase 3 numbers on the same labels
    ref_path = RES / f"tiledetect_espcn_color_x{SCALE}_{sr_data.SPLIT}.csv"
    reuse = {"reference": str(ref_path)}
    if ref_path.is_file() and "sobel_color" in methods:
        ref = {r["game"]: r for r in csv.DictReader(open(ref_path)) if r["detector"] == "sobel_color"}
        rows = {}
        for g, r in ref.items():
            sel = np.ones(len(games), bool) if g == "all" else games == g
            mine = disc.detection_metrics(scores["sobel_color"][sel], errors[sel], thresh, POOR_FRAC)
            rows[g] = {k: {"saved": float(r[k]), "now": mine[k]} for k in ("auroc", "ap")}
        worst = max(abs(v["saved"] - v["now"]) for g in rows.values() for v in g.values())
        reuse.update({"sobel_color": rows, "max_abs_diff": worst, "ok": worst < 1e-4})
        log(f"  reuse check: Sobel vs {ref_path.name}, max |diff| {worst:.2e} -> {'OK' if worst < 1e-4 else 'MISMATCH'}")
        if worst >= 1e-4:
            log("  WARNING: the labels differ from the notebook's Phase 3 run (different ESPCN weights or data)")
    else:
        reuse["ok"] = None
        log(f"  reuse check skipped ({ref_path} not found)")
    (out_dir / "reuse_check.json").write_text(json.dumps(reuse, indent=2))

    summary = {
        "scale": SCALE, "split": sr_data.SPLIT, "target_sr": "espcn_color", "methods_run": methods,
        "poor_frac": POOR_FRAC, "poor_thresh": thresh, "k_per_frame": K, "tiles_per_frame": int(errors[0].size),
        "tile_hr": TILE, "tile_lr": TILE_LR,
        "train_frames": len(splits["train"]), "val_frames": len(splits["val"]), "test_frames": len(test_pairs),
        "top_k_rule": "per frame, np.argsort(-score, kind='stable')[:60] (ties -> lower tile index)",
        "methods": summary_methods,
    }
    if history:
        summary["compact_rgb_history"] = "history_compact_rgb.json"
    old = out_dir / f"summary_x{SCALE}.json"
    if old.is_file():   # keep an earlier latency stage's results
        prev = json.loads(old.read_text())
        if "latency" in prev:
            summary["latency"] = prev["latency"]
    old.write_text(json.dumps(summary, indent=2))
    log(f"  -> {out_dir}")


def stage_latency(methods, models, splits, out_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("the latency stage needs CUDA")
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    # 64 test frames spread evenly over the whole test split, so every game is timed (round r uses frame r mod 64)
    test = splits["test"]
    lat_idx = np.linspace(0, len(test) - 1, min(64, len(test))).round().astype(int)
    lat_pairs = [test[i] for i in lat_idx]
    frames = [load_lr_rgb(*p)[None].to(dev) for p in lat_pairs]
    lat_games = {g: sum(1 for gg, _ in lat_pairs if gg == g) for g in sr_data.GAMES}
    log(f"  timing frames: {len(frames)} evenly spaced test frames, per game {lat_games}")
    nets = {m: models[m].to(dev).eval() for m in methods if m != "sobel_color"}

    def make(m, half):
        score = sobel_scores if m == "sobel_color" else nets[m]

        def fn(x):
            if half:
                with torch.autocast("cuda", dtype=torch.float16):
                    s = score(x)
            else:
                s = score(x)
            return s.flatten(1).topk(K, dim=1).indices
        return fn

    def sync():
        torch.cuda.synchronize(dev)

    rows, raw = [], {}
    for precision in ("fp32", "fp16"):
        fns = {m: make(m, precision == "fp16") for m in methods}
        times = {m: [] for m in methods}
        with torch.no_grad():
            for r in range(LAT_WARMUP + LAT_FRAMES):
                x = frames[r % len(frames)]
                order = methods[r % len(methods):] + methods[:r % len(methods)]   # rotating order
                for m in order:
                    sync()
                    t0 = time.perf_counter()
                    fns[m](x)
                    sync()
                    if r >= LAT_WARMUP:
                        times[m].append((time.perf_counter() - t0) * 1000)
        for m in methods:
            t = np.array(times[m])
            raw[f"{precision}/{m}"] = t
            rows.append({"device": "cuda", "precision": precision, "method": m, "frames": len(t),
                         "mean_ms": t.mean(), "p50_ms": np.percentile(t, 50), "p95_ms": np.percentile(t, 95),
                         "p99_ms": np.percentile(t, 99), "max_ms": t.max(), "std_ms": t.std()})
            log(f"  {precision} {m:12s} p50 {rows[-1]['p50_ms']:.3f} p95 {rows[-1]['p95_ms']:.3f} "
                f"p99 {rows[-1]['p99_ms']:.3f} ms")

    with open(out_dir / f"latency_x{SCALE}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                    for r in rows)
    np.savez(out_dir / f"latency_raw_x{SCALE}.npz", **raw)

    meta = {"gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__,
            "cudnn_benchmark": True, "tf32_conv": bool(torch.backends.cudnn.allow_tf32),
            "includes": "scoring + top-60 tile indices; excludes SR, rendering and host-device transfers",
            "input": "1x3x240x320 float32 on device", "interleaved": True, "order": "rotating",
            "warmup_rounds": LAT_WARMUP, "timed_frames": LAT_FRAMES, "methods_interleaved": methods,
            "frame_pool": f"{len(frames)} test frames evenly spaced over the test split, cycled (round r -> r mod {len(frames)})",
            "frame_pool_per_game": lat_games, "frame_pool_ids": [[g, int(n)] for g, n in lat_pairs]}
    summ_path = out_dir / f"summary_x{SCALE}.json"
    summ = json.loads(summ_path.read_text()) if summ_path.is_file() else {}
    summ["latency"] = {"meta": meta, "rows": [{k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                               for k, v in r.items()} for r in rows]}
    summ_path.write_text(json.dumps(summ, indent=2))
    if "methods" not in summ:
        log("  note: no eval results in summary yet; run the eval stage too")


###### Self-test ########
def selftest():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 240, 320)
    m = make_compact()
    assert n_params(m) == 7177, n_params(m)
    assert tuple(m(x).shape) == (2, 15, 20) and tuple(sobel_scores(x).shape) == (2, 15, 20)
    try:
        m(torch.rand(1, 6, 240, 320)); raise AssertionError("6-channel input accepted")
    except AssertionError as e:
        assert "expected 3" in str(e)
    # top-60 metric on a known case: scores equal to errors capture the 60 largest
    rng = np.random.default_rng(0)
    e = rng.random((5, 15, 20)).astype(np.float32)
    g, ef, et, _ = group_metrics(e.copy(), e, 0.8)
    flat = np.sort(e.reshape(5, -1).astype(np.float64), axis=1)[:, ::-1]
    assert np.allclose(ef, flat[:, :K].sum(1)) and np.allclose(et, flat.sum(1))
    assert abs(g["auroc"] - 1) < 1e-12 and abs(g["ap"] - 1) < 1e-12
    g2, *_ = group_metrics(-e, e, 0.8)
    assert g2["precision_at60"] == 0.0
    # constant scores: stable ties pick the first 60 tiles
    assert (top_k(np.zeros((1, 15, 20), np.float32))[0] == np.arange(K)).all()
    # bootstrap shapes
    games = np.array(["a"] * 30 + ["b"] * 25)
    s = next(block_bootstrap(games))
    assert len(s) == 55 and set(s[:30]) <= set(range(30)) and set(s[30:]) <= set(range(30, 55))
    assert ARCHIVE_TAG not in DEFAULT_METHODS
    print("selftest passed: 7,177-parameter compact RGB, (15, 20) score maps, top-60 metric, bootstrap, input checks")


###### Main ########
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["train", "eval", "latency"], choices=["train", "eval", "latency"])
    ap.add_argument("--out-tag", default="compact_rgb_sobel")
    ap.add_argument("--compact-ckpt-dir", default=None, help="load compact RGB weights from here (read-only)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--benchmark", default="default", choices=["default", "full"])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.benchmark == "full":
        sys.exit("--benchmark full (the five-method historical run) is not part of this reconstruction")
    if args.out_tag == ARCHIVE_TAG:
        sys.exit(f"--out-tag {ARCHIVE_TAG} is the historical archive and is never written")
    if "train" in args.stages and args.compact_ckpt_dir:
        sys.exit("--compact-ckpt-dir reuses existing weights; drop 'train' from --stages")

    out_dir, ck_dir = RES / args.out_tag, CKPT / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / f"run_x{SCALE}.log")
    log(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | {' '.join(sys.argv)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device:", torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    sr_data.RAW = sr_data.dataset_path()
    splits = sr_data.make_splits()
    log("frames:", {k: len(v) for k, v in splits.items()})
    methods = list(DEFAULT_METHODS)

    log("labels")
    errs = get_labels(splits, device, out_dir)
    thresh = float(torch.quantile(errs["train"].flatten(), 1 - POOR_FRAC))
    log(f"  poor tile: MSE > {thresh:.6f} | test poor rate {(errs['test'] > thresh).float().mean():.3f}")

    models, history = {}, None
    ckpt = ck_dir / f"compact_rgb_x{SCALE}.pt"
    if "train" in args.stages:
        log(f"train compact_rgb ({args.epochs} epochs)")
        lr_train, lr_val = load_lr_u8(splits["train"]), load_lr_u8(splits["val"])
        models["compact_rgb"], history = train_compact(lr_train, errs["train"].clone(), lr_val, errs["val"],
                                                       thresh, device, ckpt, epochs=args.epochs)
        (out_dir / "history_compact_rgb.json").write_text(json.dumps(history, indent=2))
        del lr_train, lr_val
    else:
        src = find_compact_ckpt(args.compact_ckpt_dir) if args.compact_ckpt_dir else ckpt
        if not Path(src).is_file():
            sys.exit(f"{src} not found: run with the train stage first")
        m = make_compact().to(device)
        m.load_state_dict(torch.load(src, map_location=device, weights_only=True))
        models["compact_rgb"] = m.eval()
        log(f"loaded compact_rgb from {src}")

    if "eval" in args.stages:
        log("eval (test split)")
        stage_eval(methods, splits, errs, thresh, models, device, out_dir, history)
    if "latency" in args.stages:
        log("latency (GPU, interleaved)")
        stage_latency(methods, models, splits, out_dir)
    log("done")


if __name__ == "__main__":
    main()

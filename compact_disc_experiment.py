"""Compact tile discriminator experiment, run headless (outside the notebook).

Question: can a ~7k-parameter discriminator that works at 1/4 resolution (discriminator.CompactTileDiscriminator)
keep the detection quality of the notebook's large discriminators while being cheap enough to run every frame?

Replicates experiment.ipynb exactly where it matters:
  - data/split: cells 4, 7, 8 (via sr_data: blocks split, 80/10/10, GAP 20)
  - labels: cell 18. Per-tile MSE of the residual ESPCN checkpoint (checkpoints/espcn_color_x2.pt, 8-bit output),
    read from the notebook's cache checkpoints/tile_err_espcn_color_x2_blocks_<split>.pt if present and fresh
    (verified against a recomputation, see --verify-labels), otherwise recomputed (see load_labels). Poor = error > 80th percentile of train tiles (POOR_FRAC 0.2).
  - objective/selection: cell 19. BCEWithLogits, pos_weight 4, Adam 1e-3, cosine, 30 epochs, batch 8,
    horizontal-flip augmentation, checkpoint with best validation AP. Seed 0 (torch + random) before building.

Benchmarks (--benchmark):
  default  (the study path)    sobel_color + compact_rgb only. Needs no large checkpoint and never trains,
                               tests, times or compares a large or G-buffer model.
  full     (historical, opt-in) all five methods below, as in the archived run in results/compact_disc/.

Methods:
  sobel_color        mean Sobel magnitude of LR luma per tile (no training, in both benchmarks)
  compact_rgb        CompactTileDiscriminator, in_ch 3 (colour)                trained here (both benchmarks)
  compact_rgbg       CompactTileDiscriminator, in_ch 6 (colour + G-buffer)     trained here (full only)
  large_rgb          notebook TileDiscriminator(width 45), checkpoints/disc_color_espcn_color_x2.pt (read-only, full only)
  large_dual         notebook DualTileDiscriminator(width 32), checkpoints/disc_espcn_color_x2.pt (read-only, full only)
In the full benchmark the two large checkpoints are only reused if they load strictly AND reproduce the notebook's
saved test metrics (results/tiledetect_espcn_color_x2_blocks.csv); otherwise the run stops and says so. Sobel is
checked against the same CSV in both benchmarks (it has no checkpoint, so this only checks labels and data).

Metrics: AUROC, AP, Spearman (pooled + per game); at a FIXED budget of exactly K=60 tiles in every frame (top 20% of the 300 tiles,
torch.topk as in the notebook's latency `flag`): precision, recall and error captured (pooled = sum of flagged
error / sum of all error; also the mean of per-frame ratios); the global top-20% numbers use one pooled threshold
instead (frames get unequal flag counts) and are reported separately; moving-block bootstrap CIs over test frames.
Latency: warmed GPU, every method scores a frame AND selects its top 60 tiles, all in the same precision
(fp32; fp16 autocast reported separately), methods interleaved frame by frame in a rotating order.

Outputs (nothing outside these namespaces is written). <out> is --out-tag, default "compact_rgb_sobel" for the
default benchmark and "compact_disc_full" for --benchmark full:
  checkpoints/<out>/<name>_espcn_color_x2.pt
  checkpoints/<out>/tile_err_espcn_color_x2_blocks_<split>.pt   (labels, only when the notebook cache is missing/stale)
  results/<out>/  method_<name>.json, perframe_<name>.csv, history_<name>.json, label_check.json,
                  reuse_check.json, detection_x2_test.csv, bootstrap_x2_test.json,
                  latency_x2.csv, latency_raw_x2.npz, summary_x2.json, (log written by the caller)
The historical archive results/compact_disc/ + checkpoints/compact_disc/ (the original five-method run that the
notebook's historical appendix reads) is read-only: --out-tag compact_disc is refused, so no run can overwrite it.
To re-evaluate the archived compact RGB weights without retraining, pass
--compact-ckpt-dir checkpoints/compact_disc (read-only) with --stages eval latency.

Usage:  python compact_disc_experiment.py --selftest                       # no dataset, writes nothing
        python compact_disc_experiment.py                                  # default: train compact RGB, eval + latency
        python compact_disc_experiment.py --stages eval latency            # reuse checkpoints/compact_rgb_sobel/
        python compact_disc_experiment.py --stages eval latency --compact-ckpt-dir checkpoints/compact_disc
        python compact_disc_experiment.py --benchmark full                 # historical 5-method benchmark (opt-in)
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

import discriminator as disc
import espcn
import sr_data as sd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCALE, SPLIT = sd.SCALE, sd.SPLIT
TILE = 32                     # notebook TILE_HR[2]
TILE_LR = TILE // SCALE       # 16
TARGET_SR = "espcn_color"
POOR_FRAC = 0.2
DISC_BATCH = 8
TILES_PER_FRAME = (240 // TILE_LR) * (320 // TILE_LR)   # 15 x 20 = 300
K_FLAG = int(round(POOR_FRAC * TILES_PER_FRAME))          # 60, same rule as notebook cell 24
assert K_FLAG == 60

ARCHIVE_TAG = "compact_disc"      # historical five-method run: read-only, never written by this script
BENCHMARKS = {                     # benchmark -> (methods in report order, default output namespace)
    "default": (["sobel_color", "compact_rgb"], "compact_rgb_sobel"),
    "full": (["sobel_color", "compact_rgb", "large_rgb", "compact_rgbg", "large_dual"], "compact_disc_full"),
}
NB_CKPT = Path("checkpoints")
# Set by configure(); module defaults correspond to the default benchmark
METHODS, OUT_TAG = BENCHMARKS["default"]
CKPT_DIR = Path("checkpoints") / OUT_TAG
RES_DIR = Path("results") / OUT_TAG
COMPACT_SRC = CKPT_DIR             # where eval/latency load compact weights from (may be read-only)

COMPACT_ALL = {"compact_rgb": 3, "compact_rgbg": 6}       # name -> input channels
LARGE_ALL = ("large_rgb", "large_dual")
COMPACT = {"compact_rgb": 3}                              # compact models in the active benchmark


def configure(benchmark="default", out_tag=None, compact_ckpt_dir=None):
    """Select the method set and output namespace. Refuses to write into the historical archive."""
    global METHODS, OUT_TAG, CKPT_DIR, RES_DIR, COMPACT, COMPACT_SRC
    methods, default_tag = BENCHMARKS[benchmark]
    tag = out_tag or default_tag
    if Path(tag).name != tag or tag in ("", ".", ".."):
        raise ValueError(f"--out-tag must be a plain directory name, got {tag!r}")
    if tag == ARCHIVE_TAG:
        raise ValueError(f"results/{ARCHIVE_TAG}/ and checkpoints/{ARCHIVE_TAG}/ are the historical archive and are "
                         f"read-only; choose another --out-tag (default {default_tag!r})")
    METHODS, OUT_TAG = list(methods), tag
    CKPT_DIR, RES_DIR = Path("checkpoints") / tag, Path("results") / tag
    COMPACT = {m: COMPACT_ALL[m] for m in methods if m in COMPACT_ALL}
    COMPACT_SRC = Path(compact_ckpt_dir) if compact_ckpt_dir else CKPT_DIR
    return METHODS


def log(*a):
    print(*a, flush=True)


###### Data (notebook cells 18-19) ########
def load_lr(game, n):
    lr = TF.to_tensor(Image.open(sd.RAW / f"{game}{sd.LR_RES}" / f"frame{n}.sim.ppm").convert("RGB"))
    feat = np.asarray(Image.open(sd.PROC / f"{game}{sd.LR_RES}" / f"feature{n}.bmp").convert("RGB"))
    return torch.cat([lr, sd.gbuffer(feat)], dim=0)


class TileErrorFrames(Dataset):
    def __init__(self, pairs, errors, augment=False):
        assert len(pairs) == len(errors)
        self.pairs, self.errors, self.augment = pairs, errors, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        x, e = load_lr(*self.pairs[i]), self.errors[i]
        if self.augment and random.random() < 0.5:
            x, e = x.flip(-1), e.flip(-1)
        return x, e


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_labels(model, pairs):
    """Per-tile MSE of the 8-bit ESPCN output, exactly as the notebook's cell 18 cache: (N, 15, 20)."""
    frames = sd.SRFrames(pairs, use_features=True)
    fresh = []
    with torch.no_grad():
        for i in range(len(frames)):
            lr, hr = frames[i]
            sr = sd.quantize(model(lr[None, :3].to(device)))
            fresh.append(disc.tile_error(sr, hr[None].to(device), TILE)[0].cpu())
    return torch.stack(fresh)


def load_labels(splits, verify):
    """Per-tile error labels. Source per split, first that is valid: the notebook's cache checkpoints/tile_err_*.pt
    (newer than the ESPCN checkpoint, right length), then this script's own cache CKPT_DIR/tile_err_*.pt (tagged
    with the ESPCN checkpoint's sha256 and the frame list), else recomputed from the ESPCN checkpoint and saved
    to CKPT_DIR (a fresh checkout has no notebook cache: nothing in the repo writes it any more).
    Cached splits listed in `verify` are checked against a fresh recomputation."""
    sr_ckpt = NB_CKPT / f"{TARGET_SR}_x{SCALE}.pt"
    if not sr_ckpt.exists():
        raise FileNotFoundError(f"{sr_ckpt} not found: run the notebook's Phase 1-2 (trains the colour ESPCN) first")
    sr_hash = _sha256(sr_ckpt)
    errs, check = {}, {"sr_checkpoint": str(sr_ckpt), "sr_sha256": sr_hash, "label_source": {}}
    model = None

    def sr_model():
        nonlocal model
        if model is None:
            model = espcn.ESPCN(upscale_factor=SCALE, in_channels=3).to(device)
            model.load_state_dict(torch.load(sr_ckpt, weights_only=True)); model.eval()
        return model

    for name, pairs in splits.items():
        fname = f"tile_err_{TARGET_SR}_x{SCALE}_{SPLIT}_{name}.pt"
        nb_cache, own_cache = NB_CKPT / fname, CKPT_DIR / fname
        key = [[g, int(n)] for g, n in pairs]
        e, src = None, None
        if nb_cache.exists():
            if nb_cache.stat().st_mtime <= sr_ckpt.stat().st_mtime:
                log(f"{nb_cache} is older than {sr_ckpt} (stale), not used")
            else:
                e = torch.load(nb_cache, weights_only=True)
                if len(e) == len(pairs) and tuple(e.shape[1:]) == (15, 20):
                    src = "notebook_cache"
                else:
                    log(f"{nb_cache} has shape {tuple(e.shape)} for {len(pairs)} frames, not used"); e = None
        if e is None and own_cache.exists():
            d = torch.load(own_cache, weights_only=True)
            if d.get("sr_sha256") == sr_hash and d.get("pairs") == key:
                e, src = d["errors"], "script_cache"
        if e is None:
            log(f"computing {name} labels from {sr_ckpt} ({len(pairs)} frames) -> {own_cache}")
            e, src = compute_labels(sr_model(), pairs), "computed"
            own_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"errors": e, "sr_sha256": sr_hash, "pairs": key}, own_cache)
        errs[name] = e
        check["label_source"][name] = src
    for name in verify or ():
        if check["label_source"][name] != "computed":   # a recomputation would be compared with itself
            fresh = compute_labels(sr_model(), splits[name])
            d = (fresh - errs[name]).abs()
            check[name] = {"frames": len(fresh), "max_abs_diff": d.max().item(),
                           "max_rel_diff": (d / errs[name].clamp_min(1e-8)).max().item()}
            log(f"label check {name}: {check[name]}")
            assert d.max().item() < 1e-5, f"cached labels for {name} don't match the ESPCN checkpoint"
    return errs, check


###### Training (notebook cell 19) ########
@torch.no_grad()
def tile_scores(score_fn, loader):
    s, e = [], []
    for x, err in loader:
        s.append(score_fn(x.to(device)).float().cpu())
        e.append(err)
    return torch.cat(s).numpy(), torch.cat(e).numpy()


def train_disc(model, ch, tag, train_dl, val_dl, thresh, epochs=30, lr=1e-3):
    ckpt = CKPT_DIR / f"{tag}_{TARGET_SR}_x{SCALE}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - POOR_FRAC) / POOR_FRAC, device=device))
    history = {"epoch": [], "loss": [], "val_auroc": [], "val_ap": []}
    best, best_epoch, t_start = -np.inf, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, err in train_dl:
            x, poor = x[:, ch].to(device), (err > thresh).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), poor)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        sched.step()
        model.eval()
        m = disc.detection_metrics(*tile_scores(lambda x: model(x[:, ch]), val_dl), thresh, POOR_FRAC)
        for k, v in [("epoch", epoch), ("loss", total / len(train_dl.dataset)),
                     ("val_auroc", m["auroc"]), ("val_ap", m["ap"])]:
            history[k].append(v)
        mark = ""
        if m["ap"] > best:
            best, best_epoch, mark = m["ap"], epoch, " *"
            torch.save(model.state_dict(), ckpt)
        log(f"[{tag}] epoch {epoch:3d} | loss {history['loss'][-1]:.4f} | val AUROC {m['auroc']:.3f} "
            f"AP {m['ap']:.3f}{mark} | {(time.time() - t_start) / 60:.1f} min")
    model.load_state_dict(torch.load(ckpt, weights_only=True)); model.eval()
    history.update(best_val_ap=best, best_epoch=best_epoch, train_minutes=(time.time() - t_start) / 60,
                   checkpoint=str(ckpt))
    log(f"[{tag}] best val AP {best:.4f} (epoch {best_epoch}) -> {ckpt}")
    return history


###### Methods ########
def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build_compact(name):
    torch.manual_seed(0); random.seed(0)
    return disc.CompactTileDiscriminator(in_ch=COMPACT[name], tile_lr=TILE_LR).to(device)


def load_large():
    """The notebook's trained large discriminators (cells 19-20), loaded strictly, read-only."""
    lr_ = disc.TileDiscriminator(in_ch=3, tile_lr=TILE_LR, width=45).to(device)
    lr_.load_state_dict(torch.load(NB_CKPT / f"disc_color_{TARGET_SR}_x{SCALE}.pt", weights_only=True), strict=True)
    ld = disc.DualTileDiscriminator(tile_lr=TILE_LR, img_ch=3, gbuf_ch=3).to(device)
    ld.load_state_dict(torch.load(NB_CKPT / f"disc_{TARGET_SR}_x{SCALE}.pt", weights_only=True), strict=True)
    return {"large_rgb": lr_.eval(), "large_dual": ld.eval()}


def compact_checkpoint(name):
    path = COMPACT_SRC / f"{name}_{TARGET_SR}_x{SCALE}.pt"
    # The upstream RGB-only run used the shorter filename.
    legacy = COMPACT_SRC / f"{name}_x{SCALE}.pt"
    return legacy if name == "compact_rgb" and not path.is_file() and legacy.is_file() else path


def load_compact():
    out = {}
    for name in COMPACT:
        m = disc.CompactTileDiscriminator(in_ch=COMPACT[name], tile_lr=TILE_LR).to(device)
        m.load_state_dict(torch.load(compact_checkpoint(name), map_location=device, weights_only=True), strict=True)
        out[name] = m.eval()
    return out


def score_fns(models):
    """name -> (LR batch (B, 6, H, W) -> (B, 15, 20) scores), plus input channel count."""
    all_fns = {"sobel_color": (lambda x: disc.sobel_tile_scores(disc.luma(x[:, :3]), TILE_LR), 3)}
    for name, ch in COMPACT.items():
        all_fns[name] = ((lambda x, m=models[name], c=ch: m(x[:, :c])), ch)
    if "large_rgb" in models:
        all_fns["large_rgb"] = (lambda x, m=models["large_rgb"]: m(x[:, :3]), 3)
    if "large_dual" in models:
        all_fns["large_dual"] = (lambda x, m=models["large_dual"]: m(x[:, :6]), 6)
    return {name: all_fns[name] for name in METHODS}   # report order; KeyError if a model was not loaded


###### Metrics at exactly K tiles per frame ########
def per_frame_topk(scores, errors, thresh, k=K_FLAG):
    """scores, errors: (N, rows, cols). Per frame flag the k highest-scoring tiles (torch.topk, as at run time)."""
    s = torch.from_numpy(np.ascontiguousarray(scores)).flatten(1).double()
    e = torch.from_numpy(np.ascontiguousarray(errors)).flatten(1).double()
    idx = s.topk(k, dim=1).indices
    flagged_err = e.gather(1, idx)
    poor = e > thresh
    flagged_poor = poor.gather(1, idx)
    return {"err_flagged": flagged_err.sum(1).numpy(), "err_total": e.sum(1).numpy(),
            "poor_flagged": flagged_poor.sum(1).numpy(), "poor_total": poor.sum(1).numpy()}


def summarize_topk(pf, sel, k=K_FLAG):
    ef, et, pfl, pt = (pf[x][sel] for x in ("err_flagged", "err_total", "poor_flagged", "poor_total"))
    return {"k_per_frame": k,
            "err_captured_at60_pooled": float(ef.sum() / max(et.sum(), 1e-12)),
            "err_captured_at60_frame_mean": float(np.mean(ef / np.maximum(et, 1e-12))),
            "precision_at60": float(pfl.sum() / (k * sel.sum())),
            "recall_at60": float(pfl.sum() / max(pt.sum(), 1))}


def metrics_for(scores, errors, games, thresh, game_list):
    pf = per_frame_topk(scores, errors, thresh)
    out = {}
    for g in ["all", *game_list]:
        sel = np.ones(len(games), bool) if g == "all" else games == g
        if not sel.any():
            continue
        dm = disc.detection_metrics(scores[sel], errors[sel], thresh, POOR_FRAC)
        out[g] = {"frames": int(sel.sum()), "poor_rate": float((errors[sel] > thresh).mean()),
                  "auroc": dm["auroc"], "ap": dm["ap"], "spearman": dm["spearman"],
                  "global20_precision": dm["precision"], "global20_recall": dm["recall"],
                  "global20_err_captured": dm["err_captured"], **summarize_topk(pf, sel)}
    return out, pf


def block_bootstrap(scores_by, errors, games, thresh, n_boot=1000, block=10, seed=0):
    """Moving-block bootstrap over test frames, stratified by game (frames are temporally correlated).
    Returns 95% CIs for AP, AUROC, err@60 per method, and for paired differences vs compact_rgbg / compact_rgb."""
    rng = np.random.default_rng(seed)
    idx_by_game = [np.flatnonzero(games == g) for g in np.unique(games)]
    pfs = {m: per_frame_topk(s, errors, thresh) for m, s in scores_by.items()}
    stats = {m: {"ap": [], "auroc": [], "err60": []} for m in scores_by}
    for _ in range(n_boot):
        sample = []
        for ids in idx_by_game:
            n = len(ids)
            starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            sample.append(np.concatenate([ids[s:s + block] for s in starts])[:n])
        sample = np.concatenate(sample)
        e = errors[sample]
        poor = (e > thresh).ravel()
        for m, s in scores_by.items():
            ss = s[sample].ravel()
            stats[m]["ap"].append(disc.average_precision(ss, poor))
            stats[m]["auroc"].append(disc.auroc(ss, poor))
            pf = pfs[m]
            stats[m]["err60"].append(pf["err_flagged"][sample].sum() / pf["err_total"][sample].sum())
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {"n_boot": n_boot, "block_frames": block, "per_method": {}, "paired_diff": {}}
    for m, st in stats.items():
        out["per_method"][m] = {k: ci(v) for k, v in st.items()}
    for ref in [r for r in ("compact_rgbg", "compact_rgb") if r in scores_by]:
        for m in scores_by:
            if m == ref:
                continue
            out["paired_diff"][f"{ref} - {m}"] = {
                k: {"mean": float(np.mean(np.array(stats[ref][k]) - np.array(stats[m][k]))),
                    "ci95": ci(np.array(stats[ref][k]) - np.array(stats[m][k]))} for k in ("ap", "auroc", "err60")}
    return out


###### Latency ########
def sync():
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark(fns, frames6, warmup, n_frames, precision):
    """Interleaved: for each frame, every method runs once (score + top-60 selection), in a rotating order,
    each call timed with a device sync before and after. All methods share the precision setting."""
    names = list(fns)
    inputs = {c: [f[:, :c].contiguous() for f in frames6] for c in {ch for _, ch in fns.values()}}

    def call(name, i):
        fn, ch = fns[name]
        x = inputs[ch][i % len(frames6)]
        if precision == "fp16":
            with torch.autocast("cuda", dtype=torch.float16):
                return fn(x).flatten(1).topk(K_FLAG, dim=1).indices
        return fn(x).flatten(1).topk(K_FLAG, dim=1).indices

    for i in range(warmup):
        for name in names:
            call(name, i)
    sync()
    times = {n: [] for n in names}
    for i in range(n_frames):
        r = i % len(names)
        for name in names[r:] + names[:r]:
            sync()
            t0 = time.perf_counter()
            idx = call(name, i)
            sync()
            times[name].append((time.perf_counter() - t0) * 1000)
            assert idx.shape == (1, K_FLAG)
    return {n: np.array(t) for n, t in times.items()}


def latency_rows(times, precision):
    rows = []
    for name, t in times.items():
        rows.append({"device": device.type, "precision": precision, "method": name, "frames": len(t),
                     "mean_ms": t.mean(), "p50_ms": np.percentile(t, 50), "p95_ms": np.percentile(t, 95),
                     "p99_ms": np.percentile(t, 99), "max_ms": t.max(), "std_ms": t.std()})
    return rows


###### Main ########
def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)


def main(stages, epochs, verify_labels, lat_frames, lat_warmup, n_boot, bench="default"):
    assert RES_DIR.name != ARCHIVE_TAG and CKPT_DIR.name != ARCHIVE_TAG, "refusing to write into the archive"
    log(f"benchmark {bench}: methods {METHODS} | outputs {RES_DIR}/, {CKPT_DIR}/ | compact weights from {COMPACT_SRC}/")
    if "train" in stages and COMPACT_SRC != CKPT_DIR:
        raise ValueError("--compact-ckpt-dir is for eval/latency only; training writes to " + str(CKPT_DIR))
    sd.RAW = sd.dataset_path()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    splits = sd.make_splits()
    log({k: len(v) for k, v in splits.items()}, "| device", device,
        torch.cuda.get_device_name(device) if device.type == "cuda" else "")
    errs, label_check = load_labels(splits, verify_labels)
    thresh = torch.quantile(errs["train"].flatten(), 1 - POOR_FRAC).item()
    label_check["poor_thresh"] = thresh
    (RES_DIR / "label_check.json").write_text(json.dumps(label_check, indent=1))
    log(f"poor tile: MSE > {thresh:.6f}")

    train_dl = DataLoader(TileErrorFrames(splits["train"], errs["train"], augment=True),
                          batch_size=DISC_BATCH, shuffle=True, num_workers=0)
    val_dl = DataLoader(TileErrorFrames(splits["val"], errs["val"]), batch_size=DISC_BATCH, shuffle=False, num_workers=0)
    test_dl = DataLoader(TileErrorFrames(splits["test"], errs["test"]), batch_size=DISC_BATCH, shuffle=False, num_workers=0)

    if "train" in stages:
        for name, ch in COMPACT.items():
            model = build_compact(name)
            log(f"===== {name}: {n_params(model):,} parameters, input channels 0-{ch - 1} =====")
            hist = train_disc(model, slice(0, ch), name, train_dl, val_dl, thresh, epochs=epochs)
            hist["params"] = n_params(model)
            (RES_DIR / f"history_{name}.json").write_text(json.dumps(hist, indent=1))

    if "eval" in stages or "latency" in stages:
        models = {**(load_large() if any(m in LARGE_ALL for m in METHODS) else {}), **load_compact()}

    if "eval" in stages:
        fns = score_fns(models)
        games = np.array([g for g, _ in splits["test"]])
        scores, test_err = {}, None
        for name, (fn, _) in fns.items():
            scores[name], test_err = tile_scores(fn, test_dl)
        val_scores = {name: tile_scores(fn, val_dl) for name, (fn, _) in fns.items()}

        # Reuse check: the large checkpoints (full benchmark) must reproduce the notebook's saved test metrics;
        # Sobel (no weights) is checked in every benchmark as a label/data sanity check.
        nb = {(r["detector"], r["game"]): r for r in csv.DictReader(open(Path("results") / f"tiledetect_{TARGET_SR}_x{SCALE}_{SPLIT}.csv"))}
        check = {}
        for name, nb_name in (("large_rgb", "disc_color"), ("large_dual", "disc_dual"), ("sobel_color", "sobel_color")):
            if name not in scores:
                continue
            dm = disc.detection_metrics(scores[name], test_err, thresh, POOR_FRAC)
            diffs = {k: abs(dm[k] - float(nb[(nb_name, "all")][k])) for k in ("auroc", "ap", "spearman", "err_captured")}
            check[name] = {"notebook_name": nb_name, "abs_diff_vs_notebook_csv": diffs, "match": max(diffs.values()) < 1e-3}
        # The notebook CSV was scored on the notebook's labels. Labels recomputed from a retrained ESPCN (fresh
        # checkout) legitimately differ, so for Sobel (no weights) a mismatch is then recorded, not fatal.
        nb_labels = label_check["label_source"]["test"] == "notebook_cache"
        for name, c in check.items():
            c["required"] = name != "sobel_color" or nb_labels
        (RES_DIR / "reuse_check.json").write_text(json.dumps(check, indent=1))
        log("reuse check vs notebook CSV:", json.dumps(check))
        if "sobel_color" in check and not check["sobel_color"]["match"] and not nb_labels:
            log("WARNING: Sobel does not reproduce the notebook CSV: the labels come from a different ESPCN checkpoint")
        assert all(c["match"] for c in check.values() if c["required"]), \
            "saved metrics not reproduced; regenerate labels/checkpoints"

        rows, summary = [], {"poor_thresh": thresh, "k_per_frame": K_FLAG, "tiles_per_frame": TILES_PER_FRAME,
                             "test_frames": len(games), "benchmark": bench, "method_order": list(fns),
                             "budget": f"fixed: exactly {K_FLAG} tiles flagged in every frame (torch.topk per frame); "
                                       "global20_* = one pooled threshold, unequal flags per frame",
                             "compact_checkpoint_dir": str(COMPACT_SRC), "methods": {}}
        for name in fns:
            m, pf = metrics_for(scores[name], test_err, games, thresh, sd.GAMES)
            vdm = disc.detection_metrics(*val_scores[name], thresh, POOR_FRAC)
            info = {"method": name, "params": n_params(models[name]) if name in models else 0,
                    "input_channels": fns[name][1], "val_ap": vdm["ap"], "val_auroc": vdm["auroc"], "test": m}
            if name in COMPACT:
                info["checkpoint"] = str(compact_checkpoint(name))
                # Training history of THESE weights: RES_DIR only if they were trained into CKPT_DIR; for
                # --compact-ckpt-dir only the matching results dir (RES_DIR may hold another run's history).
                hp = (RES_DIR if COMPACT_SRC == CKPT_DIR else Path("results") / COMPACT_SRC.name) / f"history_{name}.json"
                hp = hp if hp.exists() else None
                if hp is not None:
                    h = json.loads(hp.read_text())
                    info.update(best_epoch=h["best_epoch"], train_minutes=h["train_minutes"], history=str(hp))
            elif name != "sobel_color":
                info["checkpoint"] = str(NB_CKPT / f"{'disc_color' if name == 'large_rgb' else 'disc'}_{TARGET_SR}_x{SCALE}.pt")
            (RES_DIR / f"method_{name}.json").write_text(json.dumps(info, indent=1))
            write_csv(RES_DIR / f"perframe_{name}.csv",
                      [{"game": g, "frame": n, "err_flagged60": pf["err_flagged"][i], "err_total": pf["err_total"][i],
                        "err_captured60": pf["err_flagged"][i] / max(pf["err_total"][i], 1e-12),
                        "poor_flagged60": int(pf["poor_flagged"][i]), "poor_total": int(pf["poor_total"][i])}
                       for i, (g, n) in enumerate(splits["test"])])
            summary["methods"][name] = info
            for g, mm in m.items():
                rows.append({"method": name, "game": g, "params": info["params"], "val_ap": info["val_ap"], **mm})
        write_csv(RES_DIR / f"detection_x{SCALE}_test.csv", rows)
        np.savez_compressed(RES_DIR / f"test_scores_x{SCALE}.npz", errors=test_err, games=games, **scores)
        log(f"{'method':13s} {'game':6s} {'params':>7s} {'valAP':>6s} {'AUROC':>6s} {'AP':>6s} {'rho':>6s} "
            f"{'P@60':>6s} {'R@60':>6s} {'err@60':>7s}")
        for r in rows:
            log(f"{r['method']:13s} {r['game']:6s} {r['params']:7d} {r['val_ap']:6.3f} {r['auroc']:6.3f} {r['ap']:6.3f} "
                f"{r['spearman']:6.3f} {r['precision_at60']:6.3f} {r['recall_at60']:6.3f} {r['err_captured_at60_pooled']:7.4f}")
        boot = block_bootstrap(scores, test_err, games, thresh, n_boot=n_boot)
        (RES_DIR / f"bootstrap_x{SCALE}_test.json").write_text(json.dumps(boot, indent=1))
        log("bootstrap paired differences (95% CI):")
        for k, v in boot["paired_diff"].items():
            log(f"  {k:30s} " + " ".join(f"{m} {d['mean']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]" for m, d in v.items()))
        summary["bootstrap"] = str(RES_DIR / f"bootstrap_x{SCALE}_test.json")
        sp = RES_DIR / f"summary_x{SCALE}.json"
        old = json.loads(sp.read_text()) if sp.exists() else {}
        if old.get("method_order") != summary["method_order"]:
            old.pop("latency", None)   # latency from a different method set would not be comparable
        old.update(summary); sp.write_text(json.dumps(old, indent=1))

    if "latency" in stages:
        assert device.type == "cuda", "latency stage is GPU-only"
        torch.backends.cudnn.benchmark = True
        fns = score_fns(models)
        frames6 = [load_lr(*splits["test"][i % len(splits["test"])])[None].to(device) for i in range(100)]
        lat_rows, raw = [], {}
        for precision in ("fp32", "fp16"):
            times = benchmark(fns, frames6, lat_warmup, lat_frames, precision)
            lat_rows += latency_rows(times, precision)
            raw.update({f"{precision}/{k}": v for k, v in times.items()})
        meta = {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                "cudnn_benchmark": True, "tf32_conv": torch.backends.cudnn.allow_tf32,
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "input": "1x{3|6}x240x320 on device",
                "includes": f"score + topk({K_FLAG}) indices", "interleaved": "rotating order per frame",
                "warmup_rounds": lat_warmup, "timed_frames": lat_frames, "benchmark": bench,
                "methods_interleaved": list(fns)}
        for r in lat_rows:
            r["params"] = n_params(models[r["method"]]) if r["method"] in models else 0
        write_csv(RES_DIR / f"latency_x{SCALE}.csv", lat_rows)
        np.savez_compressed(RES_DIR / f"latency_raw_x{SCALE}.npz", **raw)
        log("latency meta:", json.dumps(meta))
        log(f"{'prec':5s} {'method':13s} {'params':>7s} " + " ".join(f"{c:>8s}" for c in ("mean", "p50", "p95", "p99", "max")))
        for r in lat_rows:
            log(f"{r['precision']:5s} {r['method']:13s} {r['params']:7d} " +
                " ".join(f"{r[c]:8.3f}" for c in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")))
        sp = RES_DIR / f"summary_x{SCALE}.json"
        old = json.loads(sp.read_text()) if sp.exists() else {}
        old["latency"] = {"meta": meta, "rows": lat_rows}
        sp.write_text(json.dumps(old, indent=1, default=float))


###### Focused tests (no dataset needed) ########
def selftest():
    torch.manual_seed(0)
    x = torch.rand(2, 6, 240, 320)
    for name, ch in COMPACT_ALL.items():
        m = disc.CompactTileDiscriminator(in_ch=ch, tile_lr=TILE_LR)
        assert m(x[:, :ch]).shape == (2, 15, 20)
        assert n_params(m) == {3: 7177, 6: 7609}[ch], n_params(m)
        f = m.features(x[:, :ch])
        assert f.shape == (2, 24, 60, 80) and m.pool == 4
        # a single LR tile gives one score
        assert m(x[:, :ch, :16, :16]).shape == (2, 1, 1)
    for bad in (lambda: disc.CompactTileDiscriminator(3, 18), lambda: disc.CompactTileDiscriminator(3, 10)):
        try:
            bad(); raise AssertionError("tile_lr not multiple of 4 accepted")
        except AssertionError as e:
            assert "multiple of 4" in str(e)
    m = disc.CompactTileDiscriminator(3, 16)
    for shape in ((1, 3, 248, 320), (1, 3, 240, 328)):
        try:
            m(torch.rand(shape)); raise AssertionError("indivisible frame accepted")
        except AssertionError as e:
            assert "doesn't divide" in str(e)
    try:
        m(x); raise AssertionError("wrong channel count accepted")
    except AssertionError as e:
        assert "input channels" in str(e)
    # top-60 metric: perfect ranking captures the 60 largest errors
    e = np.random.rand(4, 15, 20)
    pf = per_frame_topk(e, e, 0.8)
    s = summarize_topk(pf, np.ones(4, bool))
    best = np.sort(e.reshape(4, -1), 1)[:, -60:].sum() / e.sum()
    assert abs(s["err_captured_at60_pooled"] - best) < 1e-12
    pf = per_frame_topk(-e, e, 0.8)
    assert summarize_topk(pf, np.ones(4, bool))["err_captured_at60_pooled"] < 0.2 * 1.01 * best
    # benchmark selection: default = Sobel + compact RGB, its own namespace; the archive is refused
    try:
        assert configure("default") == ["sobel_color", "compact_rgb"] and COMPACT == {"compact_rgb": 3}
        assert RES_DIR == Path("results/compact_rgb_sobel") and CKPT_DIR == Path("checkpoints/compact_rgb_sobel")
        assert list(score_fns({"compact_rgb": disc.CompactTileDiscriminator(3, TILE_LR)})) == METHODS
        assert configure("full") == BENCHMARKS["full"][0] and set(COMPACT) == set(COMPACT_ALL)
        assert RES_DIR == Path("results/compact_disc_full")
        for bad in ({"out_tag": ARCHIVE_TAG}, {"benchmark": "full", "out_tag": ARCHIVE_TAG}, {"out_tag": "../x"}):
            try:
                configure(**bad); raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        configure("default", compact_ckpt_dir="checkpoints/compact_disc")
        assert COMPACT_SRC == Path("checkpoints/compact_disc") and RES_DIR.name != ARCHIVE_TAG
        # bootstrap with only the default two methods: paired diff compact_rgb - sobel_color only
        sc = {"sobel_color": np.random.rand(30, 15, 20), "compact_rgb": np.random.rand(30, 15, 20)}
        b = block_bootstrap(sc, np.random.rand(30, 15, 20), np.array(["a"] * 15 + ["b"] * 15), 0.8, n_boot=5, block=5)
        assert list(b["paired_diff"]) == ["compact_rgb - sobel_color"] and set(b["per_method"]) == set(sc)
    finally:
        configure("default")
    print(f"large_rgb params {n_params(disc.TileDiscriminator(3, 16, width=45)):,} | "
          f"large_dual params {n_params(disc.DualTileDiscriminator(16)):,}")
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--benchmark", choices=list(BENCHMARKS), default="default",
                    help="default: Sobel + compact RGB only; full: historical five-method benchmark (needs large checkpoints)")
    ap.add_argument("--out-tag", default=None, help="results/<tag>/ and checkpoints/<tag>/ (never 'compact_disc')")
    ap.add_argument("--compact-ckpt-dir", default=None,
                    help="eval/latency only: load compact weights from here (read-only), e.g. checkpoints/compact_disc")
    ap.add_argument("--stages", nargs="+", default=["train", "eval", "latency"], choices=["train", "eval", "latency"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--verify-labels", nargs="*", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--lat-frames", type=int, default=1000)
    ap.add_argument("--lat-warmup", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    if a.selftest:
        device = torch.device("cpu")
        selftest()
    else:
        configure(a.benchmark, a.out_tag, a.compact_ckpt_dir)
        main(a.stages, a.epochs, a.verify_labels, a.lat_frames, a.lat_warmup, a.n_boot, a.benchmark)

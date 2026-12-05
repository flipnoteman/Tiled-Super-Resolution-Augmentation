"""Shared SR data pipeline, replicating experiment.ipynb cells 4, 7, 8 exactly.

Config (cell 4), LR/HR frame pairing + leakage-free blocks split (cell 7), G-buffer encoding and the
SRFrames dataset (cell 8; hr_gbuf branch omitted), and 8-bit output quantisation.
RAW is set by the caller: `sr_data.RAW = sr_data.dataset_path()` before make_splits / loading frames.
"""
import random
import re
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

###### Config (notebook cell 4) ########
def dataset_path():
    try:
        import kagglehub
        return Path(kagglehub.dataset_download("uhecoms/super-resolution-for-real-time-computer-graphics"))
    except Exception as e:  # offline: fall back to the cached copy the notebook used
        print("kagglehub failed, using cache:", e)
        return Path.home() / ".cache/kagglehub/datasets/uhecoms/super-resolution-for-real-time-computer-graphics/versions/4"

RAW = None
PROC = Path("data/processed")
LR_RES = 320
SCALE_PAIRS = {2: {"doom": 640, "quake": 640, "tcor": 640}, 5: {"doom": 1600, "quake": 1600}}
SCALE = 2
GAMES = list(SCALE_PAIRS[SCALE])
HR_RES = SCALE_PAIRS[SCALE]
SPLIT = "blocks"
FRACS = (0.8, 0.1, 0.1)
GAP = 20

###### Pair LR/HR frames + split (notebook cell 7) ########
def frame_ids(folder, pattern):
    return {int(re.fullmatch(pattern, f.name).group(1)) for f in folder.iterdir() if re.fullmatch(pattern, f.name)}

def block_split(game_ids, fracs, gap=GAP):
    n = len(game_ids)
    cuts = np.round(np.cumsum([0, *fracs]) / sum(fracs) * n).astype(int)
    return [game_ids[cuts[k] + (gap if k else 0):cuts[k + 1]] for k in range(len(fracs))]

def make_splits():
    ids = {}
    for game in GAMES:
        ids[game] = sorted(frame_ids(RAW / f"{game}{LR_RES}", r"frame(\d+)\.sim\.ppm")
                           & frame_ids(RAW / f"{game}{HR_RES[game]}", r"frame(\d+)\.sim\.ppm")
                           & frame_ids(PROC / f"{game}{LR_RES}", r"feature(\d+)\.bmp")
                           & frame_ids(PROC / f"{game}{HR_RES[game]}", r"feature(\d+)\.bmp"))
    splits = {"train": [], "val": [], "test": []}
    for game in GAMES:
        parts = dict(zip(["train", "val", "test"], block_split(ids[game], FRACS)))
        for name, part in parts.items():
            splits[name] += [(game, n) for n in part]
    sets = {k: set(v) for k, v in splits.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    return splits

###### Dataset (notebook cell 8; hr_gbuf branch omitted, unused here) ########
def gbuffer(feat):
    edges = feat[..., 0] / 255.0
    depth = feat[..., 1].astype(np.float32)
    scene = depth[depth > 8]
    lo, hi = np.percentile(scene, [1, 99]) if scene.size else (0.0, 255.0)
    depth = np.clip((depth - lo) / max(hi - lo, 1.0), 0, 1)
    normal = feat[..., 2] / 255.0
    return torch.from_numpy(np.stack([edges, depth, normal]).astype(np.float32))

class SRFrames(Dataset):
    def __init__(self, pairs, patch=None, use_features=False):
        self.pairs, self.patch, self.use_features = pairs, patch, use_features

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        game, n = self.pairs[i]
        lr = TF.to_tensor(Image.open(RAW / f"{game}{LR_RES}" / f"frame{n}.sim.ppm").convert("RGB"))
        hr = TF.to_tensor(Image.open(RAW / f"{game}{HR_RES[game]}" / f"frame{n}.sim.ppm").convert("RGB"))
        if self.use_features:  # loaded (and its RNG-free work done) exactly as in the notebook; models use ch 0-2
            feat = np.asarray(Image.open(PROC / f"{game}{LR_RES}" / f"feature{n}.bmp").convert("RGB"))
            lr = torch.cat([lr, gbuffer(feat)], dim=0)
        if self.patch:
            p = self.patch
            _, h, w = lr.shape
            y, x = random.randint(0, h - p), random.randint(0, w - p)
            lr = lr[:, y:y + p, x:x + p]
            hr = hr[:, y * SCALE:(y + p) * SCALE, x * SCALE:(x + p) * SCALE]
            if random.random() < 0.5:
                lr, hr = lr.flip(-1), hr.flip(-1)
        return lr, hr

###### 8-bit output (notebook cell 12) ########
def quantize(x):
    return (x.clamp(0, 1) * 255).round() / 255

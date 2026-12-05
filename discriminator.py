"""Tile discriminator vs Sobel filter: which tiles of a frame will an SR model reconstruct poorly?

Both detectors give one score per tile, on the same grid as the notebook's tiling
(TILE_LR x TILE_LR at low res = TILE x TILE at high res), so they can be compared directly.
- TileDiscriminator: small CNN trained on the low-res G-buffer (optionally + colour), one shared branch.
- DualTileDiscriminator: separate colour and G-buffer branches, fused per tile in the score head.
- sobel_tile_scores: mean Sobel gradient magnitude inside each tile, no training.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr


###### Labels ########
@torch.no_grad()
def tile_error(sr, hr, tile):
    """Per-tile MSE. sr, hr: (B, 3, H, W) -> (B, H // tile, W // tile)."""
    return F.avg_pool2d((sr - hr) ** 2, tile).mean(1)


###### Discriminator ########
class TileDiscriminator(nn.Module):
    """Low-res input (B, in_ch, H, W) -> one logit per tile (B, H // tile_lr, W // tile_lr).
    Higher logit = more likely the SR model does poorly on that tile.

    Fully convolutional: pixel features (dilated convs give some context beyond the tile),
    pooled per tile (mean + max), then a 3x3 head over the tile grid so neighbouring tiles
    can inform each other. A single tile input (B, in_ch, tile_lr, tile_lr) gives a (B, 1, 1) map."""
    def __init__(self, in_ch, tile_lr, width=32):
        super().__init__()
        self.tile = tile_lr
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, padding=1), nn.ReLU(),
            nn.Conv2d(w, w, 3, padding=1), nn.ReLU(),
            nn.Conv2d(w, 2 * w, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, padding=4, dilation=4), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(4 * w, 2 * w, 3, padding=1), nn.ReLU(),
            nn.Conv2d(2 * w, 1, 1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        assert h % self.tile == 0 and w % self.tile == 0, f"tile {self.tile} doesn't divide {w}x{h}"
        f = self.features(x)
        pooled = torch.cat([F.avg_pool2d(f, self.tile), F.max_pool2d(f, self.tile)], dim=1)
        return self.head(pooled)[:, 0]


def _branch(in_ch, w):
    """Pixel feature extractor: two plain 3x3 convs, then dilated convs for context beyond the tile."""
    return nn.Sequential(
        nn.Conv2d(in_ch, w, 3, padding=1), nn.ReLU(),
        nn.Conv2d(w, w, 3, padding=1), nn.ReLU(),
        nn.Conv2d(w, 2 * w, 3, padding=2, dilation=2), nn.ReLU(),
        nn.Conv2d(2 * w, 2 * w, 3, padding=4, dilation=4), nn.ReLU(),
    )


class DualTileDiscriminator(nn.Module):
    """Two-branch tile discriminator: colour image + G-buffer.
    Input (B, img_ch + gbuf_ch, H, W), colour first then G-buffer (the notebook's channel order),
    -> one logit per tile (B, H // tile_lr, W // tile_lr).

    Each modality has its own feature branch, so colour texture and G-buffer geometry
    (edges, depth, normal) are extracted separately. Each branch is pooled per tile (mean + max),
    the pooled tile features are concatenated, and a shared 3x3 score head over the tile grid fuses them."""
    def __init__(self, tile_lr, img_ch=3, gbuf_ch=3, width=32, gbuf_width=None):
        super().__init__()
        self.tile, self.img_ch, self.gbuf_ch = tile_lr, img_ch, gbuf_ch
        wi, wg = width, gbuf_width or width
        self.img_features = _branch(img_ch, wi)
        self.gbuf_features = _branch(gbuf_ch, wg)
        fused = 4 * wi + 4 * wg   # (mean + max) x (2w channels) per branch
        self.head = nn.Sequential(
            nn.Conv2d(fused, 2 * wi, 3, padding=1), nn.ReLU(),
            nn.Conv2d(2 * wi, 1, 1),
        )

    def _pool(self, f):
        return torch.cat([F.avg_pool2d(f, self.tile), F.max_pool2d(f, self.tile)], dim=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        assert h % self.tile == 0 and w % self.tile == 0, f"tile {self.tile} doesn't divide {w}x{h}"
        assert x.shape[1] == self.img_ch + self.gbuf_ch, \
            f"expected {self.img_ch} colour + {self.gbuf_ch} G-buffer channels, got {x.shape[1]}"
        img, gbuf = x[:, :self.img_ch], x[:, self.img_ch:]
        tiles = torch.cat([self._pool(self.img_features(img)), self._pool(self.gbuf_features(gbuf))], dim=1)
        return self.head(tiles)[:, 0]


class CompactTileDiscriminator(nn.Module):
    """Small, fast tile discriminator: works at 1/4 resolution, so pixel features cost ~1/16 of the others.
    Input (B, in_ch, H, W) -> one logit per tile (B, H // tile_lr, W // tile_lr); in_ch 3 = colour,
    6 = colour + G-buffer (single shared branch).

    Two stride-2 3x3 convs (H/4), one dilated 3x3 conv for context, then mean + max pooled per tile
    (kernel = stride = tile_lr // 4 on the 1/4-res map), a 1x1 mix and a 3x3 head over the tile grid."""
    def __init__(self, in_ch, tile_lr, width=16):
        super().__init__()
        assert tile_lr % 4 == 0, f"tile_lr {tile_lr} must be a multiple of 4 (two stride-2 convs)"
        self.tile, self.in_ch = tile_lr, in_ch
        w = width
        c = w + w // 2
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(w, w, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(w, c, 3, padding=2, dilation=2), nn.ReLU(),
        )
        self.pool = tile_lr // 4
        self.head = nn.Sequential(
            nn.Conv2d(2 * c, w, 1), nn.ReLU(),
            nn.Conv2d(w, 1, 3, padding=1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        assert h % self.tile == 0 and w % self.tile == 0, f"tile {self.tile} doesn't divide {w}x{h}"
        assert x.shape[1] == self.in_ch, f"expected {self.in_ch} input channels, got {x.shape[1]}"
        f = self.features(x)
        pooled = torch.cat([F.avg_pool2d(f, self.pool, self.pool), F.max_pool2d(f, self.pool, self.pool)], dim=1)
        return self.head(pooled)[:, 0]


###### Sobel baseline ########
_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
_SOBEL_Y = _SOBEL_X.t()


def luma(rgb):
    """(B, 3, H, W) -> (B, 1, H, W), Rec. 601 weights."""
    w = torch.tensor([0.299, 0.587, 0.114], device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
    return (rgb * w).sum(1, keepdim=True)


def sobel_magnitude(img):
    """(B, C, H, W) -> (B, H, W): Sobel gradient magnitude per channel, averaged over channels."""
    c = img.shape[1]
    k = torch.stack([_SOBEL_X, _SOBEL_Y]).to(img)[:, None].repeat(c, 1, 1, 1)  # (2C, 1, 3, 3)
    g = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), k, groups=c)       # (B, 2C, H, W)
    gx, gy = g[:, 0::2], g[:, 1::2]
    return torch.sqrt(gx ** 2 + gy ** 2).mean(1)


def sobel_tile_scores(img, tile):
    """(B, C, H, W) -> (B, H // tile, W // tile): mean Sobel magnitude inside each tile."""
    return F.avg_pool2d(sobel_magnitude(img)[:, None], tile)[:, 0]


###### Detection metrics (numpy, flattened over all tiles) ########
def auroc(scores, labels):
    """Area under the ROC curve (Mann-Whitney U, ties averaged)."""
    labels = labels.astype(bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def curves(scores, labels):
    """ROC and precision-recall points, sweeping the threshold from high to low."""
    order = np.argsort(-scores, kind="stable")
    hits = labels.astype(bool)[order]
    tp, fp = np.cumsum(hits), np.cumsum(~hits)
    return {"fpr": fp / max(fp[-1], 1), "tpr": tp / max(tp[-1], 1),
            "recall": tp / max(tp[-1], 1), "precision": tp / (tp + fp)}


def average_precision(scores, labels):
    c = curves(scores, labels)
    hits = labels.astype(bool)[np.argsort(-scores, kind="stable")]
    return float(c["precision"][hits].sum() / max(hits.sum(), 1))


def detection_metrics(scores, errors, threshold, flag_frac):
    """scores, errors: arrays of the same shape (any). A tile is poor if its error > threshold.
    Threshold-free: AUROC, AP, Spearman rho (score vs error).
    At a fixed budget (flag the top `flag_frac` of tiles by score): precision, recall,
    and the share of the total squared error that lands in the flagged tiles."""
    s, e = np.asarray(scores, np.float64).ravel(), np.asarray(errors, np.float64).ravel()
    poor = e > threshold
    k = max(1, int(round(flag_frac * s.size)))
    flagged = np.argsort(-s, kind="stable")[:k]
    return {
        "auroc": auroc(s, poor),
        "ap": average_precision(s, poor),
        "spearman": float(spearmanr(s, e).correlation),
        "precision": float(poor[flagged].mean()),
        "recall": float(poor[flagged].sum() / max(poor.sum(), 1)),
        "err_captured": float(e[flagged].sum() / max(e.sum(), 1e-12)),
    }


if __name__ == "__main__":
    x = torch.rand(2, 6, 240, 320)
    d = TileDiscriminator(in_ch=3, tile_lr=16)
    print("discriminator:", tuple(x[:, 3:].shape), "->", tuple(d(x[:, 3:]).shape),
          f"| {sum(p.numel() for p in d.parameters()):,} parameters")
    dd = DualTileDiscriminator(tile_lr=16)
    print("dual discriminator:", tuple(x.shape), "->", tuple(dd(x).shape),
          f"| {sum(p.numel() for p in dd.parameters()):,} parameters")
    for ch in (3, 6):
        cd = CompactTileDiscriminator(in_ch=ch, tile_lr=16)
        print(f"compact discriminator ({ch} ch):", tuple(x[:, :ch].shape), "->", tuple(cd(x[:, :ch]).shape),
              f"| {sum(p.numel() for p in cd.parameters()):,} parameters")
    print("sobel:", tuple(sobel_tile_scores(luma(x[:, :3]), 16).shape))

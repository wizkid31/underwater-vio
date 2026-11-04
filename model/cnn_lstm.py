"""CNN-LSTM for relative camera motion between consecutive keyframes.

Input: a window of T stored keyframes, shape (B, T, 1, 256, 320), values in [0, 1].
Output: (B, T-1, 6) relative motions [tx, ty, tz, rx, ry, rz] (standardised targets).

Encoder: ImageNet ResNet-18. Grayscale is adapted by copying the single channel into
all three and applying ImageNet's fixed mean/std (rule 15); nothing is learned for this.
conv1 + bn1 + layer1 are frozen, including their batch-norm statistics (kept in eval
mode even when the model trains). layer2 is fine-tuned and gives 1/8-resolution
features (128 x 32 x 40 for a 320x256 input).

Each consecutive pair is compared with local correlations at one or more feature
levels: stride 8 (layer2, trainable) and/or stride 4 (layer1, frozen; this correlation
needs no gradient). A stride-4 correlation is reduced to stride 8 by a strided conv.
The correlations plus the first frame's stride-8 features go through a small conv head
to a 256-number step descriptor, and a 2-layer LSTM runs over the T-1 steps.

`levels` maps stride -> radius in cells; the search range in pixels is stride x radius.
"""
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "checkpoints" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_imagenet_resnet18():
    """ResNet-18 with the verified local ImageNet weights (no network access)."""
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"unexpected weights checksum {digest}")
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net


def to_network_input(gray):
    """(N, 1, H, W) in [0, 1] -> (N, 3, H, W) normalised with ImageNet constants."""
    x = gray.expand(-1, 3, -1, -1)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def local_correlation(a, b, radius):
    """Mean over channels of a(p) * b(p + d) for every offset d within radius (cells)."""
    _, _, H, W = a.shape
    bp = F.pad(b, (radius, radius, radius, radius))
    return torch.cat([(a * bp[:, :, dy:dy + H, dx:dx + W]).mean(1, keepdim=True)
                      for dy in range(2 * radius + 1) for dx in range(2 * radius + 1)], 1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        net = load_imagenet_resnet18()
        self.frozen = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        for p in self.frozen.parameters():
            p.requires_grad = False
        self.layer2 = net.layer2

    def train(self, mode=True):
        super().train(mode)
        self.frozen.eval()  # frozen layers keep their ImageNet batch-norm statistics
        return self

    def forward(self, gray):
        """Returns (stride-4 features, stride-8 features)."""
        with torch.no_grad():
            f4 = self.frozen(to_network_input(gray))
        return f4, self.layer2(f4)


def _conv(cin, cout, norm):
    layers = [nn.Conv2d(cin, cout, 3, 2, 1)]
    if norm:
        layers.append(nn.GroupNorm(8, cout))
    return layers + [nn.ReLU(inplace=True)]


class CNNLSTM(nn.Module):
    def __init__(self, levels=None, step_dim=256, lstm_hidden=256, lstm_layers=2,
                 cosine_correlation=False, head_norm=False):
        """cosine_correlation: L2-normalise features per cell before correlating (as in the
        design check), so correlation values are cosines in [-1, 1].
        head_norm: GroupNorm after each conv of the head."""
        super().__init__()
        self.cosine = cosine_correlation
        self.levels = dict(levels or {8: 4})
        if not set(self.levels) <= {4, 8}:
            raise ValueError("levels must use strides 4 and/or 8")
        self.encoder = Encoder()
        in_ch = 128  # first frame's stride-8 features
        if 8 in self.levels:
            in_ch += (2 * self.levels[8] + 1) ** 2
        if 4 in self.levels:
            self.reduce4 = nn.Sequential(*_conv((2 * self.levels[4] + 1) ** 2, 64, head_norm))
            in_ch += 64
        self.head = nn.Sequential(*_conv(in_ch, 128, head_norm), *_conv(128, 128, head_norm),
                                  *_conv(128, step_dim, head_norm), nn.AdaptiveAvgPool2d(1))
        self.lstm = nn.LSTM(step_dim, lstm_hidden, lstm_layers, batch_first=True)
        self.out = nn.Linear(lstm_hidden, 6)

    def forward(self, x):
        B, T = x.shape[:2]
        f4, f8 = self.encoder(x.flatten(0, 1))

        def pairs(f):
            f = f.unflatten(0, (B, T))
            return f[:, :-1].flatten(0, 1), f[:, 1:].flatten(0, 1)

        a8, b8 = pairs(f8)
        parts = [a8]
        if 8 in self.levels:
            if self.cosine:
                a8n, b8n = F.normalize(a8, dim=1), F.normalize(b8, dim=1)
                parts.append(local_correlation(a8n, b8n, self.levels[8]) * a8.shape[1])
            else:
                parts.append(local_correlation(a8, b8, self.levels[8]))
        if 4 in self.levels:
            a4, b4 = pairs(f4)
            if self.cosine:  # mean over channels of unit vectors, rescaled to a cosine
                a4, b4 = F.normalize(a4, dim=1) * a4.shape[1] ** 0.5, F.normalize(b4, dim=1) * b4.shape[1] ** 0.5
            with torch.no_grad():  # layer1 is frozen, so this correlation needs no gradient
                c4 = local_correlation(a4, b4, self.levels[4])
            parts.append(self.reduce4(c4))
        step = self.head(torch.cat(parts, 1)).flatten(1)
        h, _ = self.lstm(step.unflatten(0, (B, T - 1)))
        return self.out(h)


@torch.no_grad()
def displacement_field(a, b, radius):
    """Per cell of a: best-match offset in b (cosine correlation), refined to sub-cell
    precision with a parabola fit on each axis, plus the match strength.
    Returns (N, 3, H, W): dx, dy in cells, peak cosine. No learned parameters."""
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    N, C, H, W = a.shape
    D = 2 * radius + 1
    vol = local_correlation(a, b, radius) * C  # (N, D*D, H, W), cosines
    vol = vol.view(N, D, D, H, W)
    peak, idx = vol.flatten(1, 2).max(1)
    iy, ix = idx // D, idx % D

    def at(y, x):
        y, x = y.clamp(0, D - 1), x.clamp(0, D - 1)
        return vol.flatten(1, 2).gather(1, (y * D + x).unsqueeze(1)).squeeze(1)

    def refine(lo, mid, hi, c):
        den = lo - 2 * mid + hi
        sub = torch.where(den < 0, 0.5 * (lo - hi) / den.clamp(max=-1e-6), torch.zeros_like(den))
        return torch.where((c > 0) & (c < D - 1), sub, torch.zeros_like(sub))

    dx = ix - radius + refine(at(iy, ix - 1), peak, at(iy, ix + 1), ix)
    dy = iy - radius + refine(at(iy - 1, ix), peak, at(iy + 1, ix), iy)
    return torch.stack([dx, dy, peak], 1).float()


class FlowCNNLSTM(nn.Module):
    """Variant: the frozen stride-4 features are matched without learning (displacement
    field), and the learned CNN head + LSTM regress motion from that field plus the
    pixel coordinates of each cell (5 input channels)."""

    def __init__(self, radius=12, step_dim=256, lstm_hidden=256, lstm_layers=2):
        super().__init__()
        self.radius = radius
        self.encoder = Encoder()
        self.head = nn.Sequential(*_conv(5, 64, True), *_conv(64, 128, True), *_conv(128, 128, True),
                                  *_conv(128, step_dim, True), nn.AdaptiveAvgPool2d(1))
        self.lstm = nn.LSTM(step_dim, lstm_hidden, lstm_layers, batch_first=True)
        self.out = nn.Linear(lstm_hidden, 6)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.frozen.eval()
        return self

    def forward(self, x):
        B, T = x.shape[:2]
        with torch.no_grad():
            f4 = self.encoder.frozen(to_network_input(x.flatten(0, 1))).unflatten(0, (B, T))
            field = displacement_field(f4[:, :-1].flatten(0, 1), f4[:, 1:].flatten(0, 1), self.radius)
            N, _, H, W = field.shape
            ys = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).expand(N, 1, H, W)
            xs = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).expand(N, 1, H, W)
            inp = torch.cat([field[:, :2] / self.radius, field[:, 2:], xs, ys], 1)
        step = self.head(inp).flatten(1)
        h, _ = self.lstm(step.unflatten(0, (B, T - 1)))
        return self.out(h)

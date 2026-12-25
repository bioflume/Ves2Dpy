"""Networks that map a vesicle shape to its response matrix M1.

All of them return a matrix, so the prediction is linear in the incident velocity by
construction. All work in the local tangent-normal frame with a closed curve as input,
so translation, rotation and the choice of the first point need no standardisation.
Rigid motions are reproduced exactly:
    M = Pr + (I + local + kernel) (I - Pr),   Pr the projection on rigid motions.
They differ in how a point learns about the rest of the shape:

    cnn   circular convolutions on the curvature (closest to the present VesNet)
    fno   Fourier layers on the curvature
    attn  attention between points, biased by their relative position
"""
import math

import torch
from torch import nn

from operators import Shape


def features(X, n):
    """Geometry at n points from X (B, 2N): point features, pair features, frame, Pr."""
    fine = Shape(X.double())
    sub = fine.N // n
    pick = lambda c: c[:, ::sub]
    x, y = (pick(c) for c in X.double().chunk(2, -1))
    R0 = fine.length[:, None] / (2 * math.pi)
    tx, ty, nx, ny = map(pick, (fine.tx, fine.ty, fine.nx, fine.ny))
    cur = pick(fine.cur) * R0
    dcur = pick(fine.cur @ fine.D1.T) * R0
    point = torch.stack([torch.tanh(cur / 3), torch.tanh(dcur / 10), cur / 5], -1)
    dx, dy = (x[:, None, :] - x[:, :, None]) / R0[..., None], (y[:, None, :] - y[:, :, None]) / R0[..., None]
    r2 = dx**2 + dy**2
    a = lambda c, d: c[:, :, None] * dx + d[:, :, None] * dy          # seen from the target
    b = lambda c, d: c[:, None, :] * dx + d[:, None, :] * dy          # seen from the source
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    s = torch.arange(n, dtype=x.dtype, device=x.device) * 2 * math.pi / n
    arc = (s[None, :] - s[:, None]).expand(len(x), n, n)
    pair = torch.stack([a(tx, ty), a(nx, ny), b(tx, ty), b(nx, ny), 0.2 * torch.log(r2 + eye + 1e-6),
                        torch.exp(-4 * r2), tx[:, :, None] * tx[:, None] + ty[:, :, None] * ty[:, None],
                        tx[:, :, None] * nx[:, None] + ty[:, :, None] * ny[:, None],
                        torch.cos(arc), torch.sin(arc), eye.expand(len(x), n, n)], -1)
    frame = torch.stack([torch.stack([tx, nx], -1), torch.stack([ty, ny], -1)], -2)  # (B, n, xy, tn)
    Q = Shape(torch.cat([x, y], -1)).rigid
    return point.float(), pair.float(), frame.float(), (Q @ Q.transpose(-1, -2)).float()


N_POINT, N_PAIR = 3, 11


def mlp(*w):
    layers = []
    for i in range(len(w) - 1):
        layers += [nn.Linear(w[i], w[i + 1]), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class ConvBlock(nn.Module):
    def __init__(self, width, kernel=7):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, padding_mode="circular")
        self.wide = nn.Conv1d(width, width, kernel, padding=2 * (kernel // 2), dilation=2, padding_mode="circular")
        self.mix = mlp(2 * width, 2 * width, width)

    def forward(self, h, bias):
        z = self.norm(h).transpose(1, 2)
        return h + self.mix(torch.cat([self.conv(z), self.wide(z)], 1).transpose(1, 2))


class FourierBlock(nn.Module):
    def __init__(self, width, modes=12):
        super().__init__()
        self.norm, self.modes = nn.LayerNorm(width), modes
        self.weight = nn.Parameter(torch.randn(modes, width, width, 2) / width)
        self.skip, self.mix = nn.Linear(width, width), mlp(width, 2 * width, width)

    def forward(self, h, bias):
        z = self.norm(h)
        zh = torch.fft.rfft(z, dim=1)
        m = min(self.modes, zh.shape[1])
        out = torch.zeros_like(zh)
        out[:, :m] = torch.einsum("bki,kij->bkj", zh[:, :m], torch.view_as_complex(self.weight)[:m])
        return h + self.mix(torch.fft.irfft(out, n=h.shape[1], dim=1) + self.skip(z))


class AttentionBlock(nn.Module):
    def __init__(self, width, heads=8):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.bias, self.mix = nn.Linear(width, heads), mlp(width, 4 * width, width)

    def forward(self, h, pair):
        B, n, w = h.shape
        q, k, v = self.qkv(self.n1(h)).reshape(B, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(w // self.heads) + self.bias(pair).permute(0, 3, 1, 2)
        h = h + self.out((att.softmax(-1) @ v).transpose(1, 2).reshape(B, n, w))
        return h + self.mix(self.n2(h))


BLOCKS = {"cnn": ConvBlock, "fno": FourierBlock, "attn": AttentionBlock}


class ResponseNet(nn.Module):
    def __init__(self, arch="attn", width=64, depth=4, n=32):
        super().__init__()
        self.config = dict(arch=arch, width=width, depth=depth, n=n)
        self.n = n
        self.lift, self.pair = nn.Linear(N_POINT, width), mlp(N_PAIR, width, width)
        self.blocks = nn.ModuleList(BLOCKS[arch](width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.local = nn.Linear(width, 4)
        self.target, self.source = nn.Linear(width, width), nn.Linear(width, width)
        self.kernel = mlp(width, width, 4)

    def forward(self, X):
        """X (B, 2N) at the fine resolution, N a multiple of n. Returns (B, 2n, 2n)."""
        point, pair, frame, Pr = features(X, self.n)
        B, n = len(X), self.n
        h, e = self.lift(point), self.pair(pair)
        for block in self.blocks:
            h = block(h, e)
        h = self.norm(h)
        K = self.kernel(e * self.target(h)[:, :, None] + e * self.source(h)[:, None] + e) / n
        K = K.reshape(B, n, n, 2, 2)
        i = torch.arange(n, device=K.device)
        K = K + torch.zeros_like(K).index_put_((torch.arange(B, device=K.device)[:, None], i, i), self.local(h).reshape(B, n, 2, 2))
        K = torch.einsum("bipa,bijac,bjqc->bpiqj", frame, K, frame).reshape(B, 2 * n, 2 * n)
        eye = torch.eye(2 * n, device=K.device, dtype=K.dtype)
        return Pr + (eye + K) @ (eye - Pr)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ResponseNet(**ck["net"]).to(device)
    net.load_state_dict(ck["state"])
    return net.eval(), ck

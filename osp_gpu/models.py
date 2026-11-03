"""Phase 6 six-block models; byte-for-byte tiny initialization is preserved."""
from hashlib import sha256
import json
import torch
from torch import nn
from torch.nn import functional as F
from osp_diloco.manifest import cyclic_holders


def parameter_map(model):
    return dict(sorted(model.named_parameters()))  # removes tied aliases


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32, eps=1e-5)
        self.fc1, self.fc2 = nn.Linear(32, 64), nn.Linear(64, 32)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class TransformerBlock(nn.Module):
    def __init__(self, width=128, heads=4):
        super().__init__()
        self.width, self.heads = width, heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-5), nn.LayerNorm(width, eps=1e-5)
        self.qkv, self.proj = nn.Linear(width, 3*width), nn.Linear(width, width)
        self.fc1, self.fc2 = nn.Linear(width, 4*width), nn.Linear(4*width, width)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, self.width//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, self.width))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Model(nn.Module):
    def __init__(self, kind, worker, coverage, model_size="tiny"):
        if model_size not in ("tiny", "small"): raise ValueError("unknown model size")
        super().__init__()
        self.kind = kind
        if kind == 'lm':
            width, heads = (128, 4) if model_size == 'tiny' else (512, 8)
            self.embedding, self.position = nn.Embedding(256, width), nn.Embedding(128, width)
            self.blocks = nn.ModuleDict({str(j): TransformerBlock(width, heads) for j in range(6)
                                        if worker in cyclic_holders(j, coverage)})
            self.norm, self.head = nn.LayerNorm(width, eps=1e-5), nn.Linear(width, 256, bias=False)
            self.head.weight = self.embedding.weight
        elif kind == 'residual':
            self.stem = nn.Linear(16, 32)
            self.blocks = nn.ModuleDict({str(j): ResidualBlock() for j in range(6)
                                        if worker in cyclic_holders(j, coverage)})
            self.norm, self.head = nn.LayerNorm(32, eps=1e-5), nn.Linear(32, 2)
        else:
            raise ValueError('unknown model family')

    def forward(self, x):
        if self.kind == 'lm':
            x = self.embedding(x) + self.position(torch.arange(x.shape[1], device=x.device))
        else:
            x = self.stem(x)
        for block in self.blocks.values():
            x = block(x)
        return self.head(self.norm(x))


def make_model(kind, worker, coverage, seed, model_size="tiny", device="cpu"):
    # Meta construction avoids consuming RNG or transiently initializing weights.
    with torch.device('meta'):
        model = Model(kind, worker, coverage, model_size)
    model.to_empty(device='cpu')
    if kind == 'lm':  # to_empty creates new Parameters; explicitly restore alias.
        model.head.weight = model.embedding.weight
    with torch.no_grad():
        for name, p in parameter_map(model).items():
            if name.endswith('bias'):
                p.zero_()
            elif 'norm' in name:
                p.fill_(1)
            else:
                raw = json.dumps([seed, name], separators=(',', ':')).encode()
                generator = torch.Generator(device='cpu').manual_seed(int.from_bytes(sha256(raw).digest()[:8], 'big'))
                p.normal_(0, .02, generator=generator)
    return model.to(device)

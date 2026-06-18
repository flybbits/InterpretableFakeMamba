"""True no-pretrain model definitions for control experiments.

These wrappers preserve the downstream Fake-Mamba / Transformer encoder
structures while replacing the pretrained XLS-R front-end with a randomly
initialized waveform feature extractor. This allows a cleaner control experiment
than simply omitting the checkpoint path in the original model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CITE_DIR = ROOT / "cite" / "Fake-Mamba"
if str(CITE_DIR) not in sys.path:
    sys.path.insert(0, str(CITE_DIR))

from conformer00 import PN_BiMambas, Transformer  # type: ignore


class RandomSSLFrontEnd(nn.Module):
    """A lightweight randomly initialized waveform frontend.

    Output shape matches the expected XLS-R interface: (B, T, 1024).
    It is intentionally simple and fully trainable.
    """

    def __init__(self, out_dim: int = 1024):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=10, stride=5, padding=3),
            nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(512, out_dim, kernel_size=3, stride=2, padding=1),
        )
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim

    def extract_feat(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim == 2:
            x = x.unsqueeze(1)
        feats = self.conv(x)  # (B, C, T)
        feats = feats.transpose(1, 2)  # (B, T, C)
        feats = self.norm(feats)
        return feats


class Fake_Mamba_NoPretrain(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.device = device
        self.ssl_model = RandomSSLFrontEnd(out_dim=1024)
        self.LL = nn.Linear(1024, args.emb_size)
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = PN_BiMambas(dim=144, depth=7)
        self.attention_pool = nn.Linear(144, 1)
        self.fc5 = nn.Linear(144, 2)

    def forward(self, x, return_embedding=False):
        x_ssl_feat = self.ssl_model.extract_feat(x.squeeze(-1))
        x = self.LL(x_ssl_feat)
        x = x.unsqueeze(dim=1)
        x = self.first_bn(x)
        x = self.selu(x)
        x = x.squeeze(dim=1)
        x = self.encoder(x)
        attention_weights = F.softmax(self.attention_pool(x), dim=1)
        x_pooled = torch.matmul(attention_weights.transpose(-1, -2), x).squeeze(-2)
        if return_embedding:
            return self.fc5(x_pooled), x_pooled
        return self.fc5(x_pooled)


class XLSR_Transformer_NoPretrain(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.device = device
        self.ssl_model = RandomSSLFrontEnd(out_dim=1024)
        self.LL = nn.Linear(1024, args.emb_size)
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = Transformer(dim=144, depth=12)
        self.attention_pool = nn.Linear(144, 1)
        self.fc5 = nn.Linear(144, 2)

    def forward(self, x, return_embedding=False):
        x_ssl_feat = self.ssl_model.extract_feat(x.squeeze(-1))
        x = self.LL(x_ssl_feat)
        x = x.unsqueeze(dim=1)
        x = self.first_bn(x)
        x = self.selu(x)
        x = x.squeeze(dim=1)
        x = self.encoder(x)
        attention_weights = F.softmax(self.attention_pool(x), dim=1)
        x_pooled = torch.matmul(attention_weights.transpose(-1, -2), x).squeeze(-2)
        if return_embedding:
            return self.fc5(x_pooled), x_pooled
        return self.fc5(x_pooled)

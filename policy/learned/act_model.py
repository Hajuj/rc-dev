"""A compact Action Chunking Transformer (B23): three live views + three goal views + proprio -> an action chunk.

ACT has no language input, so the goal pictures carry the task: every view goes through one ResNet-18, the
six feature maps (tagged live/goal and by camera) and a proprio token are fused by a transformer encoder, and a
decoder with one query per future step predicts, for each step, where the commanded joint target should be
relative to where it is now (six offsets) and the gripper command. No VAE: the expert is deterministic.

Pure torch + torchvision (both in the judged image); weights and normalisation statistics load from one
safetensors file, nothing from the hub.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.ops import FrozenBatchNorm2d

from policy.learned.act_config import ACTION_DIM, STATE_DIM, VIEWS, ActConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONE_CHANNELS = 512
BACKBONE_STRIDE = 32
N_IMAGES = 2 * len(VIEWS)      # live views then goal views, each in VIEWS order
JOINTS = ACTION_DIM - 1


def _sine_position(height: int, width: int, dim: int) -> torch.Tensor:
    """(height * width, dim) fixed 2-D sinusoidal embedding: half the channels for y, half for x."""
    half = dim // 2
    freqs = torch.exp(torch.arange(0, half, 2, dtype=torch.float32) * (-math.log(10000.0) / half))
    ys = torch.arange(height, dtype=torch.float32)[:, None] * freqs[None]
    xs = torch.arange(width, dtype=torch.float32)[:, None] * freqs[None]
    y = torch.cat([ys.sin(), ys.cos()], dim=1)[:, None, :].expand(height, width, -1)
    x = torch.cat([xs.sin(), xs.cos()], dim=1)[None, :, :].expand(height, width, -1)
    out = torch.cat([y, x], dim=2).reshape(height * width, -1)
    return nn.functional.pad(out, (0, dim - out.shape[1]))


class ActNet(nn.Module):
    """`forward(live, goal, state)` -> (offsets, gripper_logits), both normalised as in training."""

    def __init__(self, cfg: ActConfig, imagenet: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.backbone != "resnet18":
            raise ValueError(f"unknown backbone {cfg.backbone!r}")
        weights = "IMAGENET1K_V1" if imagenet else None     # training only: the runtime loads our own file
        trunk = resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
        self.backbone = nn.Sequential(trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool,
                                      trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4)
        self.project = nn.Conv2d(BACKBONE_CHANNELS, cfg.dim, kernel_size=1)
        grid_h = math.ceil(cfg.image_height / BACKBONE_STRIDE)
        grid_w = math.ceil(cfg.image_width / BACKBONE_STRIDE)
        self.register_buffer("position", _sine_position(grid_h, grid_w, cfg.dim), persistent=False)
        self.image_embed = nn.Parameter(torch.zeros(N_IMAGES, cfg.dim))
        self.state_embed = nn.Linear(STATE_DIM, cfg.dim)
        self.queries = nn.Parameter(torch.zeros(cfg.chunk, cfg.dim))
        layer = dict(d_model=cfg.dim, nhead=cfg.heads, dim_feedforward=cfg.feedforward, dropout=cfg.dropout,
                     batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), cfg.encoder_layers,
                                             enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), cfg.decoder_layers)
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, ACTION_DIM)
        nn.init.normal_(self.image_embed, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        # Normalisation statistics, filled by the trainer and saved with the weights.
        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))
        self.register_buffer("offset_std", torch.ones(cfg.chunk, JOINTS))

    def image_tokens(self, images: torch.Tensor, first: int) -> torch.Tensor:
        """(B, V, 3, H, W) floats in [0, 1], RGB -> (B, V * cells, dim); `first` indexes the image embedding."""
        batch, views = images.shape[:2]
        flat = (images.flatten(0, 1) - self.pixel_mean) / self.pixel_std
        features = self.project(self.backbone(flat)).flatten(2).transpose(1, 2)        # (B*V, cells, dim)
        features = features + self.position.to(features.dtype)
        features = features.view(batch, views, -1, features.shape[-1])
        features = features + self.image_embed[first:first + views, None, :].to(features.dtype)
        return features.flatten(1, 2)

    def goal_tokens(self, goal: torch.Tensor) -> torch.Tensor:
        """The goal views never change within an episode: encode them once and pass them to `decode`."""
        return self.image_tokens(goal, len(VIEWS))

    def decode(self, live: torch.Tensor, goal_tokens: torch.Tensor, state: torch.Tensor,
               ) -> tuple[torch.Tensor, torch.Tensor]:
        proprio = self.state_embed((state - self.state_mean) / self.state_std)[:, None, :]
        memory = self.encoder(torch.cat([proprio, self.image_tokens(live, 0), goal_tokens], dim=1))
        queries = self.queries[None].expand(live.shape[0], -1, -1)
        out = self.head(self.norm(self.decoder(queries, memory)))
        return out[..., :JOINTS], out[..., JOINTS]

    def forward(self, live: torch.Tensor, goal: torch.Tensor, state: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decode(live, self.goal_tokens(goal), state)

    @torch.no_grad()
    def predict(self, live: torch.Tensor, goal_tokens: torch.Tensor, state: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Offsets in radians (B, chunk, 6) from the current commanded target, and gripper commands in [0, 1]."""
        offsets, logits = self.decode(live, goal_tokens, state)
        return offsets * self.offset_std, torch.sigmoid(logits)

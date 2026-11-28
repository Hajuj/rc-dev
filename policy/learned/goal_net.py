"""Goal-reader network: three (goal, live) view pairs -> the goal-state heads of `goal_state.HEAD_SIZES`.

The goal views are taken with the arm at HOME, like the first live frame, so each goal picture is pixel-aligned
with its live picture and differs only where parts moved. Each view enters as goal and live stacked (6 channels).

A shared ResNet-18 trunk encodes each view; a coarse spatial grid of its last feature map (not a single pooled
vector, so "which seat" survives), plus a per-view embedding, feeds one fused vector and a linear head per output.
Built with torchvision from the judged image; weights come from `/weights`, never from a hub.
"""
from __future__ import annotations

from typing import Any

from policy.learned.goal_state import HEAD_SIZES

VIEWS: tuple[str, ...] = ("wrist", "left", "right")
IMAGE_SIZE: tuple[int, int] = (360, 640)     # height, width of the engine's goal views
GRID: tuple[int, int] = (3, 5)               # pooled grid kept per view
FEATURES = 512                               # ResNet-18 trunk width
FUSED = 768
CHANNELS = 6                                 # goal RGB + live RGB of the same camera
PIXEL_MEAN, PIXEL_STD = 0.5, 0.25


def build_net() -> Any:
    """The module (torch is imported here so the rest of `policy/learned` loads without it)."""
    import torch
    import torchvision
    from torch import nn

    class GoalNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            trunk = torchvision.models.resnet18(weights=None)
            trunk.conv1 = nn.Conv2d(CHANNELS, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.trunk = nn.Sequential(*list(trunk.children())[:-2])
            self.pool = nn.AdaptiveAvgPool2d(GRID)
            self.view_proj = nn.Linear(FEATURES * GRID[0] * GRID[1], FUSED)
            self.view_embed = nn.Parameter(torch.zeros(len(VIEWS), FUSED))
            self.fuse = nn.Sequential(nn.LayerNorm(FUSED * len(VIEWS)), nn.Linear(FUSED * len(VIEWS), FUSED),
                                      nn.GELU(), nn.Dropout(0.1), nn.Linear(FUSED, FUSED), nn.GELU())
            self.heads = nn.ModuleDict({name: nn.Linear(FUSED, slots * classes)
                                        for name, (slots, classes) in HEAD_SIZES.items()})

        def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
            """images: (batch, views, 6, H, W) = goal then live per view, already normalised. Returns head -> (batch, slots, classes)."""
            batch, views = images.shape[:2]
            features = self.pool(self.trunk(images.flatten(0, 1))).flatten(1)
            per_view = torch.nn.functional.gelu(self.view_proj(features)).view(batch, views, FUSED) + self.view_embed
            fused = self.fuse(per_view.flatten(1))
            return {name: head(fused).view(batch, *HEAD_SIZES[name]) for name, head in self.heads.items()}

    return GoalNet()


def normalise(images_uint8: Any) -> Any:
    """(…, H, W, C) uint8 tensor -> (…, C, H, W) float tensor in the network's input range."""
    x = images_uint8.float().div(255.0)
    x = x.movedim(-1, -3)
    return (x - PIXEL_MEAN) / PIXEL_STD

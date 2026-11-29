"""Scene-reader network: one wrist frame -> dense maps of part centres, fixture keypoints and per-part attributes.

CenterNet-style: a ResNet-18 trunk with a small top-down pyramid gives a stride-4 feature map; 1x1 heads predict
- `parts`: one centre heatmap per kit id,
- `keypoints`: one heatmap per fixture keypoint (`scene_geometry.FIXTURE_KEYPOINTS`),
- `offset`: sub-cell position of the centre (shared by parts and keypoints),
- `state`: how the part rests (`STATES`),
- `direction`: the image direction of the part's yaw axis as (cos kφ, sin kφ) for k = 1, 2, 6 (the part's symmetry),
- `tilt`: for a bolt on its head, how far it leans from vertical (rad); such a bolt leans on the fixture.

The wrist camera moves, so apparent size alone cannot tell an M24 nut from an M36: a fourth input channel carries,
per pixel, the distance along the viewing ray to the tabletop, computed from the FK camera pose (`table_range`).
Built with torchvision from the judged image; weights come from `/weights`, never from a hub.
"""
from __future__ import annotations

from typing import Any

from policy.learned.goal_state import KIT_IDS
from policy.learned.scene_geometry import FIXTURE_KEYPOINTS

IMAGE_SIZE: tuple[int, int] = (360, 640)     # height, width of the wrist frame
STRIDE = 4
STATES: tuple[str, ...] = ("flat", "on_edge", "lying", "on_head", "leaning", "head_up")
SYMMETRY_ORDERS: tuple[int, ...] = (1, 2, 6)
PYRAMID_WIDTH = 96
PIXEL_MEAN, PIXEL_STD = 0.5, 0.25
RANGE_MEAN_M, RANGE_STD_M, RANGE_MAX_M = 0.7, 0.3, 2.5
HEADS: dict[str, int] = {"parts": len(KIT_IDS), "keypoints": len(FIXTURE_KEYPOINTS), "offset": 2,
                         "state": len(STATES), "direction": 2 * len(SYMMETRY_ORDERS), "tilt": 1}
HEAT_BIAS = -2.19                            # sigmoid(-2.19) = 0.1: heatmaps start near empty (focal-loss prior)


def table_range(camera: Any, height: int = IMAGE_SIZE[0], width: int = IMAGE_SIZE[1]) -> Any:
    """(B, 1, H, W) normalised distance from the camera to the tabletop along each pixel's ray.

    `camera`: (B, 5) tensor = [camera height above the table (m), R[2,0], R[2,1], R[2,2], focal (px)], where R's
    columns are the camera axes in the base frame (MuJoCo convention: x right, y up, looking along -z).
    """
    import torch

    v, u = torch.meshgrid(torch.arange(height, device=camera.device, dtype=camera.dtype) + 0.5,
                          torch.arange(width, device=camera.device, dtype=camera.dtype) + 0.5, indexing="ij")
    focal = camera[:, 4].view(-1, 1, 1)
    x = (u - width / 2.0) / focal
    y = -(v - height / 2.0) / focal
    norm = torch.sqrt(x * x + y * y + 1.0)
    down = -(camera[:, 1].view(-1, 1, 1) * x + camera[:, 2].view(-1, 1, 1) * y - camera[:, 3].view(-1, 1, 1)) / norm
    distance = camera[:, 0].view(-1, 1, 1) / down.clamp(min=1e-3)
    distance = torch.where(down > 1e-3, distance, torch.full_like(distance, RANGE_MAX_M)).clamp(max=RANGE_MAX_M)
    return ((distance - RANGE_MEAN_M) / RANGE_STD_M).unsqueeze(1)


def camera_vector(position_z: float, rotation: Any, focal_px: float, table_z: float) -> list[float]:
    """The five numbers `table_range` needs, from a camera pose (rotation: 3x3, columns = camera axes)."""
    return [float(position_z - table_z), float(rotation[2][0]), float(rotation[2][1]), float(rotation[2][2]),
            float(focal_px)]


def normalise(images_uint8: Any) -> Any:
    """(B, H, W, 3) uint8 RGB tensor -> (B, 3, H, W) float tensor in the network's input range."""
    x = images_uint8.float().div(255.0).movedim(-1, -3)
    return (x - PIXEL_MEAN) / PIXEL_STD


def build_net() -> Any:
    """The module (torch is imported here so the rest of `policy/learned` loads without it)."""
    import torch
    import torchvision
    from torch import nn

    class SceneNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            trunk = torchvision.models.resnet18(weights=None)
            trunk.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.stem = nn.Sequential(trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool)
            self.stages = nn.ModuleList([trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4])
            self.lateral = nn.ModuleList([nn.Conv2d(c, PYRAMID_WIDTH, 1) for c in (64, 128, 256, 512)])
            self.smooth = nn.ModuleList([
                nn.Sequential(nn.Conv2d(PYRAMID_WIDTH, PYRAMID_WIDTH, 3, padding=1, bias=False),
                              nn.BatchNorm2d(PYRAMID_WIDTH), nn.ReLU(inplace=True)) for _ in range(3)])
            self.heads = nn.ModuleDict({
                name: nn.Sequential(nn.Conv2d(PYRAMID_WIDTH, PYRAMID_WIDTH, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(PYRAMID_WIDTH, channels, 1)) for name, channels in HEADS.items()})
            for name in ("parts", "keypoints"):
                nn.init.constant_(self.heads[name][-1].bias, HEAT_BIAS)

        def forward(self, images: torch.Tensor, camera: torch.Tensor) -> dict[str, torch.Tensor]:
            """images: (B, 3, H, W) normalised RGB; camera: (B, 5) (see `table_range`).
            Returns head name -> (B, channels, H / 4, W / 4); heatmaps are logits."""
            x = torch.cat([images, table_range(camera, images.shape[-2], images.shape[-1]).to(images.dtype)], dim=1)
            x = self.stem(x)
            features = []
            for stage in self.stages:
                x = stage(x)
                features.append(x)
            top = self.lateral[3](features[3])
            for level in (2, 1, 0):
                lateral = self.lateral[level](features[level])
                top = self.smooth[level](lateral + nn.functional.interpolate(top, size=lateral.shape[-2:],
                                                                             mode="nearest"))
            return {name: head(top) for name, head in self.heads.items()}

    return SceneNet()

from __future__ import annotations

import os
from typing import Any

from rc_sdk.policy import Policy

GIB = 1024 ** 3
MAX_PROBE_GIB = 60
CHUNK_BYTES = 2 * GIB


class MemProbePolicy(Policy):
    def load(self) -> None:
        import numpy as np
        import torch

        total_gib = int(os.environ.get("RC_MEMPROBE_GIB", str(MAX_PROBE_GIB)))
        if not 0 <= total_gib <= MAX_PROBE_GIB:
            raise ValueError(f"RC_MEMPROBE_GIB must be in [0, {MAX_PROBE_GIB}]")
        self._gpu_buffers: list[Any] = []
        self._cpu_buffers: list[Any] = []
        if not total_gib or not torch.cuda.is_available():
            print("[memprobe] allocation skipped (CUDA unavailable or probe disabled)", flush=True)
            return

        total_bytes = total_gib * GIB
        cpu_bytes = total_bytes // 6
        gpu_bytes = total_bytes - cpu_bytes
        for start in range(0, gpu_bytes, CHUNK_BYTES):
            tensor = torch.empty(min(CHUNK_BYTES, gpu_bytes - start), dtype=torch.uint8, device="cuda")
            self._gpu_buffers.append(tensor.fill_(1))
        torch.cuda.synchronize()
        for start in range(0, cpu_bytes, CHUNK_BYTES):
            self._cpu_buffers.append(np.ones(min(CHUNK_BYTES, cpu_bytes - start), dtype=np.uint8))
        print(f"[memprobe] allocated {total_gib} GiB: GPU {gpu_bytes / GIB:.2f} GiB, "
              f"CPU {cpu_bytes / GIB:.2f} GiB; excludes runtime overhead", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}

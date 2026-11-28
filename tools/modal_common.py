"""Shared Modal pieces: the image with our code, the HF secret, the output volume.

Every function that produces weights or data attaches HF_SECRET and calls tools.hf_push.push(...)
itself when it finishes (board=False: Modal has no git checkout). The local entrypoint then calls
tools.hf_push.record_on_board(...) so the publish lands on BOARD.md. With `modal run --detach` the
local process may be gone; the PUSHED line is in the Modal logs; pin it with record_on_board by hand.
Once per workspace: modal secret create huggingface HF_TOKEN=$HF_TOKEN
"""
from __future__ import annotations

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

HF_SECRET = modal.Secret.from_name("huggingface")
OUT_VOLUME = modal.Volume.from_name("rc-out", create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=1.0,<2", "numpy")
    .add_local_python_source("policy", "tools")
)

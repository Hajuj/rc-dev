"""Datagen on Modal: expert rollouts -> LeRobot episodes + perception labels -> HF dataset. Scaffold (B20).

    modal run tools/datagen/modal_app.py --task bolt_to_tray --seeds 0-99 --repo-name datagen-smoke
"""
from __future__ import annotations

from pathlib import Path

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.modal_common import HF_SECRET, OUT_VOLUME, base_image

app = modal.App("rc-datagen")


@app.function(image=base_image, gpu="L4", secrets=[HF_SECRET], volumes={"/out": OUT_VOLUME}, timeout=6 * 3600)
def generate(task: str, seeds: str, repo_name: str, push_every: int = 0) -> dict:
    from policy.common.kit import SIMREADY_ATTRIBUTION
    from tools.hf_push import push

    out = Path("/out") / repo_name
    out.mkdir(parents=True, exist_ok=True)
    # TODO(Mohamad, B20/B21): start the engine (EGL), run tools.expert.Expert per seed, write LeRobot episodes and
    # perception labels to `out`; when push_every > 0, push("dataset", out, repo_name, board=False) every
    # push_every episodes so a crash overnight loses little.
    (out / "README.md").write_text(f"# {repo_name}\n\nTask {task}, seeds {seeds}.\n\nParts: {SIMREADY_ATTRIBUTION}\n")
    OUT_VOLUME.commit()
    return push("dataset", out, repo_name, message=f"datagen {task} seeds {seeds}", board=False).as_dict()


@app.local_entrypoint()
def main(task: str = "bolt_to_tray", seeds: str = "0-9", repo_name: str = "datagen-smoke") -> None:
    from tools.hf_push import PushResult, record_on_board

    result = PushResult(**generate.remote(task, seeds, repo_name))
    record_on_board(result, f"datagen {task} seeds {seeds}")

"""Package a B42 adapter with its unchanged local base, then publish and pull it."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.hf_pull import pull
from tools.hf_push import push

REPO_NAME = "rc-cosmos3-b42"
BASE_DIR = "base"
ADAPTER_DIR = "adapter"


def _update(path: Path, **fields) -> None:
    data = json.loads(path.read_text())
    data.update(fields)
    path.write_text(json.dumps(data, indent=2) + "\n")


def package(root: Path, base: Path, checkpoint: Path, model: tuple[str, str]) -> None:
    base_out, adapter_out = root / BASE_DIR, root / ADAPTER_DIR
    shutil.copytree(base, base_out, ignore=shutil.ignore_patterns(".cache", "__pycache__"))
    shutil.copytree(checkpoint, adapter_out, ignore=shutil.ignore_patterns("README.md"))
    for required in ("LICENSE", "NOTICE"):
        if not (base_out / required).is_file():
            raise ValueError(f"Missing base model {required}")
    (base_out / "ORIGIN.txt").write_text(f"{model[0]}@{model[1]}\nLicense: OpenMDW-1.1; see LICENSE and NOTICE.\n")
    _update(base_out / "config.json", tokenizer_name="/weights/base/tokenizer")
    _update(adapter_out / "config.json", pretrained_path="/weights/base", tokenizer_name="/weights/base/tokenizer",
            gradient_checkpointing=False)
    _update(adapter_out / "adapter_config.json", base_model_name_or_path="/weights/base")
    (root / "README.md").write_text(
        "---\nlicense: other\nlicense_name: openmdw1.1-license\n"
        "license_link: https://openmdw.ai/license/1-1/\n---\n"
        "# Reality Check Cosmos3-Edge\n\n"
        "Offline snapshot: unchanged Cosmos3-Edge in `base/`, B42 LoRA and action heads in `adapter/`. "
        "The base licence and provenance are in `base/LICENSE`, `base/NOTICE`, and `base/ORIGIN.txt`.\n"
    )


def publish_and_pull(base: Path, checkpoint: Path, model: tuple[str, str], release_root: Path) -> dict:
    from huggingface_hub import HfApi

    with TemporaryDirectory() as work:
        folder = Path(work)
        package(folder, base, checkpoint, model)
        result = push("model", folder, REPO_NAME, message=f"B42 Cosmos3-Edge {checkpoint.name}", board=False)
    info = HfApi(token=False).model_info(result.repo_id, revision=result.sha)
    if info.private or info.gated:
        raise ValueError("Published checkpoint is not public and ungated")
    _, revision = pull(result.repo_id, result.sha, out_dir=release_root / result.sha)
    if revision != result.sha:
        raise ValueError("Pulled a different checkpoint revision")
    return {"repo": result.repo_id, "revision": revision, "checkpoint": checkpoint.name}

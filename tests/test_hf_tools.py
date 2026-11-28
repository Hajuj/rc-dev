"""hf_push folder checks and BOARD.md insertion (offline), plus an opt-in end-to-end run.

End to end (needs HF_TOKEN with write access to HF_ORG; creates and deletes a dummy repo):
    RC_HF_E2E=1 pytest -q tests/test_hf_tools.py -k e2e
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

from tools import hf_push
from tools.hf_push import PushResult, check_model_folder, insert_board_line, is_ignored


def _write(root: Path, rel: str, data: str | bytes = "x") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())


def _checks(report) -> set[str]:
    return {check for check, _ in report.errors}


def test_minimal_model_passes(tmp_path: Path) -> None:
    _write(tmp_path, "config.json", "{}")
    _write(tmp_path, "model.safetensors", b"\0" * 8)
    assert check_model_folder(tmp_path).errors == []


def test_model_without_safetensors_or_config_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "policy/model.pt", b"\0")
    _write(tmp_path, "perception/model.safetensors", b"\0")
    assert {"weights", "config"} <= _checks(check_model_folder(tmp_path))


def test_rejected_formats_and_hub_ids(tmp_path: Path) -> None:
    _write(tmp_path, "config.json", json.dumps({"vlm_model_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                                                "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1"}))
    _write(tmp_path, "model.safetensors", b"\0")
    _write(tmp_path, "extra.zip", b"\0")
    assert {"formats", "hub_ids"} <= _checks(check_model_folder(tmp_path))


def test_local_path_is_not_a_hub_id(tmp_path: Path) -> None:
    _write(tmp_path, "config.json", json.dumps({"vlm_model_name": "/weights/smolvlm"}))
    _write(tmp_path, "model.safetensors", b"\0")
    assert check_model_folder(tmp_path).errors == []


def test_tokenizer_and_license_required(tmp_path: Path) -> None:
    _write(tmp_path, "base/config.json", json.dumps({"vocab_size": 100}))
    _write(tmp_path, "base/model.safetensors", b"\0")
    _write(tmp_path, "base/ORIGIN.txt", "org/model@abc")
    assert {"tokenizer", "license"} <= _checks(check_model_folder(tmp_path))
    _write(tmp_path, "base/tokenizer.json", "{}")
    _write(tmp_path, "base/LICENSE", "Apache-2.0")
    assert check_model_folder(tmp_path).errors == []


def test_caches_and_trainer_state_are_skipped() -> None:
    assert is_ignored(".cache/huggingface/x")
    assert is_ignored("policy/__pycache__/a.pyc")
    assert is_ignored("checkpoint-500/model.safetensors")
    assert is_ignored("run/optimizer.pt")
    assert not is_ignored("perception/model.safetensors")


def test_board_line_lands_under_hf_publishes() -> None:
    board = "## Pinned\n- **Best score:** none\n- **HF publishes** (...):\n  - old\n\n## Decisions\n- d\n"
    out = insert_board_line(board, "  - new")
    assert out.index("  - old") < out.index("  - new") < out.index("## Decisions")


def test_missing_token_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    with pytest.raises(hf_push.PushError) as err:
        hf_push.get_token()
    assert err.value.code == 2


@pytest.mark.skipif(os.environ.get("RC_HF_E2E") != "1" or not os.environ.get("HF_TOKEN"),
                    reason="set RC_HF_E2E=1 and HF_TOKEN to run against the Hub")
def test_e2e_push_pull_delete(tmp_path: Path) -> None:
    from huggingface_hub import HfApi

    from tools.hf_pull import pull

    src = tmp_path / "src"
    _write(src, "config.json", json.dumps({"dummy": True}))
    _write(src, "sub/model.safetensors", b"\0" * 16)
    _write(src, "sub/config.json", "{}")
    name = f"rc-dummy-{uuid.uuid4().hex[:8]}"
    result: PushResult = hf_push.push("model", src, name, message="e2e dummy", board=False)
    try:
        assert len(result.sha) == 40
        out, sha = pull(result.repo_id, result.sha, tmp_path / "weights", read_only=False)
        assert sha == result.sha
        assert (out / "sub" / "model.safetensors").read_bytes() == b"\0" * 16
        assert not (out / ".cache").exists()
        info = HfApi().model_info(result.repo_id)
        assert not info.private and not info.gated
    finally:
        HfApi().delete_repo(result.repo_id, repo_type="model")

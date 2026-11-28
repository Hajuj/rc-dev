import json

import pytest

from tools.run_meta import app_tags, max_gpus, modal_workspace, record_run


def test_max_gpus_unset_keeps_tool_default():
    assert max_gpus(10, {}) == 10
    assert max_gpus(10, {"RC_MODAL_MAX_GPUS": ""}) == 10


def test_max_gpus_override_and_validation():
    assert max_gpus(10, {"RC_MODAL_MAX_GPUS": "40"}) == 40
    with pytest.raises(ValueError):
        max_gpus(10, {"RC_MODAL_MAX_GPUS": "0"})


def test_workspace_label_precedence():
    env = {"RC_MODAL_WORKSPACE": "hajuj", "MODAL_TOKEN_ID": "ak-1234567890xyz", "MODAL_PROFILE": "matteo"}
    assert modal_workspace(env) == "hajuj"
    env.pop("RC_MODAL_WORKSPACE")
    assert modal_workspace(env) == "token:ak-1234567"
    env.pop("MODAL_TOKEN_ID")
    assert modal_workspace(env) == "matteo"


def test_tags_never_carry_the_token_secret():
    env = {"MODAL_TOKEN_ID": "ak-abc", "MODAL_TOKEN_SECRET": "as-SECRET", "RC_PERSON": "Devin"}
    tags = app_tags("rc-eval", env)
    assert tags["person"] == "Devin" and tags["run"] == "rc-eval"
    assert "SECRET" not in json.dumps(tags)


def test_record_run_writes_meta_and_spend(tmp_path):
    env = {"RC_PERSON": "Mohamad", "MODAL_PROFILE": "hajuj", "MODAL_TOKEN_SECRET": "as-SECRET"}
    run_dir = record_run("smoke", "rc-engine", 8, 123.45, 0.5, {"gl": "egl"}, runs_dir=tmp_path, environ=env, now=0)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["workspace"] == "hajuj" and meta["person"] == "Mohamad" and meta["max_gpus"] == 8
    assert meta["gl"] == "egl" and run_dir.name.endswith("-smoke")
    record_run("smoke2", "rc-eval", 1, 1.0, None, runs_dir=tmp_path, environ=env, now=0)
    spend = (tmp_path / "SPEND.md").read_text()
    assert spend.count("| Mohamad | hajuj |") == 2 and spend.count("Per-run log") == 1
    assert "SECRET" not in spend

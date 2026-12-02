"""tools/eval/judged_image.py pure helpers: image digest from release.json, latency summary, policy env. No Modal calls."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("modal")

from tools.eval import judged_image as ji  # noqa: E402

DIGEST = "sha256:" + "a" * 64
RELEASE = {"release_id": "rc-policy-vX", "image": {
    "repository": "ghcr.io/example/rc-policy", "tag": "vX", "manifest_digest": DIGEST,
    "platform_digests": {"linux/amd64": "sha256:" + "b" * 64, "linux/arm64": "sha256:" + "c" * 64},
    "config_digests": {"linux/amd64": "sha256:" + "d" * 64, "linux/arm64": "sha256:" + "e" * 64}}}


def test_image_ref_pins_the_manifest_digest_and_amd64_digests() -> None:
    ref = ji.image_ref(RELEASE)
    assert ref["ref"] == f"ghcr.io/example/rc-policy@{DIGEST}"
    assert ref["platform_digest"] == "sha256:" + "b" * 64
    assert ref["config_digest"] == "sha256:" + "d" * 64
    assert ji.image_ref(RELEASE, "linux/arm64")["platform_digest"] == "sha256:" + "c" * 64


def test_image_ref_rejects_a_tag_or_short_digest() -> None:
    bad = json.loads(json.dumps(RELEASE))
    bad["image"]["manifest_digest"] = "v13"
    with pytest.raises(ValueError):
        ji.image_ref(bad)
    bad["image"]["manifest_digest"] = "sha256:abc"
    with pytest.raises(ValueError):
        ji.image_ref(bad)


def test_pack_release_json_parses_when_present() -> None:
    path = Path(ji.RELEASE_JSON)
    if not path.exists():
        pytest.skip("pack/ not unzipped")
    ref = ji.image_ref(json.loads(path.read_text()))
    assert ref["ref"].startswith(ref["repository"] + "@sha256:")


def test_percentile_and_latency_summary() -> None:
    values = [float(v) for v in range(1, 101)]
    assert ji.percentile(values, 50) == pytest.approx(50.5)
    assert ji.percentile(values, 95) == pytest.approx(95.05)
    assert ji.percentile([7.0], 95) == 7.0
    summary = ji.latency_summary([10.0, 20.0, 30.0, 40.0])
    assert summary == {"n": 4, "p50_ms": 25.0, "p95_ms": 38.5, "max_ms": 40.0}
    assert ji.latency_summary([])["p95_ms"] is None
    with pytest.raises(ValueError):
        ji.percentile([], 50)


def test_summarize_takes_max_load_and_peaks_over_starts() -> None:
    starts = [{"load_s": 2.0, "act_ms": [1.0, 3.0], "peak_cpu_gib": 1.0, "peak_gpu_gib": 0.5, "peak_total_gib": 1.4},
              {"load_s": 3.5, "act_ms": [2.0], "peak_cpu_gib": 0.9, "peak_gpu_gib": 0.7, "peak_total_gib": 1.5,
               "scratch_gib": 0.1}]
    out = ji.summarize(starts)
    assert out["load_s"] == [2.0, 3.5] and out["load_s_max"] == 3.5 and out["load_s_sum"] == 5.5
    assert (out["peak_cpu_gib"], out["peak_gpu_gib"], out["peak_total_gib"]) == (1.0, 0.7, 1.5)
    assert out["act"]["n"] == 3 and out["act"]["max_ms"] == 3.0
    assert out["peak_scratch_gib"] == 0.1


def test_policy_env_overlays_runner_env_and_drops_modal_keys() -> None:
    image_env = ["PATH=/opt/venv/bin:/usr/bin", "HF_HUB_OFFLINE=0", "NVIDIA_VISIBLE_DEVICES=all"]
    env = ji.policy_env(image_env, [("HF_HUB_OFFLINE", "1"), ("RC_WEIGHTS_DIR", "/weights")],
                        {"NVIDIA_VISIBLE_DEVICES": "GPU-1", "MODAL_TASK_ID": "x"})
    assert env == {"PATH": "/opt/venv/bin:/usr/bin", "HF_HUB_OFFLINE": "1", "RC_WEIGHTS_DIR": "/weights",
                   "NVIDIA_VISIBLE_DEVICES": "GPU-1"}
    fallback = ji.fallback_image_env({"MODAL_TASK_ID": "x", "PYTHONPATH": "/pkg", "OMP_NUM_THREADS": "2", "A": "1"})
    assert fallback == ["A=1"]


def test_readyz_state_matches_the_runner() -> None:
    assert ji.readyz_state(200, {"ready": True, "contract": "v0", "schema_version": 3}) == "ready"
    assert ji.readyz_state(200, {"ready": True, "contract": "v0", "schema_version": 2}) == "contract_mismatch"
    assert ji.readyz_state(503, {"ready": False}) == "not_ready"
    assert ji.readyz_state(503, {"ready": False, "error": "boom"}) == "load_error"


def test_policy_output_drops_runtime_request_lines_only() -> None:
    log = '[rc_runtime] 127.0.0.1 "POST /act HTTP/1.1" 200 -\nloading model\n[rc_sdk] 1.2.3.4 "GET /readyz HTTP/1.1" 200 -\n' \
          '[rc_runtime] 127.0.0.1 "POST /act HTTP/1.1" 500 -\nTraceback (most recent call last):'
    assert ji.policy_output(log).splitlines() == [
        "loading model", '[rc_runtime] 127.0.0.1 "POST /act HTTP/1.1" 500 -', "Traceback (most recent call last):"]


def test_opt_in_latency_probe_reuses_judged_submission_and_weights(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ji, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ji, "IMAGE", ji.image_ref(RELEASE))
    monkeypatch.setattr(ji, "_runner_launch", lambda: SimpleNamespace(POLICY_ENV=[]))
    monkeypatch.setattr(ji, "_git", lambda *args: b"code-sha")
    monkeypatch.setattr(ji, "submission_tar", Mock(return_value=b"submission"))
    monkeypatch.setattr(ji, "_sample_obs", dict)
    monkeypatch.setattr(ji, "registry_image_env", lambda image: [])
    monkeypatch.setattr(ji, "_london_hhmm", lambda: "0000")
    monkeypatch.setattr(ji, "fetch_weights", SimpleNamespace(remote=Mock(return_value={
        "ok": True, "sha": "model-sha", "key": "snapshot", "files": 1, "bytes": 1, "cached": True, "seconds": 0,
    })))
    runs = Mock(return_value={"gpu": "GPU", "driver": "driver", "env_source": "test", "starts": []})
    latency = {"returncode": 0, "output": "1 passed"}
    replay = Mock(return_value=latency)
    monkeypatch.setattr(ji, "judged_run", SimpleNamespace(remote=runs))
    monkeypatch.setattr(ji, "judged_latency", SimpleNamespace(remote=replay))
    result = tmp_path / "runs" / "0000-judged-image" / "result.json"

    ji.main(weights_repo="JobSeekers/rc-act-sean-v2")
    replay.assert_not_called()
    assert "act_latency_pytest" not in json.loads(result.read_text())

    ji.main(weights_repo="JobSeekers/rc-act-sean-v2", act_latency_test=True)
    replay.assert_called_once_with(*runs.call_args.args[:2])
    assert json.loads(result.read_text())["act_latency_pytest"] == latency

    for code, output in [(1, "1 failed"), (5, "no tests ran")]:
        replay.return_value = {"returncode": code, "output": output}
        with pytest.raises(SystemExit) as exc:
            ji.main(weights_repo="JobSeekers/rc-act-sean-v2", act_latency_test=True)
        assert exc.value.code == 1
        report = json.loads(result.read_text())
        assert report["ok"] is False
        assert report["errors"] == [f"ACT latency pytest exited with code {code}"]
        assert report["act_latency_pytest"] == replay.return_value

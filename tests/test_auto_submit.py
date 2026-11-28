"""Tests for tools/submit/auto_submit.py against a local mocked HTTP server."""
from __future__ import annotations

import datetime as dt
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from tools.submit import auto_submit as mod

SAMPLE_BOARD = """# BOARD

## Pinned
- **Best score:** none yet
- **Last submission:** Sat 13:59 scored (B01, Ricktho): old line
- **HF publishes** (tools/hf_push.py appends here: time, repo, revision, what):
  - Sat 12:38 [Matteo] model `JobSeekers/rc-policy-weights` @ `a67a2c5dee192e70beb93ebf559ee45835dc0eab`: starter
  - Sat 13:10 [Mohamad] dataset `JobSeekers/rc-expert-v1` @ `1111111111111111111111111111111111111111`: dataset should be ignored
  - Sat 14:20 [Matteo] model `JobSeekers/rc-policy-weights` @ `bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb`: v2 weights

## Decisions
- keep this intact
"""

SAMPLE_RESULTS = """# Results ledger (append only)

| time | dev commit | sub branch | HF rev | tasks / pack | seeds | completion | mean Q | median steps | act p95 ms | peak GiB | leaderboard | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sat 13:59 | 04e137d | main@04e137d | a67a2c5 | judged: 2 public + 4 hidden | judged | 0/24 | – | 1200 (public) | 3 | 3.4 | 0.00 | B01 |
"""

TEST_COOKIE = "ee_session=super_secret_token_value_987654321"
TEST_COMMIT = "0123456789abcdef0123456789abcdef01234567"
TEST_REPO_URL = "https://github.com/Hajuj/rc-dev"
TEST_SESSION_ID = "test-session"
SESSION_API = f"/api/sessions/{TEST_SESSION_ID}/rc/"


@pytest.fixture(autouse=True)
def isolated_engineexchange_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EE_BASE_URL", "EE_SESSION_COOKIE", "EE_SESSION_ID", "EE_SUBMIT_BODY_MAP", "EE_COOKIE_FILE"):
        monkeypatch.delenv(name, raising=False)


class MockEngineExchange:
    """In-process HTTP server mocking EngineExchange's /api/* endpoints."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.auth_response: tuple[int, Any] = (200, {"user": {"name": "Test"}, "expires": "2026-12-31T00:00:00Z"})
        self.auth_cookies: list[str] = []
        self.submissions_list: list[dict[str, Any]] = []
        self.cooldown_response: tuple[int, Any] = (404, {"error": "unknown route"})
        self.rules_response: tuple[int, Any] = (200, {"runtime_mode": "pinned_image"})
        self.post_responses: list[tuple[int, Any]] = []
        self.get_sub_responses: dict[str, list[tuple[int, Any]]] = {}
        self.log_responses: dict[str, tuple[int, Any]] = {}
        self.rank_response: tuple[int, Any] = (200, {"rank": 2, "score": 74.25, "position": 1})
        self._lock = threading.Lock()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, payload: Any, cookies: tuple[str, ...] = ()) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for cookie in cookies:
                    self.send_header("Set-Cookie", cookie)
                self.end_headers()
                self.wfile.write(raw)

            def _record(self, method: str, body: Any = None) -> None:
                with parent._lock:
                    parent.requests.append(
                        {
                            "method": method,
                            "path": self.path,
                            "cookie": self.headers.get("Cookie"),
                            "origin": self.headers.get("Origin"),
                            "referer": self.headers.get("Referer"),
                            "body": body,
                        }
                    )

            def do_GET(self) -> None:  # noqa: N802
                self._record("GET")
                if self.path == "/api/auth/session":
                    self._send(*parent.auth_response, tuple(parent.auth_cookies))
                    return
                path = "/api/" + self.path.removeprefix(SESSION_API) if self.path.startswith(SESSION_API) else self.path
                if path == "/api/submission-cooldown":
                    self._send(*parent.cooldown_response)
                    return
                if path == "/api/rules":
                    self._send(*parent.rules_response)
                    return
                if path == "/api/submissions?limit=50":
                    with parent._lock:
                        data = list(parent.submissions_list)
                    self._send(200, data)
                    return
                if path == "/api/rank":
                    code, payload = parent.rank_response
                    self._send(code, payload)
                    return
                if path.startswith("/api/submissions/") and path.endswith("/log"):
                    sub_id = path.split("/")[3]
                    code, payload = parent.log_responses.get(sub_id, (404, {"error": "not found"}))
                    self._send(code, payload)
                    return
                if path.startswith("/api/submissions/"):
                    sub_id = path.split("/")[3]
                    with parent._lock:
                        queue = parent.get_sub_responses.get(sub_id)
                        if not queue:
                            code, payload = 404, {"error": "submission not found"}
                        elif len(queue) > 1:
                            code, payload = queue.pop(0)
                        else:
                            code, payload = queue[0]
                    self._send(code, payload)
                    return
                self._send(404, {"error": "unknown route"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                self._record("POST", body=body)
                if self.path in ("/api/submissions", f"{SESSION_API}submissions"):
                    with parent._lock:
                        if parent.post_responses:
                            code, payload = parent.post_responses.pop(0)
                        else:
                            code, payload = 500, {"error": "no mock response configured"}
                    self._send(code, payload)
                    return
                self._send(404, {"error": "unknown route"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)

    def posts(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST"]


@pytest.fixture
def mock_ee() -> MockEngineExchange:
    server = MockEngineExchange()
    try:
        yield server
    finally:
        server.close()


def _make_workspace(tmp_path: Path) -> tuple[Path, Path]:
    board = tmp_path / "BOARD.md"
    board.write_text(SAMPLE_BOARD, encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    results = docs / "results.md"
    results.write_text(SAMPLE_RESULTS, encoding="utf-8")
    return board, results


def _pass_pytest(_root: Path) -> mod.GateResult:
    return mod.GateResult(name="pytest -q", ok=True, returncode=0, output="10 passed")


def _pass_prepare(_root: Path, _model: str, _rev: str) -> mod.GateResult:
    return mod.GateResult(name="prepare_submission.py", ok=True, returncode=0, output="...\nALL PASS")


def _scored_submission(sub_id: int = 101) -> dict[str, Any]:
    return {
        "id": sub_id,
        "state": "scored",
        "accepted_at": "2026-11-28T14:45:00Z",
        "score_total": 74.25,
        "public_task_scores": {"bolt_to_tray": 82.5, "bolt_and_nut": 66.0},
        "hidden_task_scores": {"1": 75.0, "2": 72.0, "3": 70.0, "4": 80.0},
        "evaluation_summary": {
            "public": [
                {"task": "bolt_to_tray", "repetition": 0, "success": True, "steps": 140, "quality": 0.92},
                {"task": "bolt_to_tray", "repetition": 1, "success": True, "steps": 160, "quality": 0.88},
                {"task": "bolt_and_nut", "repetition": 0, "success": False, "steps": 1200, "quality": None},
            ],
            "resources": {
                "memory_peak_gib": 4.2,
                "act_ms": {"calls": 300, "p50": 5.0, "p95": 12.0},
            },
        },
    }


def test_happy_path_live_submit_polls_and_logs(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    now = dt.datetime(2026, 11, 28, 14, 45, tzinfo=dt.timezone.utc)
    # Previous submission was > 60 min ago -> cooldown clear.
    mock_ee.submissions_list = [
        {"id": 99, "state": "scored", "accepted_at": "2026-11-28T13:30:00Z"}
    ]
    mock_ee.cooldown_response = (200, {"remaining_seconds": 0})
    mock_ee.post_responses = [(201, {"id": 101, "state": "queued"})]
    mock_ee.get_sub_responses["101"] = [
        (200, {"id": 101, "state": "queued", "progress": {"phase": "queue"}}),
        (200, {"id": 101, "state": "running", "progress": {"phase": "public_evaluation"}}),
        (200, _scored_submission(101)),
    ]

    logs: list[str] = []
    outcome = mod.run_auto_submit(
        live=True,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE, "EE_SESSION_ID": TEST_SESSION_ID},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        poll_interval_s=0.0,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        now_fn=lambda: now,
        sleep_fn=lambda _s: None,
        log_fn=logs.append,
    )

    assert outcome.action == "submitted"
    assert outcome.submission_id == "101"
    assert outcome.rank == {"rank": 2, "score": 74.25, "position": 1}

    # Verify POST payload used latest model from BOARD.md (ignoring dataset line) and sent cookie.
    posts = mock_ee.posts()
    assert len(posts) == 1
    assert posts[0]["cookie"] == TEST_COOKIE
    assert posts[0]["origin"] == mock_ee.base_url
    assert posts[0]["referer"] == f"{mock_ee.base_url}/"
    assert posts[0]["path"] == f"{SESSION_API}submissions"
    assert mock_ee.requests[0]["path"] == "/api/auth/session"
    assert mock_ee.requests[0]["origin"] is None
    assert mock_ee.requests[0]["referer"] is None
    assert mock_ee.requests[1]["path"] == f"{SESSION_API}submission-cooldown"
    assert mock_ee.requests[2]["path"] == f"{SESSION_API}rules"
    assert posts[0]["body"] == {
        "repo_url": TEST_REPO_URL,
        "ref": TEST_COMMIT,
        "weights_repo": "https://huggingface.co/JobSeekers/rc-policy-weights",
        "weights_revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    }

    # Verify docs/results.md appended and BOARD.md Pinned updated.
    results_text = results.read_text(encoding="utf-8")
    assert "0123456" in results_text
    assert "bbbbbbb" in results_text
    assert "id=101" in results_text
    assert "74.25" in results_text
    assert "bolt_to_tray=82.50" in results_text
    assert "1=75.00" in results_text
    assert "| 12 | 4.2 |" in results_text
    assert "rank=#2" in results_text

    board_text = board.read_text(encoding="utf-8")
    assert "- **Last submission:**" in board_text
    assert "(id #101)" in board_text
    assert "**74.25**" in board_text
    assert "peak 4.2 GiB, /act p95 12 ms" in board_text
    assert "keep this intact" in board_text

    # Cookie must never appear in any output or file.
    combined_logs = "\n".join(logs)
    assert "super_secret_token_value_987654321" not in combined_logs
    assert "super_secret_token_value_987654321" not in results_text
    assert "super_secret_token_value_987654321" not in board_text


def test_refused_model_no_retry_no_file_mutation(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    orig_board = board.read_text(encoding="utf-8")
    orig_results = results.read_text(encoding="utf-8")

    mock_ee.submissions_list = []
    mock_ee.post_responses = [(422, {"error": "model_gated", "detail": "Model repository is gated"})]

    with pytest.raises(mod.RefusedSubmissionError) as exc_info:
        mod.run_auto_submit(
            live=True,
            repo_root=tmp_path,
            board_path=board,
            results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            repo_url_override=TEST_REPO_URL,
            commit_override=TEST_COMMIT,
            fetch_git=False,
            pytest_runner=_pass_pytest,
            prepare_runner=_pass_prepare,
            sleep_fn=lambda _s: None,
            log_fn=lambda _m: None,
        )

    assert "no cooldown started" in str(exc_info.value)
    assert len(mock_ee.posts()) == 1
    assert board.read_text(encoding="utf-8") == orig_board
    assert results.read_text(encoding="utf-8") == orig_results


def test_503_retryable_retries_then_succeeds(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.submissions_list = []
    mock_ee.post_responses = [
        (503, {"error": "hf_outage", "retryable": True}),
        (503, {"error": "hf_outage", "retryable": True}),
        (201, {"id": 102, "state": "scored"}),
    ]
    mock_ee.get_sub_responses["102"] = [(200, _scored_submission(102))]

    sleeps: list[float] = []
    outcome = mod.run_auto_submit(
        live=True,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        max_retries=3,
        retry_backoff_s=2.0,
        poll_interval_s=0.0,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        sleep_fn=sleeps.append,
        log_fn=lambda _m: None,
    )

    assert outcome.action == "submitted"
    assert outcome.submission_id == "102"
    assert len(mock_ee.posts()) == 3
    assert sleeps[:2] == [2.0, 4.0]


def test_503_retryable_exhausted_raises(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.submissions_list = []
    mock_ee.post_responses = [
        (503, {"error": "hf_outage", "retryable": True}),
        (503, {"error": "hf_outage", "retryable": True}),
    ]

    with pytest.raises(mod.SubmissionHttpError) as exc_info:
        mod.run_auto_submit(
            live=True,
            repo_root=tmp_path,
            board_path=board,
            results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            repo_url_override=TEST_REPO_URL,
            commit_override=TEST_COMMIT,
            max_retries=1,
            retry_backoff_s=0.1,
            fetch_git=False,
            pytest_runner=_pass_pytest,
            prepare_runner=_pass_prepare,
            sleep_fn=lambda _s: None,
            log_fn=lambda _m: None,
        )

    assert exc_info.value.status == 503
    assert exc_info.value.retryable is True
    assert len(mock_ee.posts()) == 2


def test_failed_and_charged_logs_failure_and_blocks_next_cooldown(
    tmp_path: Path, mock_ee: MockEngineExchange
) -> None:
    board, results = _make_workspace(tmp_path)
    now = dt.datetime(2026, 11, 28, 14, 45, tzinfo=dt.timezone.utc)
    failed_sub = {
        "id": 103,
        "state": "failed",
        "accepted_at": "2026-11-28T14:45:00Z",
        "score_total": None,
        "failure": {
            "stage": "start",
            "code": "policy_memory_exceeded",
            "charged": True,
            "retryable": False,
            "reason": "Container exceeded combined CPU+GPU memory limit",
        },
        "evaluation_summary": {
            "public": [],
            "resources": {"memory_peak_gib": 96.4, "act_ms": {"calls": 10, "p50": 8.0, "p95": 15.0}},
        },
    }

    mock_ee.submissions_list = []
    mock_ee.post_responses = [(201, {"id": 103, "state": "starting"})]
    mock_ee.get_sub_responses["103"] = [(200, failed_sub)]

    outcome = mod.run_auto_submit(
        live=True,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        poll_interval_s=0.0,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        now_fn=lambda: now,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )

    assert outcome.action == "submitted"
    results_text = results.read_text(encoding="utf-8")
    assert "policy_memory_exceeded" in results_text
    assert "charged=True" in results_text
    assert "96.4" in results_text

    board_text = board.read_text(encoding="utf-8")
    assert "FAILED (policy_memory_exceeded)" in board_text
    assert "charged=True" in board_text

    # 10 minutes later, the charged failure must trigger cooldown skip.
    mock_ee.submissions_list = [failed_sub]
    later = now + dt.timedelta(minutes=10)
    second = mod.run_auto_submit(
        live=True,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        now_fn=lambda: later,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    assert second.action == "skipped_cooldown"
    assert second.cooldown is not None and second.cooldown.active is True
    assert len(mock_ee.posts()) == 1  # no second POST


def test_cooldown_skip_when_recent_accepted_submission(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    now = dt.datetime(2026, 11, 28, 14, 45, tzinfo=dt.timezone.utc)
    mock_ee.submissions_list = [
        {"id": 100, "state": "scored", "accepted_at": "2026-11-28T14:20:00Z"}
    ]

    outcome = mod.run_auto_submit(
        live=True,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        now_fn=lambda: now,
        log_fn=lambda _m: None,
    )

    assert outcome.action == "skipped_cooldown"
    assert outcome.cooldown is not None
    assert outcome.cooldown.active is True
    assert outcome.cooldown.last_submission_id == "100"
    assert pytest.approx(outcome.cooldown.remaining_seconds, abs=1.0) == 35 * 60
    assert len(mock_ee.posts()) == 0


def test_uncharged_failure_does_not_trigger_cooldown() -> None:
    now = dt.datetime(2026, 11, 28, 14, 45, tzinfo=dt.timezone.utc)
    subs = [
        {
            "id": 55,
            "state": "failed",
            "accepted_at": "2026-11-28T14:40:00Z",
            "failure": {"code": "infra_error", "charged": False, "retryable": True},
        }
    ]
    cd = mod.check_cooldown(subs, now=now)
    assert cd.active is False


@pytest.mark.parametrize("response,error", [
    ((200, {"remaining_seconds": 17}), None),
    ((200, {"remaining_seconds": "0"}), mod.SubmissionHttpError),
    ((404, {"error": "missing route"}), mod.SubmissionHttpError),
])
def test_scoped_server_cooldown_blocks_post(tmp_path: Path, mock_ee: MockEngineExchange, response, error) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.cooldown_response = response
    kwargs = dict(
        live=True,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE, "EE_SESSION_ID": TEST_SESSION_ID},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
    )
    if error:
        with pytest.raises(error, match="submission-cooldown"):
            mod.run_auto_submit(**kwargs)
    else:
        outcome = mod.run_auto_submit(**kwargs)
        assert outcome.action == "skipped_cooldown"
        assert outcome.cooldown == mod.CooldownStatus(active=True, remaining_seconds=17)
    assert [(r["method"], r["path"]) for r in mock_ee.requests] == [
        ("GET", "/api/auth/session"),
        ("GET", f"{SESSION_API}submission-cooldown"),
    ]


def test_unsupported_revision_is_omitted_only_in_dry_run(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.cooldown_response = (200, {"remaining_seconds": 0})
    mock_ee.rules_response = (200, {"runtime_mode": "repository_image"})
    kwargs = dict(
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE, "EE_SESSION_ID": TEST_SESSION_ID},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
    )
    assert mod.run_auto_submit(**kwargs).payload == {
        "repo_url": TEST_REPO_URL,
        "ref": TEST_COMMIT,
        "weights_repo": "https://huggingface.co/JobSeekers/rc-policy-weights",
    }
    with pytest.raises(mod.ConfigError, match="cannot pin"):
        mod.run_auto_submit(live=True, **kwargs)
    assert mock_ee.posts() == []


def test_dry_run_default_never_posts_and_masks_secrets(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    orig_board = board.read_text(encoding="utf-8")
    orig_results = results.read_text(encoding="utf-8")
    mock_ee.submissions_list = []

    logs: list[str] = []
    # Default live=False (dry-run)
    outcome = mod.run_auto_submit(
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        log_fn=logs.append,
    )

    assert outcome.action == "dry_run"
    assert len(mock_ee.posts()) == 0
    assert board.read_text(encoding="utf-8") == orig_board
    assert results.read_text(encoding="utf-8") == orig_results
    output = "\n".join(logs)
    assert "DRY-RUN" in output
    assert "[MASKED]" in output
    assert "super_secret_token_value_987654321" not in output


def test_missing_env_vars_fails_clearly() -> None:
    with pytest.raises(mod.ConfigError) as exc_info:
        mod.load_auth(env={})
    msg = str(exc_info.value)
    assert "EE_BASE_URL" in msg
    assert "EE_SESSION_COOKIE" in msg

    with pytest.raises(mod.ConfigError) as exc_info2:
        mod.load_auth(env={"EE_BASE_URL": "https://example.com"})
    assert "EE_SESSION_COOKIE" in str(exc_info2.value)

    # Plain HTTP is rejected for remote hosts to protect session cookies in transit.
    with pytest.raises(mod.ConfigError) as exc_info3:
        mod.load_auth(env={"EE_BASE_URL": "http://www.aiengine.exchange", "EE_SESSION_COOKIE": TEST_COOKIE})
    assert "https://" in str(exc_info3.value)

    # Loopback HTTP remains allowed for local mock servers.
    auth_local = mod.load_auth(env={"EE_BASE_URL": "http://127.0.0.1:8080", "EE_SESSION_COOKIE": TEST_COOKIE})
    assert auth_local.base_url == "http://127.0.0.1:8080"
    with pytest.raises(mod.ConfigError, match="EE_SESSION_ID"):
        mod.load_auth(env={"EE_BASE_URL": "https://www.aiengine.exchange", "EE_SESSION_COOKIE": TEST_COOKIE})


def test_secret_masked_even_when_echoed_in_http_error(mock_ee: MockEngineExchange) -> None:
    mock_ee.post_responses = [(401, {"error": f"bad cookie: {TEST_COOKIE}"})]
    auth = mod.AuthConfig(base_url=mock_ee.base_url, session_cookie=TEST_COOKIE)
    client = mod.EngineExchangeClient(auth=auth)

    with pytest.raises(mod.AuthError) as exc_info:
        client.create_submission({"repo_url": TEST_REPO_URL})

    assert "super_secret_token_value_987654321" not in str(exc_info.value)
    assert "[MASKED]" in str(exc_info.value)


@pytest.mark.parametrize("file_source", ["cli", "environment", None])
def test_session_refresh_rotates_cookie(tmp_path: Path, mock_ee: MockEngineExchange, file_source: str | None) -> None:
    old = f"theme=dark; {mod.SESSION_COOKIE_NAME}=old-test-token"
    new = f"theme=dark; {mod.SESSION_COOKIE_NAME}=new-test-token"
    mock_ee.auth_cookies = ["theme=light; Path=/", f"{mod.SESSION_COOKIE_NAME}=new-test-token; Path=/; Secure; HttpOnly"]
    mock_ee.get_sub_responses["77"] = [(200, _scored_submission(77))]
    env = {"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": old if file_source is None else "ignored"}
    cookie_file = tmp_path / "cookie"
    if file_source:
        cookie_file.write_text(old + "\n", encoding="utf-8")
        cookie_file.chmod(0o600)
    if file_source == "environment":
        env["EE_COOKIE_FILE"] = str(cookie_file)
    logs: list[str] = []
    mod.run_status("77", env=env, cookie_file=cookie_file if file_source == "cli" else None, log_fn=logs.append)
    assert mock_ee.requests[0]["cookie"] == old
    assert all(request["cookie"] == new for request in mock_ee.requests[1:])
    assert logs[0] == "EE session expires: 2026-12-31T00:00:00+00:00"
    assert all("test-token" not in line for line in logs)
    if file_source:
        assert cookie_file.read_text(encoding="utf-8") == new + "\n"
        assert cookie_file.stat().st_mode & 0o777 == 0o600
    else:
        assert not cookie_file.exists()


@pytest.mark.parametrize("response", [(200, {}), (401, {"user": {}})])
def test_expired_session_stops_before_cooldown(tmp_path: Path, mock_ee: MockEngineExchange, response) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.auth_response = response
    with pytest.raises(mod.AuthError, match="EE session expired: refresh cookie"):
        mod.run_auto_submit(
            live=True, repo_root=tmp_path, board_path=board, results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            repo_url_override=TEST_REPO_URL, commit_override=TEST_COMMIT,
            pytest_runner=_pass_pytest, prepare_runner=_pass_prepare,
        )
    assert [(r["method"], r["path"]) for r in mock_ee.requests] == [("GET", "/api/auth/session")]


def test_status_subcommand_reads_submission_rank_and_log(mock_ee: MockEngineExchange) -> None:
    mock_ee.get_sub_responses["77"] = [(200, _scored_submission(77))]
    mock_ee.log_responses["77"] = (
        200,
        {
            "submission_id": 77,
            "snapshots": [{"label": "start_1", "phase": "start", "text": "policy loaded ok"}],
            "hidden_withheld": True,
        },
    )

    logs: list[str] = []
    sub, rank = mod.run_status(
        "77",
        fetch_log=True,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        log_fn=logs.append,
    )

    assert sub["id"] == 77
    assert rank == {"rank": 2, "score": 74.25, "position": 1}
    report = "\n".join(logs)
    assert "Submission #77" in report
    assert "74.25" in report
    assert "bolt_to_tray=82.50" in report
    assert "1=75.00" in report
    assert "policy loaded ok" in report


def test_gate_failures_refuse_before_any_http_call(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)

    fail_pytest: Callable[[Path], mod.GateResult] = lambda _r: mod.GateResult("pytest -q", False, 1, "1 failed")
    with pytest.raises(mod.GateError):
        mod.run_auto_submit(
            live=True,
            repo_root=tmp_path,
            board_path=board,
            results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            repo_url_override=TEST_REPO_URL,
            commit_override=TEST_COMMIT,
            fetch_git=False,
            pytest_runner=fail_pytest,
            prepare_runner=_pass_prepare,
            log_fn=lambda _m: None,
        )
    assert len(mock_ee.requests) == 0

    fail_prep: Callable[[Path, str, str], mod.GateResult] = lambda _r, _m, _rev: mod.GateResult(
        "prepare_submission.py", False, 1, "FAILED: selftest"
    )
    with pytest.raises(mod.GateError):
        mod.run_auto_submit(
            live=True,
            repo_root=tmp_path,
            board_path=board,
            results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            repo_url_override=TEST_REPO_URL,
            commit_override=TEST_COMMIT,
            fetch_git=False,
            pytest_runner=_pass_pytest,
            prepare_runner=fail_prep,
            log_fn=lambda _m: None,
        )
    assert len(mock_ee.requests) == 0


def test_configurable_post_body_field_map(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.submissions_list = []
    custom_map = json.dumps({
        "repo_url": "git_repo_url",
        "commit": "git_ref",
        "model_url": "hf_model_url",
        "model_revision": "hf_revision",
    })

    outcome = mod.run_auto_submit(
        live=False,
        repo_root=tmp_path,
        board_path=board,
        results_path=results,
        env={
            "EE_BASE_URL": mock_ee.base_url,
            "EE_SESSION_COOKIE": TEST_COOKIE,
            "EE_SUBMIT_BODY_MAP": custom_map,
        },
        repo_url_override=TEST_REPO_URL,
        commit_override=TEST_COMMIT,
        fetch_git=False,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        log_fn=lambda _m: None,
    )

    assert outcome.action == "dry_run"
    assert outcome.payload == {
        "git_repo_url": TEST_REPO_URL,
        "git_ref": TEST_COMMIT,
        "hf_model_url": "https://huggingface.co/JobSeekers/rc-policy-weights",
        "hf_revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    }


def test_cli_missing_env_and_status_and_mutual_exclusion(
    monkeypatch: pytest.MonkeyPatch,
    mock_ee: MockEngineExchange,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("EE_BASE_URL", raising=False)
    monkeypatch.delenv("EE_SESSION_COOKIE", raising=False)
    assert mod.main(["--dry-run"]) == 2
    assert "EE_BASE_URL" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        mod.main(["--dry-run", "--live"])
    assert exc_info.value.code == 2

    mock_ee.get_sub_responses["77"] = [(200, _scored_submission(77))]
    monkeypatch.setenv("EE_BASE_URL", mock_ee.base_url)
    monkeypatch.setenv("EE_SESSION_COOKIE", TEST_COOKIE)
    assert mod.main(["status", "77"]) == 0
    out = capsys.readouterr().out
    assert "Submission #77" in out
    assert "super_secret_token_value_987654321" not in out


def test_normalize_github_url_handles_ssh_https_and_proxy() -> None:
    assert mod.normalize_github_url("git@github.com:Hajuj/rc-dev.git") == "https://github.com/Hajuj/rc-dev"
    assert mod.normalize_github_url("https://github.com/Hajuj/rc-dev.git") == "https://github.com/Hajuj/rc-dev"
    assert (
        mod.normalize_github_url("https://git-manager.example/proxy/github.com/Hajuj/rc-dev.git")
        == "https://github.com/Hajuj/rc-dev"
    )


def test_model_override_normalizes_short_name_and_full_url(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    board, results = _make_workspace(tmp_path)
    mock_ee.submissions_list = []

    for override in (
        "rc-policy-weights",
        "https://huggingface.co/JobSeekers/rc-policy-weights",
        "https://huggingface.co/JobSeekers/rc-policy-weights/tree/main",
    ):
        outcome = mod.run_auto_submit(
            live=False,
            repo_root=tmp_path,
            board_path=board,
            results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            repo_url_override=TEST_REPO_URL,
            commit_override=TEST_COMMIT,
            model_repo_override=override,
            revision_override="cccccccccccccccccccccccccccccccccccccccc",
            fetch_git=False,
            pytest_runner=_pass_pytest,
            prepare_runner=_pass_prepare,
            log_fn=lambda _m: None,
        )
        assert outcome.payload["weights_repo"] == "https://huggingface.co/JobSeekers/rc-policy-weights"


def test_refuses_when_local_head_trails_origin_main(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    import subprocess

    remote_repo = tmp_path / "remote.git"
    local_repo = tmp_path / "local"
    subprocess.run(["git", "init", "--bare", str(remote_repo)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(local_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(
        ["git", "-C", str(local_repo), "remote", "add", "origin", str(remote_repo)],
        check=True,
    )
    board, results = _make_workspace(local_repo)
    subprocess.run(["git", "-C", str(local_repo), "add", "BOARD.md", "docs/results.md"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # Advance origin/main by one commit, then rewind local HEAD by 1 commit.
    (local_repo / "extra.txt").write_text("newer\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(local_repo), "add", "extra.txt"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "commit", "-m", "newer"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "push", "origin", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "reset", "--hard", "HEAD~1"], check=True, capture_output=True)

    with pytest.raises(mod.GateError) as exc_info:
        mod.run_auto_submit(
            live=False,
            repo_root=local_repo,
            board_path=board,
            results_path=results,
            env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
            fetch_git=True,
            pytest_runner=_pass_pytest,
            prepare_runner=_pass_prepare,
            log_fn=lambda _m: None,
        )
    assert "does not match target commit" in str(exc_info.value)
    assert len(mock_ee.requests) == 0


def test_live_commit_results_keeps_checkout_clean(tmp_path: Path, mock_ee: MockEngineExchange) -> None:
    import subprocess

    remote_repo = tmp_path / "remote.git"
    local_repo = tmp_path / "local"
    subprocess.run(["git", "init", "--bare", str(remote_repo)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(local_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "remote", "add", "origin", str(remote_repo)], check=True)
    board, results = _make_workspace(local_repo)
    subprocess.run(["git", "-C", str(local_repo), "add", "BOARD.md", "docs/results.md"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    mock_ee.submissions_list = []
    mock_ee.post_responses = [(201, {"id": 201, "state": "scored"})]
    mock_ee.get_sub_responses["201"] = [(200, _scored_submission(201))]

    outcome = mod.run_auto_submit(
        live=True,
        commit_results=True,
        repo_root=local_repo,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        poll_interval_s=0.0,
        fetch_git=True,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    assert outcome.action == "submitted"
    # Working tree must be completely clean and pushed to origin/main.
    status_out = subprocess.run(
        ["git", "-C", str(local_repo), "status", "--porcelain"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    assert status_out == ""
    head_sha = subprocess.run(
        ["git", "-C", str(local_repo), "rev-parse", "HEAD"], check=True, text=True, capture_output=True
    ).stdout.strip()
    remote_sha = subprocess.run(
        ["git", "-C", str(local_repo), "rev-parse", "origin/main"], check=True, text=True, capture_output=True
    ).stdout.strip()
    assert head_sha == remote_sha


def test_live_commit_results_handles_concurrent_ledger_append_without_conflict(
    tmp_path: Path, mock_ee: MockEngineExchange
) -> None:
    import subprocess

    remote_repo = tmp_path / "remote.git"
    local_repo = tmp_path / "local"
    teammate_repo = tmp_path / "teammate"
    subprocess.run(["git", "init", "--bare", str(remote_repo)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(local_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.name", "Submitter"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.email", "sub@example.com"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "remote", "add", "origin", str(remote_repo)], check=True)
    board, results = _make_workspace(local_repo)
    subprocess.run(["git", "-C", str(local_repo), "add", "BOARD.md", "docs/results.md"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # Clone teammate checkout and push a concurrent append to docs/results.md while judging runs.
    subprocess.run(["git", "clone", "-b", "main", str(remote_repo), str(teammate_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(teammate_repo), "config", "user.name", "Teammate"], check=True)
    subprocess.run(["git", "-C", str(teammate_repo), "config", "user.email", "tm@example.com"], check=True)

    teammate_pushed = False

    def push_teammate_row(_s: float) -> None:
        nonlocal teammate_pushed
        if teammate_pushed:
            return
        teammate_pushed = True
        tm_results = teammate_repo / "docs" / "results.md"
        tm_results.write_text(
            tm_results.read_text(encoding="utf-8")
            + "| Sat 14:46 | deadbee | main@deadbee | a67a2c5 | eval | 0-9 | 8/10 | 0.9 | 120 | 5 | 3.5 | – | teammate eval |\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(teammate_repo), "add", "docs/results.md"], check=True)
        subprocess.run(["git", "-C", str(teammate_repo), "commit", "-m", "teammate eval"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(teammate_repo), "push", "origin", "main"], check=True, capture_output=True)

    mock_ee.submissions_list = []
    mock_ee.post_responses = [(201, {"id": 202, "state": "queued"})]
    mock_ee.get_sub_responses["202"] = [
        (200, {"id": 202, "state": "running"}),
        (200, _scored_submission(202)),
    ]

    outcome = mod.run_auto_submit(
        live=True,
        commit_results=True,
        repo_root=local_repo,
        board_path=board,
        results_path=results,
        env={"EE_BASE_URL": mock_ee.base_url, "EE_SESSION_COOKIE": TEST_COOKIE},
        poll_interval_s=0.0,
        fetch_git=True,
        pytest_runner=_pass_pytest,
        prepare_runner=_pass_prepare,
        sleep_fn=push_teammate_row,
        log_fn=lambda _m: None,
    )
    assert outcome.action == "submitted"
    final_results = results.read_text(encoding="utf-8")
    assert "teammate eval" in final_results
    assert "id=202" in final_results
    status_out = subprocess.run(
        ["git", "-C", str(local_repo), "status", "--porcelain"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    assert status_out == ""


def test_failed_push_preserves_local_results_and_unrelated_edits(tmp_path: Path) -> None:
    import subprocess

    remote_repo = tmp_path / "remote.git"
    local_repo = tmp_path / "local"
    subprocess.run(["git", "init", "--bare", str(remote_repo)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(local_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.name", "Submitter"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "config", "user.email", "sub@example.com"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "remote", "add", "origin", str(remote_repo)], check=True)
    board, results = _make_workspace(local_repo)
    other = local_repo / "notes.txt"
    other.write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(local_repo), "add", "BOARD.md", "docs/results.md", "notes.txt"], check=True)
    subprocess.run(["git", "-C", str(local_repo), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(local_repo), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # Make the bare remote reject every push via a failing pre-receive hook, and edit an unrelated tracked file.
    hook = remote_repo / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    other.write_text("edited during judging\n", encoding="utf-8")

    row = "| Sat 14:55 | 0123456 | main@0123456 | bbbbbbb | judged | judged | 2/3 | 0.9 | 150 | 12 | 4.2 | 74.25 | id=303 |"
    board_line = "- **Last submission:** Sat 14:55 scored (id #303): ok"

    with pytest.raises(mod.AutoSubmitError) as exc_info:
        mod.record_results_and_maybe_commit(
            local_repo,
            board,
            results,
            row,
            board_line,
            commit_results=True,
            submission_id="303",
            push=True,
            max_push_attempts=2,
        )

    assert "committed locally" in str(exc_info.value)
    assert "id=303" in results.read_text(encoding="utf-8")
    assert "id #303" in board.read_text(encoding="utf-8")
    assert other.read_text(encoding="utf-8") == "edited during judging\n"

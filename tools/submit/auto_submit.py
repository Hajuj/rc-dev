#!/usr/bin/env python3
"""Automated hourly submission runner for EngineExchange (Reality Check, B38).

Safety default: dry-run mode (never POSTs to /api/submissions and never mutates
BOARD.md or docs/results.md). Live submissions require an explicit `--live`
flag, which should stay off until organisers approve scripted submissions.

Usage:
    python tools/submit/auto_submit.py                     # dry-run (default)
    python tools/submit/auto_submit.py --dry-run           # explicit dry-run
    python tools/submit/auto_submit.py --live              # live POST + poll + log
    python tools/submit/auto_submit.py status <id>         # inspect any submission
    python tools/submit/auto_submit.py status <id> --log   # also fetch pre-hidden logs

Environment variables (never commit credentials):
    EE_BASE_URL          EngineExchange origin, e.g. https://www.aiengine.exchange
    EE_SESSION_ID        Session ID from the EngineExchange Policy runs page URL
    EE_SESSION_COOKIE    Browser session cookie header value (masked in all output)
    EE_COOKIE_FILE       Optional private cookie file, refreshed by the session endpoint
    EE_SUBMIT_BODY_MAP   Optional JSON object overriding POST /api/submissions field names
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
BOARD_PATH = REPO_ROOT / "BOARD.md"
RESULTS_PATH = REPO_ROOT / "docs" / "results.md"

COOLDOWN_SECONDS = 3600
DEFAULT_POLL_INTERVAL_S = 30.0
DEFAULT_POLL_TIMEOUT_S = 6000.0
DEFAULT_HTTP_TIMEOUT_S = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_S = 5.0
SESSION_COOKIE_NAME = "__Secure-authjs.session-token"
SESSION_AUTH_PATH = "/api/auth/session"

TERMINAL_STATES = frozenset({"scored", "failed"})
NON_CHARGING_STATES = frozenset({"rejected", "refused"})
UNCHARGED_FAILURE_CODES = frozenset({
    "infra_error",
    "stopped",
    "image_missing",
    "image_mismatch",
    "context_verify_failed",
    "weights_verify_failed",
    "weights_provider_unavailable",
    "evidence_recording_failed",
})

DEFAULT_SUBMIT_BODY_FIELDS: dict[str, str] = {
    "repo_url": "repo_url",
    "commit": "ref",
    "model_url": "weights_repo",
    "model_revision": "weights_revision",
}

HF_PUBLISHES_MARKER = "- **HF publishes**"
LAST_SUBMISSION_MARKER = "- **Last submission:**"
HF_MODEL_LINE_RE = re.compile(
    r"^\s*-\s+.*?\bmodel\s+`([^`]+)`\s*@\s*`([0-9a-fA-F]{7,40})`"
)

MASK = "[MASKED]"


class AutoSubmitError(Exception):
    """Base error for auto-submission failures."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class ConfigError(AutoSubmitError):
    """Missing or invalid configuration / environment variables."""


class AuthError(AutoSubmitError):
    """EngineExchange authentication rejected (401/403)."""


class GateError(AutoSubmitError):
    """Pre-submission gate failed (pytest or prepare_submission)."""


class RefusedSubmissionError(AutoSubmitError):
    """POST /api/submissions refused (400/422); no cooldown started."""


class CooldownActiveError(AutoSubmitError):
    """Server reported cooldown active (429)."""


class SubmissionHttpError(AutoSubmitError):
    """HTTP or transport failure talking to EngineExchange."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retryable: bool = False,
        exit_code: int = 1,
    ) -> None:
        super().__init__(message, exit_code=exit_code)
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class AuthConfig:
    base_url: str
    session_cookie: str
    session_id: str | None = None
    cookie_file: Path | None = None

    def secrets(self) -> tuple[str, ...]:
        parts: list[str] = [self.session_cookie]
        for chunk in self.session_cookie.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts.append(chunk)
            if "=" in chunk:
                _, val = chunk.split("=", 1)
                val = val.strip()
                if len(val) >= 4:
                    parts.append(val)
                    parts.append(urllib.parse.quote(val, safe=""))
        # Longest first so partial replacements do not leave fragments behind.
        seen: set[str] = set()
        ordered: list[str] = []
        for p in sorted(parts, key=len, reverse=True):
            if p and p not in seen:
                seen.add(p)
                ordered.append(p)
        return tuple(ordered)

    def safe_base_url(self) -> str:
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.username or parsed.password:
            host = parsed.hostname or ""
            port = f":{parsed.port}" if parsed.port else ""
            netloc = f"{MASK}@{host}{port}"
            return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
        return self.base_url


@dataclass(frozen=True)
class ModelPin:
    repo_id: str
    revision: str
    model_url: str
    raw_line: str = ""


@dataclass(frozen=True)
class GateResult:
    name: str
    ok: bool
    returncode: int
    output: str


@dataclass(frozen=True)
class CooldownStatus:
    active: bool
    remaining_seconds: float = 0.0
    last_submission_id: str | None = None
    last_accepted_at: dt.datetime | None = None


@dataclass(frozen=True)
class RunOutcome:
    action: str  # "dry_run" | "skipped_cooldown" | "submitted"
    submission_id: str | None = None
    submission: dict[str, Any] | None = None
    rank: dict[str, Any] | None = None
    payload: dict[str, str] = field(default_factory=dict)
    cooldown: CooldownStatus | None = None


# ------------------------------------------------------------------ Secrets

def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace any secret values in `text` with `[MASKED]`."""
    out = text
    for secret in secrets:
        if secret:
            out = out.replace(secret, MASK)
    return out


def load_auth(
    env: dict[str, str] | os._Environ[str] | None = None,
    cookie_file: Path | None = None,
) -> AuthConfig:
    """Load EngineExchange credentials from a private cookie file or the environment."""
    source = os.environ if env is None else env
    base_url = (source.get("EE_BASE_URL") or "").strip().rstrip("/")
    if cookie_file is None and source.get("EE_COOKIE_FILE"):
        cookie_file = Path(source["EE_COOKIE_FILE"])
    if cookie_file is None:
        cookie = (source.get("EE_SESSION_COOKIE") or "").strip()
    else:
        cookie_file = cookie_file.expanduser()
        try:
            cookie = cookie_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise ConfigError("Could not read EE cookie file.", exit_code=2) from None
    session_id = (source.get("EE_SESSION_ID") or "").strip()

    missing: list[str] = []
    if not base_url:
        missing.append("EE_BASE_URL")
    if not cookie:
        missing.append("EE_SESSION_COOKIE" if cookie_file is None else "cookie in EE_COOKIE_FILE")
    if missing:
        raise ConfigError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Export them in your shell or Devin secrets; never commit them to the repo.",
            exit_code=2,
        )
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError(
            "EE_BASE_URL must be a valid https:// URL (http:// allowed only for localhost/127.0.0.1).",
            exit_code=2,
        )
    if parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ConfigError(
            "EE_BASE_URL must use https:// for non-local hosts to protect EE_SESSION_COOKIE in transit.",
            exit_code=2,
        )
    if parsed.hostname in {"www.aiengine.exchange", "aiengine.exchange"} and not session_id:
        raise ConfigError("Set EE_SESSION_ID from the Policy runs URL (/sessions/<id>/policy).", exit_code=2)
    if "\n" in cookie or "\r" in cookie:
        raise ConfigError("The EE cookie must be a single Cookie header value.", exit_code=2)
    return AuthConfig(base_url=base_url, session_cookie=cookie, session_id=session_id or None, cookie_file=cookie_file)


# ------------------------------------------------------------------ Time

def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def london_now() -> dt.datetime:
    try:
        from zoneinfo import ZoneInfo

        return dt.datetime.now(ZoneInfo("Europe/London"))
    except Exception:  # noqa: BLE001 - tzdata missing on some installs
        return dt.datetime.now(dt.timezone.utc)


def parse_timestamp(value: Any) -> dt.datetime | None:
    """Parse an ISO-8601 string or Unix epoch number into a timezone-aware UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(float(value), tz=dt.timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(raw)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    return None


# --------------------------------------------------------- Target resolution

def normalize_model_repo_id(repo: str) -> str:
    """Normalize a bare model name, org/name, or HF URL to `org/name` matching tools/hf_pull.py."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tools.hf_pull import resolve_repo_id

    return resolve_repo_id(repo)


def normalize_github_url(remote: str) -> str:
    remote = remote.strip()
    if remote.startswith("git@github.com:"):
        remote = "https://github.com/" + remote[len("git@github.com:"):]
    match = re.search(r"github\.com/([^/\s]+/[^/\s]+?)(?:\.git)?/?$", remote)
    if match:
        return f"https://github.com/{match.group(1)}"
    return remote.removesuffix(".git")


def repo_slug_from_url(repo_url: str) -> str:
    parsed = urllib.parse.urlsplit(repo_url)
    path = parsed.path.strip("/").removesuffix(".git")
    return path or repo_url


def _git_bin() -> str:
    return "/usr/bin/git" if Path("/usr/bin/git").is_file() else "git"


def _git(repo_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_git_bin(), *args],
        cwd=repo_root,
        check=check,
        text=True,
        capture_output=True,
    )


def resolve_latest_main(repo_root: Path, fetch: bool = True) -> tuple[str, str]:
    """Return (repo_url, latest_main_commit_sha) from git."""
    if fetch:
        _git(repo_root, "fetch", "--quiet", "origin", check=False)

    remote_proc = _git(repo_root, "remote", "get-url", "origin", check=False)
    if remote_proc.returncode != 0 or not remote_proc.stdout.strip():
        raise ConfigError("Could not resolve git remote 'origin' URL.", exit_code=2)
    repo_url = normalize_github_url(remote_proc.stdout)

    for ref in ("origin/main", "main", "HEAD"):
        rev_proc = _git(repo_root, "rev-parse", ref, check=False)
        if rev_proc.returncode == 0 and rev_proc.stdout.strip():
            return repo_url, rev_proc.stdout.strip()
    raise ConfigError("Could not resolve latest main commit SHA from git.", exit_code=2)


def ensure_head_matches_commit(repo_root: Path, commit: str) -> None:
    """Refuse if local HEAD differs from `commit`, so gates test the exact submitted commit."""
    head_proc = _git(repo_root, "rev-parse", "HEAD", check=False)
    if head_proc.returncode != 0 or not head_proc.stdout.strip():
        raise GateError("Could not resolve local HEAD commit SHA.", exit_code=12)
    head_sha = head_proc.stdout.strip()
    if head_sha != commit:
        raise GateError(
            f"Refusing to submit: local HEAD ({head_sha[:7]}) does not match target commit ({commit[:7]}). "
            f"Run `git pull --ff-only origin main` so pytest and prepare_submission test the exact submitted commit.",
            exit_code=12,
        )


def parse_latest_hf_model(board_text: str) -> ModelPin:
    """Parse the latest `model` entry under BOARD.md Pinned 'HF publishes'."""
    lines = board_text.splitlines()
    try:
        idx = next(i for i, line in enumerate(lines) if line.startswith(HF_PUBLISHES_MARKER))
    except StopIteration as exc:
        raise ConfigError(
            f"Could not find '{HF_PUBLISHES_MARKER}' section in BOARD.md.",
            exit_code=2,
        ) from exc

    latest: ModelPin | None = None
    for line in lines[idx + 1:]:
        if line.startswith("## ") or (line.startswith("- ") and not line.startswith("  - ")):
            break
        match = HF_MODEL_LINE_RE.match(line)
        if match:
            repo_id, revision = match.group(1), match.group(2)
            latest = ModelPin(
                repo_id=repo_id,
                revision=revision,
                model_url=f"https://huggingface.co/{repo_id}",
                raw_line=line.strip(),
            )
    if latest is None:
        raise ConfigError(
            "No `model` revision found under BOARD.md 'HF publishes'.",
            exit_code=2,
        )
    return latest


# ----------------------------------------------------------- Pre-submit gates

def run_pytest_gate(
    repo_root: Path,
    python_exe: str = sys.executable,
) -> GateResult:
    """Run `pytest -q` and require exit code 0."""
    proc = subprocess.run(
        [python_exe, "-m", "pytest", "-q"],
        cwd=repo_root,
        env={name: value for name, value in os.environ.items() if not name.startswith("EE_")},
        text=True,
        capture_output=True,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    return GateResult(
        name="pytest -q",
        ok=proc.returncode == 0,
        returncode=proc.returncode,
        output=combined.strip(),
    )


def run_prepare_submission_gate(
    repo_root: Path,
    model_repo: str,
    revision: str,
    python_exe: str = sys.executable,
) -> GateResult:
    """Run `tools/prepare_submission.py <model> --revision <sha>` and require ALL PASS."""
    proc = subprocess.run(
        [python_exe, "tools/prepare_submission.py", model_repo, "--revision", revision],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    has_all_pass = any(line.strip() == "ALL PASS" for line in combined.splitlines())
    return GateResult(
        name=f"prepare_submission.py {model_repo} --revision {revision}",
        ok=(proc.returncode == 0 and has_all_pass),
        returncode=proc.returncode,
        output=combined.strip(),
    )


# ---------------------------------------------------------- POST body builder

def parse_body_field_map(
    env: dict[str, str] | os._Environ[str] | None = None,
    cli_json: str | None = None,
) -> dict[str, str]:
    """Merge default POST body field names with EE_SUBMIT_BODY_MAP and --body-field-map."""
    mapping = dict(DEFAULT_SUBMIT_BODY_FIELDS)
    source = os.environ if env is None else env
    for label, raw in (("EE_SUBMIT_BODY_MAP", source.get("EE_SUBMIT_BODY_MAP")), ("--body-field-map", cli_json)):
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{label} is not valid JSON: {exc}", exit_code=2) from exc
        if not isinstance(parsed, dict):
            raise ConfigError(f"{label} must be a JSON object", exit_code=2)
        for key, val in parsed.items():
            if key not in DEFAULT_SUBMIT_BODY_FIELDS:
                raise ConfigError(
                    f"{label} has unknown key '{key}'; expected subset of {sorted(DEFAULT_SUBMIT_BODY_FIELDS)}",
                    exit_code=2,
                )
            if not isinstance(val, str) or not val.strip():
                raise ConfigError(f"{label}['{key}'] must be a non-empty string", exit_code=2)
            mapping[key] = val.strip()
    return mapping


def build_submit_payload(
    repo_url: str,
    commit: str,
    model_url: str,
    model_revision: str | None,
    field_map: dict[str, str] | None = None,
) -> dict[str, str]:
    fmap = field_map or DEFAULT_SUBMIT_BODY_FIELDS
    payload = {
        fmap["repo_url"]: repo_url,
        fmap["commit"]: commit,
        fmap["model_url"]: model_url,
    }
    if model_revision:
        payload[fmap["model_revision"]] = model_revision
    return payload


# ------------------------------------------------------------ Cooldown logic

def submission_charges_cooldown(sub: dict[str, Any]) -> bool:
    """Return True if this submission counts against the 60-minute cooldown."""
    state = str(sub.get("state") or sub.get("status") or "").lower()
    if state in NON_CHARGING_STATES:
        return False
    if state == "failed":
        failure = sub.get("failure")
        if isinstance(failure, dict):
            if failure.get("charged") is not None:
                return bool(failure["charged"])
            if failure.get("retryable") is not None:
                return not bool(failure["retryable"])
            code = str(failure.get("code") or "")
            if code in UNCHARGED_FAILURE_CODES:
                return False
        return True
    return True


def submission_timestamp(sub: dict[str, Any]) -> dt.datetime | None:
    for key in ("accepted_at", "created_at", "submitted_at", "run_started_at", "updated_at"):
        ts = parse_timestamp(sub.get(key))
        if ts is not None:
            return ts
    return None


def check_cooldown(
    submissions: list[dict[str, Any]],
    now: dt.datetime | None = None,
    cooldown_seconds: int = COOLDOWN_SECONDS,
) -> CooldownStatus:
    """Check whether the most recent cooldown-charging submission was < cooldown_seconds ago."""
    ref_now = utc_now() if now is None else now.astimezone(dt.timezone.utc)
    latest_ts: dt.datetime | None = None
    latest_id: str | None = None

    for sub in submissions:
        if not isinstance(sub, dict) or not submission_charges_cooldown(sub):
            continue
        ts = submission_timestamp(sub)
        if ts is None:
            continue
        if latest_ts is None or ts > latest_ts:
            latest_ts = ts
            raw_id = sub.get("id") if sub.get("id") is not None else sub.get("submission_id")
            latest_id = str(raw_id) if raw_id is not None else None

    if latest_ts is None:
        return CooldownStatus(active=False)

    elapsed = (ref_now - latest_ts).total_seconds()
    if elapsed < cooldown_seconds:
        remaining = max(0.0, cooldown_seconds - elapsed)
        return CooldownStatus(
            active=True,
            remaining_seconds=remaining,
            last_submission_id=latest_id,
            last_accepted_at=latest_ts,
        )
    return CooldownStatus(
        active=False,
        remaining_seconds=0.0,
        last_submission_id=latest_id,
        last_accepted_at=latest_ts,
    )


# --------------------------------------------------------------- HTTP client

def _decode_json_body(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return raw.decode("utf-8", errors="replace")


def _write_cookie_file(path: Path, cookie: str) -> None:
    pending: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            pending = Path(handle.name)
            handle.write(cookie + "\n")
        os.replace(pending, path)
    except OSError:
        raise ConfigError("Could not update EE cookie file.", exit_code=2) from None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class EngineExchangeClient:
    """Minimal stdlib HTTP client for EngineExchange's team submission endpoints."""

    def __init__(
        self,
        auth: AuthConfig,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.auth = auth
        self.timeout_s = timeout_s
        self.sleep_fn = sleep_fn
        self._secrets = auth.secrets()

    def _mask(self, text: str) -> str:
        return mask_secrets(text, self._secrets)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        status, body, _ = self._request_with_cookies(method, path, payload)
        return status, body

    def _request_with_cookies(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any, list[str]]:
        if self.auth.session_id is not None and path != SESSION_AUTH_PATH:
            session = urllib.parse.quote(self.auth.session_id, safe="")
            path = f"/api/sessions/{session}/rc/{path.removeprefix('/api/')}"
        url = f"{self.auth.base_url}{path}"
        headers = {
            "Accept": "application/json",
            "User-Agent": "rc-dev-auto-submit/1.0",
        }
        if method == "POST":
            base = urllib.parse.urlsplit(self.auth.base_url)
            origin = f"{base.scheme}://{base.netloc}"
            headers.update({"Origin": origin, "Referer": f"{origin}/"})
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        req.add_unredirected_header("Cookie", self.auth.session_cookie)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                cookies = resp.headers.get_all("Set-Cookie", []) if resp.url == url else []
                return resp.status, _decode_json_body(resp.read()), cookies
        except urllib.error.HTTPError as exc:
            body = _decode_json_body(exc.read())
            return exc.code, body, []
        except urllib.error.URLError as exc:
            raise SubmissionHttpError(
                self._mask(f"{method} {path} network error: {exc.reason}"),
                retryable=True,
            ) from None
        except TimeoutError:
            raise SubmissionHttpError(
                f"{method} {path} timed out after {self.timeout_s:.1f}s",
                retryable=True,
            ) from None

    def check_session(self) -> dt.datetime | None:
        status, body, headers = self._request_with_cookies("GET", SESSION_AUTH_PATH)
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("user"), dict):
            raise AuthError("EE session expired: refresh cookie", exit_code=3)

        for header in headers:
            parsed = SimpleCookie()
            try:
                parsed.load(header)
            except CookieError:
                continue
            session = parsed.get(SESSION_COOKIE_NAME)
            if session is None or not session.value:
                continue
            cookies = [
                part.strip() for part in self.auth.session_cookie.split(";")
                if part.strip() and part.partition("=")[0].strip() != SESSION_COOKIE_NAME
            ]
            cookies.append(f"{SESSION_COOKIE_NAME}={session.coded_value}")
            cookie = "; ".join(cookies)
            if self.auth.cookie_file is not None:
                _write_cookie_file(self.auth.cookie_file, cookie)
            self.auth = replace(self.auth, session_cookie=cookie)
            self._secrets += self.auth.secrets()
            break
        return parse_timestamp(body.get("expires"))

    def _check_auth_error(self, status: int, path: str, body: Any) -> None:
        if status in (401, 403):
            detail = self._mask(str(body))
            raise AuthError(
                f"EngineExchange auth failed ({status} on {path}): {detail}. "
                "Refresh EE_SESSION_COOKIE from a logged-in browser.",
                exit_code=3,
            )

    def list_submissions(self) -> list[dict[str, Any]]:
        path = "/api/submissions?limit=50"
        status, body = self._request("GET", path)
        self._check_auth_error(status, path, body)
        if status != 200:
            raise SubmissionHttpError(
                self._mask(f"GET /api/submissions returned {status}: {body}"),
                status=status,
                retryable=status >= 500,
            )
        if isinstance(body, list):
            return [x for x in body if isinstance(x, dict)]
        if isinstance(body, dict):
            for key in ("submissions", "items", "data"):
                val = body.get(key)
                if isinstance(val, list):
                    return [x for x in val if isinstance(x, dict)]
        raise SubmissionHttpError(
            self._mask(f"Unexpected GET /api/submissions payload shape: {type(body).__name__}"),
            status=status,
        )

    def get_cooldown(self) -> CooldownStatus | None:
        path = "/api/submission-cooldown"
        status, body = self._request("GET", path)
        self._check_auth_error(status, path, body)
        if status == 404 and self.auth.session_id is None:
            return None  # Older standalone gateways only expose submission history.
        if status != 200:
            raise SubmissionHttpError(
                self._mask(f"GET {path} returned {status}: {body}"), status=status, retryable=status >= 500,
            )
        remaining = body.get("remaining_seconds") if isinstance(body, dict) else None
        if type(remaining) not in (int, float) or remaining < 0 or not math.isfinite(remaining):
            raise SubmissionHttpError(f"GET {path} did not return valid remaining_seconds.", status=status)
        return CooldownStatus(active=remaining > 0, remaining_seconds=remaining)

    def accepts_weights_revision(self) -> bool:
        path = "/api/rules"
        status, body = self._request("GET", path)
        self._check_auth_error(status, path, body)
        if status == 404 and self.auth.session_id is None:
            return True  # Preserve pinned submissions on standalone gateways without /api/rules.
        if status != 200:
            raise SubmissionHttpError(
                self._mask(f"GET {path} returned {status}: {body}"), status=status, retryable=status >= 500,
            )
        mode = body.get("runtime_mode") if isinstance(body, dict) else None
        if not isinstance(mode, str) or not mode:
            raise SubmissionHttpError(f"GET {path} did not return a runtime_mode.", status=status)
        return mode == "pinned_image"

    def create_submission(
        self,
        payload: dict[str, Any],
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        log_fn: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        for attempt in range(max_retries + 1):
            status, body = self._request("POST", "/api/submissions", payload=payload)
            self._check_auth_error(status, "/api/submissions", body)

            if status in (200, 201):
                if isinstance(body, dict):
                    return body
                raise SubmissionHttpError(
                    self._mask(f"POST /api/submissions returned {status} with non-object body: {body}"),
                    status=status,
                )

            if status in (400, 422):
                detail = self._mask(json.dumps(body) if isinstance(body, (dict, list)) else str(body))
                raise RefusedSubmissionError(
                    f"Submission refused by EngineExchange ({status}; no cooldown started): {detail}",
                    exit_code=4,
                )

            if status == 429:
                detail = self._mask(json.dumps(body) if isinstance(body, (dict, list)) else str(body))
                raise CooldownActiveError(
                    f"Submission blocked by cooldown (429): {detail}",
                    exit_code=0,
                )

            if status == 503 and isinstance(body, dict) and body.get("retryable") is True:
                if attempt < max_retries:
                    delay = retry_backoff_s * (2 ** attempt)
                    if log_fn:
                        log_fn(
                            f"POST /api/submissions returned 503 (retryable); "
                            f"retrying in {delay:.1f}s ({attempt + 1}/{max_retries})..."
                        )
                    self.sleep_fn(delay)
                    continue
                detail = self._mask(json.dumps(body))
                raise SubmissionHttpError(
                    f"POST /api/submissions failed after {max_retries} retries (503 retryable): {detail}",
                    status=503,
                    retryable=True,
                    exit_code=5,
                )

            detail = self._mask(json.dumps(body) if isinstance(body, (dict, list)) else str(body))
            raise SubmissionHttpError(
                f"POST /api/submissions failed ({status}): {detail}",
                status=status,
                retryable=status >= 500,
                exit_code=5,
            )

        raise SubmissionHttpError("POST /api/submissions exhausted retries", status=503, retryable=True, exit_code=5)

    def get_submission(self, submission_id: int | str) -> dict[str, Any]:
        path = f"/api/submissions/{submission_id}"
        status, body = self._request("GET", path)
        self._check_auth_error(status, path, body)
        if status == 404:
            raise SubmissionHttpError(f"Submission {submission_id} not found (404)", status=404, exit_code=6)
        if status != 200 or not isinstance(body, dict):
            detail = self._mask(str(body))
            raise SubmissionHttpError(
                f"GET {path} returned {status}: {detail}",
                status=status,
                retryable=status >= 500,
            )
        return body

    def get_submission_log(self, submission_id: int | str) -> dict[str, Any] | None:
        path = f"/api/submissions/{submission_id}/log"
        status, body = self._request("GET", path)
        self._check_auth_error(status, path, body)
        if status == 404:
            return None
        if status != 200 or not isinstance(body, dict):
            return None
        return body

    def get_rank(self) -> dict[str, Any] | None:
        status, body = self._request("GET", "/api/rank")
        self._check_auth_error(status, "/api/rank", body)
        if status == 200 and isinstance(body, dict):
            return body
        return None


# ------------------------------------------------------------------- Polling

def submission_state(sub: dict[str, Any]) -> str:
    return str(sub.get("state") or sub.get("status") or "unknown").lower()


def extract_submission_id(sub: dict[str, Any]) -> str:
    raw = sub.get("id") if sub.get("id") is not None else sub.get("submission_id")
    if raw is None:
        raise SubmissionHttpError("Submission response missing 'id' field.")
    return str(raw)


def poll_submission(
    client: EngineExchangeClient,
    submission_id: int | str,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    on_poll: Callable[[dict[str, Any]], None] | None = None,
    max_transient_errors: int = 5,
) -> dict[str, Any]:
    """Poll GET /api/submissions/{id} until state is 'scored' or 'failed'."""
    deadline = monotonic_fn() + timeout_s
    transient_errors = 0

    while True:
        try:
            sub = client.get_submission(submission_id)
            transient_errors = 0
        except SubmissionHttpError as exc:
            if not exc.retryable or transient_errors >= max_transient_errors:
                raise
            transient_errors += 1
            if monotonic_fn() >= deadline:
                raise TimeoutError(f"Timed out polling submission {submission_id}") from exc
            sleep_fn(poll_interval_s)
            continue

        if on_poll:
            on_poll(sub)

        if submission_state(sub) in TERMINAL_STATES:
            return sub

        if monotonic_fn() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_s:.0f}s waiting for submission {submission_id} "
                f"(last state: {submission_state(sub)})"
            )
        sleep_fn(poll_interval_s)


# ------------------------------------------------------ Formatting & logging

def _fmt_score(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return str(value)


def _fmt_task_scores(scores: Any) -> str:
    if not isinstance(scores, dict) or not scores:
        return "none"
    parts = [f"{k}={_fmt_score(v)}" for k, v in sorted(scores.items(), key=lambda kv: str(kv[0]))]
    return ", ".join(parts)


def _extract_metrics(sub: dict[str, Any]) -> dict[str, Any]:
    summary = sub.get("evaluation_summary") or {}
    public_rows = summary.get("public") if isinstance(summary, dict) else None
    public_rows = public_rows if isinstance(public_rows, list) else []

    resources = summary.get("resources") if isinstance(summary, dict) else None
    resources = resources if isinstance(resources, dict) else {}

    act_ms = resources.get("act_ms") if isinstance(resources.get("act_ms"), dict) else {}
    p50_ms = act_ms.get("p50")
    p95_ms = act_ms.get("p95")
    peak_gib = resources.get("memory_peak_gib")

    pub_successes = sum(1 for r in public_rows if isinstance(r, dict) and r.get("success"))
    pub_total = len(public_rows)
    qualities = [
        float(r["quality"])
        for r in public_rows
        if isinstance(r, dict) and r.get("success") and r.get("quality") is not None
    ]
    steps = [
        int(r["steps"])
        for r in public_rows
        if isinstance(r, dict) and r.get("steps") is not None
    ]

    mean_q = f"{statistics.mean(qualities):.3f}" if qualities else "–"
    median_steps = f"{int(statistics.median(steps))} (public)" if steps else "–"
    completion = f"{pub_successes}/{pub_total} (public)" if pub_total else "–"

    failure = sub.get("failure") if isinstance(sub.get("failure"), dict) else None
    fail_code = failure.get("code") if failure else None
    fail_charged = failure.get("charged") if failure else None
    fail_stage = failure.get("stage") if failure else None

    return {
        "id": sub.get("id") if sub.get("id") is not None else sub.get("submission_id"),
        "state": submission_state(sub),
        "score_total": sub.get("score_total"),
        "public_task_scores": sub.get("public_task_scores") or {},
        "hidden_task_scores": sub.get("hidden_task_scores") or {},
        "completion": completion,
        "mean_q": mean_q,
        "median_steps": median_steps,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "peak_gib": peak_gib,
        "fail_code": fail_code,
        "fail_charged": fail_charged,
        "fail_stage": fail_stage,
    }


def _fmt_rank(rank_info: dict[str, Any] | None) -> str:
    if not isinstance(rank_info, dict):
        return "unranked"
    rank = rank_info.get("rank")
    score = rank_info.get("score")
    pos = rank_info.get("position")
    if rank is None:
        return "unranked"
    extra = f" (best {_fmt_score(score)}, pos {pos})" if score is not None else ""
    return f"#{rank}{extra}"


def format_status_report(
    sub: dict[str, Any],
    rank_info: dict[str, Any] | None = None,
    log_data: dict[str, Any] | None = None,
) -> str:
    m = _extract_metrics(sub)
    lines = [
        f"Submission #{m['id']} — state: {m['state']}",
        f"  score_total:        {_fmt_score(m['score_total'])}",
        f"  public_task_scores: {_fmt_task_scores(m['public_task_scores'])}",
        f"  hidden_task_scores: {_fmt_task_scores(m['hidden_task_scores'])}",
        f"  public completion:  {m['completion']} | mean Q: {m['mean_q']} | median steps: {m['median_steps']}",
        f"  act latency:        p50={m['p50_ms'] if m['p50_ms'] is not None else '–'} ms / "
        f"p95={m['p95_ms'] if m['p95_ms'] is not None else '–'} ms",
        f"  peak memory:        {m['peak_gib'] if m['peak_gib'] is not None else '–'} GiB",
        f"  leaderboard rank:   {_fmt_rank(rank_info)}",
    ]
    if m["fail_code"] is not None:
        lines.append(
            f"  failure:            code={m['fail_code']} stage={m['fail_stage']} charged={m['fail_charged']}"
        )
    if log_data and isinstance(log_data.get("snapshots"), list):
        lines.append(f"  log snapshots:      {len(log_data['snapshots'])} (hidden_withheld={log_data.get('hidden_withheld')})")
        for snap in log_data["snapshots"]:
            if not isinstance(snap, dict):
                continue
            label = snap.get("label", "?")
            phase = snap.get("phase", "?")
            text = (snap.get("text") or "").strip()
            lines.append(f"--- log [{label} / {phase}] ---")
            if text:
                lines.append(text)
    return "\n".join(lines)


def format_results_row(
    sub: dict[str, Any],
    commit: str,
    hf_rev: str,
    rank_info: dict[str, Any] | None = None,
    when: dt.datetime | None = None,
) -> str:
    """Format a Markdown table row matching `docs/results.md`."""
    ts = (when or london_now()).strftime("%a %H:%M")
    m = _extract_metrics(sub)
    short_commit = commit[:7]
    short_rev = hf_rev[:7]
    p95 = f"{m['p95_ms']:.0f}" if isinstance(m["p95_ms"], (int, float)) else "–"
    peak = f"{m['peak_gib']:.1f}" if isinstance(m["peak_gib"], (int, float)) else "–"
    leaderboard = _fmt_score(m["score_total"]) if m["state"] == "scored" else f"FAILED ({m['fail_code'] or 'unknown'})"

    note_parts = [f"id={m['id']}", f"state={m['state']}"]
    if m["public_task_scores"]:
        note_parts.append(f"public: {_fmt_task_scores(m['public_task_scores'])}")
    if m["hidden_task_scores"]:
        note_parts.append(f"hidden: {_fmt_task_scores(m['hidden_task_scores'])}")
    if m["fail_code"] is not None:
        note_parts.append(f"failure={m['fail_code']} (charged={m['fail_charged']})")
    if rank_info and rank_info.get("rank") is not None:
        note_parts.append(f"rank={_fmt_rank(rank_info)}")

    notes = "; ".join(note_parts).replace("|", "/")
    return (
        f"| {ts} | {short_commit} | main@{short_commit} | {short_rev} | "
        f"judged: 2 public + 4 hidden | judged | {m['completion']} | {m['mean_q']} | "
        f"{m['median_steps']} | {p95} | {peak} | {leaderboard} | {notes} |"
    )


def format_board_last_submission(
    sub: dict[str, Any],
    repo_slug: str,
    commit: str,
    model_repo: str,
    hf_rev: str,
    rank_info: dict[str, Any] | None = None,
    when: dt.datetime | None = None,
) -> str:
    """Format the BOARD.md Pinned '- **Last submission:** ...' line."""
    ts = (when or london_now()).strftime("%a %H:%M")
    m = _extract_metrics(sub)
    short_commit = commit[:7]
    short_rev = hf_rev[:7]

    details: list[str] = []
    if m["public_task_scores"]:
        details.append(f"public: {_fmt_task_scores(m['public_task_scores'])}")
    if m["hidden_task_scores"]:
        details.append(f"hidden: {_fmt_task_scores(m['hidden_task_scores'])}")
    if m["fail_code"] is not None:
        details.append(f"failure: {m['fail_code']} (charged={m['fail_charged']})")
    if rank_info and rank_info.get("rank") is not None:
        details.append(f"rank {_fmt_rank(rank_info)}")

    detail_str = f" ({'; '.join(details)})" if details else ""
    p95 = f"{m['p95_ms']:.0f} ms" if isinstance(m["p95_ms"], (int, float)) else "–"
    peak = f"{m['peak_gib']:.1f} GiB" if isinstance(m["peak_gib"], (int, float)) else "–"
    outcome = f"**{_fmt_score(m['score_total'])}**" if m["state"] == "scored" else f"**FAILED ({m['fail_code'] or 'unknown'})**"

    return (
        f"{LAST_SUBMISSION_MARKER} {ts} {m['state']} (id #{m['id']}): "
        f"`{repo_slug}@{short_commit}` + `{model_repo}@{short_rev}` → {outcome}{detail_str}; "
        f"peak {peak}, /act p95 {p95}."
    )


def append_results_row(results_path: Path, row: str) -> None:
    existing = results_path.read_text(encoding="utf-8") if results_path.exists() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    results_path.write_text(existing + row + "\n", encoding="utf-8")


def update_board_last_submission(board_path: Path, line: str) -> None:
    """Replace the '- **Last submission:**' line under Pinned, or insert it if absent."""
    text = board_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for i, existing in enumerate(lines):
        if existing.startswith(LAST_SUBMISSION_MARKER):
            lines[i] = line
            board_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return

    try:
        pinned_idx = next(i for i, existing in enumerate(lines) if existing.strip() == "## Pinned")
    except StopIteration as exc:
        raise ConfigError("Could not find '## Pinned' section in BOARD.md.", exit_code=2) from exc

    lines.insert(pinned_idx + 1, line)
    board_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def record_results_and_maybe_commit(
    repo_root: Path,
    board_file: Path,
    results_file: Path,
    row: str,
    board_line: str,
    *,
    commit_results: bool,
    submission_id: str,
    person: str | None = None,
    push: bool = True,
    max_push_attempts: int = 3,
) -> None:
    """Write docs/results.md + BOARD.md; with commit_results, replay cleanly on latest origin/main."""
    if not commit_results:
        append_results_row(results_file, row)
        update_board_last_submission(board_file, board_line)
        return

    who = person or os.environ.get("RC_PERSON") or "Submit"
    rel_paths = [
        str(p.resolve().relative_to(repo_root.resolve()))
        for p in (board_file, results_file)
    ]

    for attempt in range(max_push_attempts):
        if push:
            _git(repo_root, "fetch", "--quiet", "origin")
            if attempt == 0:
                _git(repo_root, "merge", "--ff-only", "origin/main")
            else:
                # Undo only our own previous unpushed results commit without touching unrelated files.
                _git(repo_root, "reset", "--soft", "HEAD~1")
                _git(repo_root, "checkout", "HEAD", "--", *rel_paths)
                _git(repo_root, "merge", "--ff-only", "origin/main")

        append_results_row(results_file, row)
        update_board_last_submission(board_file, board_line)
        _git(repo_root, "add", "--", *rel_paths)
        _git(repo_root, "commit", "-m", f"[{who}] submit: record submission #{submission_id}", "--", *rel_paths)

        if not push:
            return
        if _git(repo_root, "push", "origin", "HEAD:main", check=False).returncode == 0:
            return

    raise AutoSubmitError(
        f"Submission #{submission_id} results were committed locally to BOARD.md and docs/results.md, "
        f"but pushing to origin/main failed after {max_push_attempts} attempts."
    )


# ----------------------------------------------------------- Orchestration

def run_auto_submit(
    *,
    live: bool = False,
    commit_results: bool = False,
    repo_root: Path = REPO_ROOT,
    board_path: Path | None = None,
    results_path: Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
    repo_url_override: str | None = None,
    commit_override: str | None = None,
    model_repo_override: str | None = None,
    revision_override: str | None = None,
    body_field_map_json: str | None = None,
    cookie_file: Path | None = None,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
    cooldown_seconds: int = COOLDOWN_SECONDS,
    fetch_git: bool = True,
    pytest_runner: Callable[[Path], GateResult] | None = None,
    prepare_runner: Callable[[Path, str, str], GateResult] | None = None,
    now_fn: Callable[[], dt.datetime] = utc_now,
    sleep_fn: Callable[[float], None] = time.sleep,
    log_fn: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> RunOutcome:
    """Execute one auto-submission cycle (dry-run by default; POST only when live=True)."""
    board_file = board_path or (repo_root / "BOARD.md")
    results_file = results_path or (repo_root / "docs" / "results.md")

    auth = load_auth(env=env, cookie_file=cookie_file)
    field_map = parse_body_field_map(env=env, cli_json=body_field_map_json)
    log_fn(
        f"auto_submit: mode={'LIVE' if live else 'DRY-RUN'} | "
        f"base_url={auth.safe_base_url()} | cookie={MASK}"
    )

    # (a) Resolve latest main commit + latest pinned model revision from BOARD.md
    if repo_url_override and commit_override:
        repo_url, commit = normalize_github_url(repo_url_override), commit_override
    else:
        git_url, git_commit = resolve_latest_main(repo_root, fetch=fetch_git)
        repo_url = normalize_github_url(repo_url_override) if repo_url_override else git_url
        commit = commit_override or git_commit
        if not commit_override:
            ensure_head_matches_commit(repo_root, commit)

    if model_repo_override and revision_override:
        norm_repo = normalize_model_repo_id(model_repo_override)
        pin = ModelPin(
            repo_id=norm_repo,
            revision=revision_override,
            model_url=f"https://huggingface.co/{norm_repo}",
        )
    else:
        pin = parse_latest_hf_model(board_file.read_text(encoding="utf-8"))
        if model_repo_override:
            norm_repo = normalize_model_repo_id(model_repo_override)
            pin = ModelPin(
                repo_id=norm_repo,
                revision=revision_override or pin.revision,
                model_url=f"https://huggingface.co/{norm_repo}",
                raw_line=pin.raw_line,
            )
        elif revision_override:
            pin = ModelPin(
                repo_id=pin.repo_id,
                revision=revision_override,
                model_url=pin.model_url,
                raw_line=pin.raw_line,
            )

    log_fn(f"Candidate: {repo_url}@{commit} + {pin.model_url}@{pin.revision}")

    # (b) Pre-submit gates: pytest -q AND prepare_submission.py ALL PASS
    run_pytest = pytest_runner or (lambda root: run_pytest_gate(root))
    pytest_res = run_pytest(repo_root)
    if not pytest_res.ok:
        raise GateError(
            f"Refusing to submit: '{pytest_res.name}' failed (exit {pytest_res.returncode}).\n"
            f"{pytest_res.output}",
            exit_code=10,
        )
    log_fn("Gate 1/2 PASS: pytest -q")

    run_prepare = prepare_runner or (
        lambda root, m, r: run_prepare_submission_gate(root, m, r)
    )
    prep_res = run_prepare(repo_root, pin.repo_id, pin.revision)
    if not prep_res.ok:
        raise GateError(
            f"Refusing to submit: '{prep_res.name}' did not print ALL PASS (exit {prep_res.returncode}).\n"
            f"{prep_res.output}",
            exit_code=11,
        )
    log_fn("Gate 2/2 PASS: prepare_submission.py ALL PASS")

    # (c) Check the server's cooldown just before creating a submission.
    client = EngineExchangeClient(auth=auth, sleep_fn=sleep_fn)
    expires = client.check_session()
    if expires is not None:
        log_fn(f"EE session expires: {expires.isoformat()}")
    cooldown = client.get_cooldown()
    if cooldown is None:
        cooldown = check_cooldown(client.list_submissions(), now=now_fn(), cooldown_seconds=cooldown_seconds)
    if cooldown.active:
        mins = cooldown.remaining_seconds / 60.0
        last = f"; last charged submission #{cooldown.last_submission_id}" if cooldown.last_submission_id else ""
        log_fn(f"Skipping submission: cooldown active ({mins:.1f} min remaining{last}).")
        return RunOutcome(action="skipped_cooldown", cooldown=cooldown)
    log_fn("Cooldown check PASS: ready to submit.")

    accepts_revision = client.accepts_weights_revision()
    if live and not accepts_revision:
        raise ConfigError("Refusing live submission: this session cannot pin the tested weights revision.", exit_code=2)
    payload = build_submit_payload(
        repo_url=repo_url,
        commit=commit,
        model_url=pin.model_url,
        model_revision=pin.revision if accepts_revision else None,
        field_map=field_map,
    )

    if not live:
        log_fn("DRY-RUN: skipping POST /api/submissions (pass --live to submit for real).")
        log_fn(f"DRY-RUN payload: {json.dumps(payload, sort_keys=True)}")
        return RunOutcome(action="dry_run", payload=payload, cooldown=cooldown)

    # (d) Live POST /api/submissions
    created = client.create_submission(
        payload=payload,
        max_retries=max_retries,
        retry_backoff_s=retry_backoff_s,
        log_fn=log_fn,
    )
    sub_id = extract_submission_id(created)
    log_fn(f"Submitted! submission_id={sub_id} (state={submission_state(created)})")

    # (e) Poll until scored/failed
    def _on_poll(sub: dict[str, Any]) -> None:
        progress = sub.get("progress") if isinstance(sub.get("progress"), dict) else {}
        phase = progress.get("phase") or "-"
        requeue = sub.get("requeue_notice")
        extra = f" | requeued: {requeue.get('text')}" if isinstance(requeue, dict) else ""
        log_fn(f"  poll #{sub_id}: state={submission_state(sub)} phase={phase}{extra}")

    final_sub = poll_submission(
        client=client,
        submission_id=sub_id,
        poll_interval_s=poll_interval_s,
        timeout_s=poll_timeout_s,
        sleep_fn=sleep_fn,
        on_poll=_on_poll,
    )
    rank_info = client.get_rank()

    # (f) Record results in docs/results.md and BOARD.md Pinned
    when = london_now()
    row = format_results_row(final_sub, commit=commit, hf_rev=pin.revision, rank_info=rank_info, when=when)
    board_line = format_board_last_submission(
        final_sub,
        repo_slug=repo_slug_from_url(repo_url),
        commit=commit,
        model_repo=pin.repo_id,
        hf_rev=pin.revision,
        rank_info=rank_info,
        when=when,
    )
    record_results_and_maybe_commit(
        repo_root,
        board_file,
        results_file,
        row,
        board_line,
        commit_results=commit_results,
        submission_id=sub_id,
    )
    log_fn(format_status_report(final_sub, rank_info=rank_info))
    log_fn(f"Recorded row in {results_file} and updated {board_file} Pinned.")
    if commit_results:
        log_fn("Committed and pushed BOARD.md + docs/results.md so the checkout stays clean.")
    else:
        log_fn("Note: commit/push BOARD.md and docs/results.md before the next hourly run (or pass --commit-results).")

    return RunOutcome(
        action="submitted",
        submission_id=sub_id,
        submission=final_sub,
        rank=rank_info,
        payload=payload,
        cooldown=cooldown,
    )


def run_status(
    submission_id: str,
    *,
    fetch_log: bool = False,
    env: dict[str, str] | os._Environ[str] | None = None,
    cookie_file: Path | None = None,
    log_fn: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    auth = load_auth(env=env, cookie_file=cookie_file)
    client = EngineExchangeClient(auth=auth)
    expires = client.check_session()
    if expires is not None:
        log_fn(f"EE session expires: {expires.isoformat()}")
    sub = client.get_submission(submission_id)
    rank_info = client.get_rank()
    log_data = client.get_submission_log(submission_id) if fetch_log else None
    log_fn(format_status_report(sub, rank_info=rank_info, log_data=log_data))
    return sub, rank_info


# ----------------------------------------------------------------------- CLI

def _add_submit_args(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run all checks and cooldown query without POSTing (this is the default).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Actually POST /api/submissions, poll to completion, and update docs/results.md + BOARD.md.",
    )
    parser.add_argument("--repo-url", default=None, help="Override GitHub repo URL (default: origin remote).")
    parser.add_argument("--commit", default=None, help="Override commit SHA (default: latest origin/main).")
    parser.add_argument("--model", default=None, help="Override HF model repo (default: latest BOARD.md HF publish).")
    parser.add_argument("--revision", default=None, help="Override HF model revision SHA.")
    parser.add_argument(
        "--body-field-map",
        default=None,
        help="JSON dict mapping {repo_url, commit, model_url, model_revision} to API field names.",
    )
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S, help="Poll interval seconds.")
    parser.add_argument("--poll-timeout", type=float, default=DEFAULT_POLL_TIMEOUT_S, help="Poll timeout seconds.")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help="Retries on 503 retryable.")
    parser.add_argument("--retry-backoff", type=float, default=DEFAULT_RETRY_BACKOFF_S, help="Initial 503 backoff s.")
    parser.add_argument("--no-fetch", action="store_true", help="Skip `git fetch origin` before reading origin/main.")
    parser.add_argument(
        "--commit-results",
        action="store_true",
        help="With --live, commit and push BOARD.md + docs/results.md so the next hourly run sees a clean tree.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated hourly submission runner for EngineExchange (default: dry-run; pass --live to POST)."
    )
    subparsers = parser.add_subparsers(dest="command")

    submit_p = subparsers.add_parser("submit", help="Run gates, check cooldown, and submit (dry-run unless --live).")
    _add_submit_args(submit_p)

    status_p = subparsers.add_parser("status", help="Read any submission's status, scores, and current rank.")
    status_p.add_argument("submission_id", help="Numeric or string submission id.")
    status_p.add_argument("--log", action="store_true", help="Also fetch GET /api/submissions/{id}/log.")
    for command in (submit_p, status_p):
        command.add_argument("--cookie-file", type=Path, help="Private cookie file (default: EE_COOKIE_FILE).")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Default to the `submit` subcommand when invoked without an explicit subcommand
    # (e.g. `auto_submit.py --dry-run` or `auto_submit.py --live`).
    if not raw_args or raw_args[0] not in ("submit", "status", "-h", "--help"):
        raw_args = ["submit", *raw_args]

    parser = build_parser()
    args = parser.parse_args(raw_args)

    try:
        if args.command == "status":
            run_status(args.submission_id, fetch_log=args.log, cookie_file=args.cookie_file)
            return 0

        run_auto_submit(
            live=bool(args.live),
            commit_results=bool(args.commit_results),
            repo_url_override=args.repo_url,
            commit_override=args.commit,
            model_repo_override=args.model,
            revision_override=args.revision,
            body_field_map_json=args.body_field_map,
            cookie_file=args.cookie_file,
            poll_interval_s=args.poll_interval,
            poll_timeout_s=args.poll_timeout,
            max_retries=args.max_retries,
            retry_backoff_s=args.retry_backoff,
            fetch_git=not args.no_fetch,
        )
        return 0
    except AutoSubmitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return exc.exit_code
    except TimeoutError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 7


if __name__ == "__main__":
    sys.exit(main())

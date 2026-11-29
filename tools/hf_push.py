#!/usr/bin/env python3
"""Publish a model or dataset folder to the team Hugging Face org, then pin it on BOARD.md.

    python tools/hf_push.py model|dataset <local_dir> <repo_name> [--message "..."] [--what "..."]
                            [--private] [--no-board] [--allow CHECK ...]

    from tools.hf_push import push
    result = push("model", out_dir, "perception-v1", message="epoch 12", what="perception v1, val 3.1 mm")

Auth comes from HF_TOKEN (or `hf auth login`); the token is never printed or written anywhere.
Exit codes: 0 ok, 1 refused (folder checks), 2 auth/config problem, 3 upload failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policy.common.config import HF_ORG, HF_ORG_PLACEHOLDER, MAX_SNAPSHOT_BYTES  # noqa: E402

BOARD = REPO_ROOT / "BOARD.md"
BOARD_MARKER = "- **HF publishes**"

# Never uploaded: caches, VCS, secrets, trainer state we don't load.
IGNORE_PATTERNS: tuple[str, ...] = (
    ".cache/*", "*/.cache/*", "__pycache__/*", "*/__pycache__/*", "*.pyc",
    ".git/*", "*/.git/*", ".DS_Store", "*/.DS_Store", ".env", "*/.env", "*.token",
    "checkpoint-*/*", "*/checkpoint-*/*", "wandb/*", "*/wandb/*", "*.tmp", "*.lock",
    "*optimizer.pt", "*optimizer.bin", "*optimizer*.safetensors", "*scheduler.pt",
    "*rng_state*.pth", "*training_args.bin", "*training_state*",
)

# Rejected at submit (pack contestants/SUBMIT.md, "Your model").
REJECTED_SUFFIXES = (
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
    ".engine", ".plan", ".trt", ".ptx", ".cubin", ".fatbin",
    ".so", ".dll", ".dylib", ".pyd", ".exe", ".o", ".a", ".whl",
)
# Loadable, but the team rule is safetensors only for weights.
NON_SAFETENSORS_WEIGHTS = (".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle")
CONFIG_NAMES = ("config.json", "config.yaml", "config.yml", "config.toml")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json",
                   "vocab.txt", "spiece.model", "sentencepiece.bpe.model")
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "image_processor_config.json")
LICENSE_PREFIXES = ("license", "licence", "copying")
ORIGIN_FILE = "ORIGIN.txt"   # marks a re-uploaded pretrained model: hub id + revision + licence
HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
HUB_KEYS = re.compile(r"(model_name|model_id|repo_id|base_model|vlm_model|pretrained_path|"
                      r"tokenizer_name|processor_name|backbone)", re.I)
LARGE_DATASET_BYTES = 5 * 1024**3
LARGE_DATASET_FILES = 2000

CHECKS = ("weights", "config", "hub_ids", "tokenizer", "processor", "license", "size", "formats")


class PushError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class FolderReport:
    files: list[str] = field(default_factory=list)
    total_bytes: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)    # (check, message)
    warnings: list[str] = field(default_factory=list)

    def error(self, check: str, message: str) -> None:
        self.errors.append((check, message))


@dataclass
class PushResult:
    kind: str
    repo_id: str
    sha: str
    url: str
    files: int
    total_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- folder checks (no network)

def is_ignored(rel_path: str) -> bool:
    rel = rel_path.replace("\\", "/")
    return any(fnmatch.fnmatch(rel, pat) for pat in IGNORE_PATTERNS)


def list_files(folder: Path) -> tuple[list[str], int, list[str]]:
    """Relative POSIX paths that would be uploaded, their total size, and any symlinks found."""
    files, total, links = [], 0, []
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder).as_posix()
        if path.is_symlink():
            links.append(rel)
            continue
        if not path.is_file() or is_ignored(rel):
            continue
        files.append(rel)
        total += path.stat().st_size
    return files, total, links


def _json_strings(node: Any, key: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _json_strings(v, str(k))
    elif isinstance(node, list):
        for v in node:
            yield from _json_strings(v, key)
    elif isinstance(node, str):
        yield key, node


def _load_json(path: Path) -> Any:
    if path.stat().st_size > 5 * 1024**2:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def _has_any(folder: Path, names: Iterable[str], rel_files: set[str], root: Path) -> bool:
    """True when one of `names` exists in `folder` or one of its ancestors up to the snapshot root."""
    current = folder
    while True:
        rel_dir = current.relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        if any(prefix + n in rel_files for n in names):
            return True
        if current == root:
            return False
        current = current.parent


def check_model_folder(folder: Path) -> FolderReport:
    """Everything the judged /weights mount needs, checked locally."""
    report = FolderReport()
    files, total, links = list_files(folder)
    report.files, report.total_bytes = files, total
    rel_set = set(files)

    for rel in links:
        report.error("formats", f"symlink {rel}: upload the file itself")
    for rel in files:
        low = rel.lower()
        if low.endswith(REJECTED_SUFFIXES):
            report.error("formats", f"{rel}: rejected file type at submit (archive/binary/engine)")
        elif low.endswith(NON_SAFETENSORS_WEIGHTS):
            report.error("weights", f"{rel}: convert weights to .safetensors")

    weights = [f for f in files if f.endswith(".safetensors")]
    if not weights:
        report.error("weights", "no .safetensors weights in the folder")
    for rel in weights:
        wdir = (folder / rel).parent
        if not _has_any(wdir, CONFIG_NAMES, rel_set, folder):
            report.error("config", f"{rel}: no config.json/yaml beside it or above it")

    for rel in files:
        if not rel.endswith(".json"):
            continue
        doc = _load_json(folder / rel)
        if doc is None:
            continue
        for key, value in _json_strings(doc):
            if key == "pretrained_backbone_weights" and value:
                report.error("hub_ids", f"{rel}: pretrained_backbone_weights={value!r} downloads at load; set it to null")
            if not HUB_ID.match(value) or (folder / value).exists() or value.startswith("/weights"):
                continue
            if key == "_name_or_path":
                report.warnings.append(f"{rel}: _name_or_path={value!r} (fine if you load by path)")
            elif HUB_KEYS.search(key):
                report.error("hub_ids", f"{rel}: {key}={value!r} is a hub id; download it into a subfolder "
                                        "and point the field at /weights/<subfolder>")
        if Path(rel).name == "config.json" and isinstance(doc, dict):
            cdir = (folder / rel).parent
            if "vocab_size" in doc and not _has_any(cdir, TOKENIZER_FILES, rel_set, folder) \
                    and not any(Path(f).name in TOKENIZER_FILES for f in files):
                report.error("tokenizer", f"{rel}: has vocab_size but no tokenizer files in the snapshot")
            if "vision_config" in doc and not any(Path(f).name in PROCESSOR_FILES for f in files):
                report.error("processor", f"{rel}: vision-language config but no processor/preprocessor config")

    for rel in files:
        if Path(rel).name != ORIGIN_FILE:
            continue
        odir = Path(rel).parent.as_posix()
        prefix = "" if odir == "." else odir + "/"
        siblings = [f[len(prefix):] for f in files if f.startswith(prefix) and "/" not in f[len(prefix):]]
        if not any(s.lower().startswith(LICENSE_PREFIXES) for s in siblings):
            report.error("license", f"{odir or '.'}: re-uploaded pretrained model ({ORIGIN_FILE}) without a LICENSE file")

    if total > MAX_SNAPSHOT_BYTES:
        report.error("size", f"{total / 1024**3:.1f} GiB is over the 100 GiB snapshot limit; publish an inference branch")
    return report


def check_dataset_folder(folder: Path) -> FolderReport:
    report = FolderReport()
    files, total, links = list_files(folder)
    report.files, report.total_bytes = files, total
    for rel in links:
        report.error("formats", f"symlink {rel}: upload the file itself")
    if not files:
        report.error("formats", "folder is empty")
    return report


# ---------------------------------------------------------------- auth and repo

def resolve_repo_id(repo_name: str) -> str:
    if HF_ORG == HF_ORG_PLACEHOLDER:
        raise PushError("HF_ORG is not set: edit policy/common/config.py (BOARD B02)", 2)
    if "/" in repo_name:
        if not repo_name.startswith(HF_ORG + "/"):
            raise PushError(f"{repo_name}: team repos live under {HF_ORG}/; pass the bare name", 2)
        return repo_name
    return f"{HF_ORG}/{repo_name}"


def get_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token as hub_token
            token = hub_token()
        except ImportError as exc:
            raise PushError("huggingface_hub is not installed: pip install -U huggingface_hub", 2) from exc
    if not token:
        raise PushError("HF_TOKEN is missing: export HF_TOKEN=<fine-grained write token for the team org> "
                        "(or `hf auth login`). In Modal attach modal.Secret.from_name('huggingface').", 2)
    return token


def check_write_access(api: Any, token: str, org: str) -> str:
    """Fail early when the token cannot write to `org`. Returns the user name."""
    try:
        info = api.whoami(token=token)
    except Exception as exc:  # noqa: BLE001 - any auth failure means the same thing here
        raise PushError(f"HF token rejected ({type(exc).__name__}); create a new write token", 2) from exc
    user = info.get("name", "?")
    auth = (info.get("auth") or {}).get("accessToken") or {}
    role = auth.get("role")
    if role == "read":
        raise PushError("HF token is read-only; it needs write access to the team org", 2)
    if role == "fineGrained":
        scoped = (auth.get("fineGrained") or {}).get("scoped") or []
        ok = any((s.get("entity") or {}).get("name") == org and "repo.write" in (s.get("permissions") or [])
                 for s in scoped)
        if not ok:
            raise PushError(f"fine-grained HF token has no repo.write on {org}; edit its permissions", 2)
    elif role == "write":
        orgs = {o.get("name") for o in info.get("orgs") or []}
        if org != user and org not in orgs:
            raise PushError(f"HF user {user} is not a member of {org}", 2)
    return user


def ensure_repo(api: Any, repo_id: str, kind: str, private: bool, token: str) -> None:
    api.create_repo(repo_id, repo_type=kind, private=private, exist_ok=True, token=token)
    if kind != "model":
        return
    info = api.model_info(repo_id, token=token)
    if getattr(info, "private", False) or getattr(info, "gated", False):
        api.update_repo_settings(repo_id, private=False, gated=False, repo_type="model", token=token)
        info = api.model_info(repo_id, token=token)
        if info.private or info.gated:
            raise PushError(f"{repo_id} is still private or gated; judging rejects it. Fix it on the Hub.", 3)


# ---------------------------------------------------------------- BOARD.md

def london_now() -> dt.datetime:
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo("Europe/London"))
    except Exception:  # noqa: BLE001 - tzdata missing on some Windows installs
        return dt.datetime.now()


def board_line(result: PushResult, what: str, person: str) -> str:
    when = london_now().strftime("%a %H:%M")
    return f"  - {when} [{person}] {result.kind} `{result.repo_id}` @ `{result.sha}`: {what} ({result.url})"


def insert_board_line(text: str, line: str) -> str:
    """Append `line` under the HF publishes bullet in Pinned (or at the end of Pinned)."""
    lines = text.splitlines()
    try:
        idx = next(i for i, l in enumerate(lines) if l.startswith(BOARD_MARKER))
        end = idx + 1
        while end < len(lines) and lines[end].startswith("  - "):
            end += 1
    except StopIteration:
        start = next(i for i, l in enumerate(lines) if l.strip() == "## Pinned")
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
    lines.insert(end, line)
    return "\n".join(lines) + "\n"


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=check, text=True, capture_output=True)


def _sync() -> None:
    bash = shutil.which("bash")
    if bash:
        subprocess.run([bash, str(REPO_ROOT / "tools" / "sync.sh")], cwd=REPO_ROOT, check=True)
    else:
        _git("pull", "--rebase", "--autostash", "origin", "main")


def record_on_board(result: PushResult, what: str, person: str | None = None, push_git: bool = True) -> str:
    """Pin the publish on BOARD.md, commit only BOARD.md and push. Prints the line if there is no checkout."""
    person = person or os.environ.get("RC_PERSON", "??")
    line = board_line(result, what, person)
    if not (REPO_ROOT / ".git").exists() or not BOARD.exists():
        print(f"BOARD line (no git checkout here; add it under Pinned):\n{line}", flush=True)
        return line
    try:
        _sync()
        BOARD.write_text(insert_board_line(BOARD.read_text(encoding="utf-8"), line), encoding="utf-8")
        _git("commit", "-m", f"[{person}] HF {result.kind} {result.repo_id}@{result.sha[:12]}", "--", "BOARD.md")
        if push_git:
            if _git("push", "origin", "HEAD:main", check=False).returncode != 0:
                _git("pull", "--rebase", "--autostash", "origin", "main")
                _git("push", "origin", "HEAD:main")
    except (subprocess.CalledProcessError, StopIteration) as exc:
        print(f"WARNING: could not update BOARD.md ({exc}); add this line by hand:\n{line}", flush=True)
    return line


# ---------------------------------------------------------------- push

def push(kind: str, local_dir: str | Path, repo_name: str, message: str | None = None,
         private: bool = False, what: str | None = None, board: bool = True,
         allow: Iterable[str] = (), delete_patterns: Iterable[str] = ()) -> PushResult:
    """Check, create the repo if missing, upload, and pin the result. Raises PushError."""
    if kind not in ("model", "dataset"):
        raise PushError(f"kind must be model or dataset, not {kind!r}", 2)
    folder = Path(local_dir).resolve()
    if not folder.is_dir():
        raise PushError(f"{folder} is not a directory", 1)
    if kind == "model" and private:
        raise PushError("models must be public and ungated (judging rejects private/gated repos)", 1)

    report = check_model_folder(folder) if kind == "model" else check_dataset_folder(folder)
    allowed = set(allow)
    for warning in report.warnings:
        print(f"warning: {warning}", flush=True)
    for check, msg in report.errors:
        if check in allowed:
            print(f"WARNING (allowed {check}): {msg}", flush=True)
    blocking = [msg for check, msg in report.errors if check not in allowed]
    if blocking:
        raise PushError("refusing to upload:\n  - " + "\n  - ".join(blocking), 1)

    repo_id = resolve_repo_id(repo_name)
    token = get_token()
    from huggingface_hub import HfApi
    api = HfApi()
    check_write_access(api, token, repo_id.split("/")[0])

    message = message or f"{kind} upload from {folder.name}"
    try:
        ensure_repo(api, repo_id, kind, private, token)
        large = kind == "dataset" and (report.total_bytes > LARGE_DATASET_BYTES or len(report.files) > LARGE_DATASET_FILES)
        if large and hasattr(api, "upload_large_folder"):
            if delete_patterns:
                raise PushError("delete_patterns are not supported by upload_large_folder", 2)
            api.upload_large_folder(repo_id=repo_id, folder_path=str(folder), repo_type=kind,
                                    ignore_patterns=list(IGNORE_PATTERNS), private=private)
            sha = api.repo_info(repo_id, repo_type=kind, token=token).sha
        else:
            info = api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type=kind,
                                     commit_message=message, ignore_patterns=list(IGNORE_PATTERNS), delete_patterns=list(delete_patterns), token=token)
            sha = info.oid
    except PushError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any hub error as one clear message
        status = getattr(getattr(exc, "response", None), "status_code", None)
        hint = " (token lacks write access to the org?)" if status in (401, 403) else ""
        raise PushError(f"upload to {repo_id} failed: {type(exc).__name__}: {exc}{hint}", 3) from exc

    prefix = "" if kind == "model" else "datasets/"
    url = f"https://huggingface.co/{prefix}{repo_id}/tree/{sha}"
    result = PushResult(kind, repo_id, sha, url, len(report.files), report.total_bytes)
    print(f"PUSHED {kind} {repo_id}\n  revision: {sha}\n  url:      {url}\n"
          f"  files:    {result.files} ({result.total_bytes / 1024**2:.1f} MiB)", flush=True)
    if board:
        record_on_board(result, what or message)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish a model or dataset folder to the team HF org.")
    parser.add_argument("kind", choices=("model", "dataset"))
    parser.add_argument("local_dir")
    parser.add_argument("repo_name", help=f"bare repo name; created as {HF_ORG}/<repo_name>")
    parser.add_argument("--message", help="HF commit message")
    parser.add_argument("--what", help="one-line description for BOARD.md (default: the message)")
    parser.add_argument("--private", action="store_true", help="datasets only")
    parser.add_argument("--no-board", action="store_true", help="do not pin on BOARD.md")
    parser.add_argument("--allow", action="append", default=[], choices=CHECKS,
                        help="downgrade one model check to a warning (last resort; say why on BOARD)")
    args = parser.parse_args(argv)
    try:
        push(args.kind, args.local_dir, args.repo_name, message=args.message, private=args.private,
             what=args.what, board=not args.no_board, allow=args.allow)
    except PushError as exc:
        print(f"hf_push: {exc}", file=sys.stderr, flush=True)
        return exc.code
    return 0


if __name__ == "__main__":
    sys.exit(main())

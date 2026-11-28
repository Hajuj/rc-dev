"""Every import in the repo resolves in the judged image, or is guarded by `except ImportError`.

The submission check scans every .py file outside the tests (it flagged `modal` in tools/, never `pytest`
in tests/) and warns on unguarded imports of modules that are neither in the image nor in the repo (KSI-019).
Needs the pack's lock file; skips without it.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "pack" / "runtime" / "locks" / "requirements.amd64.txt"
# Distribution name -> import name, where they differ.
IMPORT_ALIASES = {
    "opencv-contrib-python-headless": "cv2", "pillow": "PIL", "scikit-learn": "sklearn", "pyyaml": "yaml",
    "huggingface-hub": "huggingface_hub", "opencv-python": "cv2", "protobuf": "google", "attrs": "attr",
    "python-dateutil": "dateutil", "beautifulsoup4": "bs4", "scikit-image": "skimage", "pytorch-lightning": "lightning",
}


def image_modules() -> set[str]:
    names: set[str] = set()
    for line in LOCK.read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==", line)
        if match:
            dist = match.group(1).lower()
            names.add(IMPORT_ALIASES.get(dist, dist.replace("-", "_").replace(".", "_")))
    return names


def repo_python_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, text=True, capture_output=True, check=True).stdout
    return [ROOT / line for line in out.splitlines() if line and not line.startswith("tests/")]


def guarded(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """True when the import sits in a `try` whose handlers catch ImportError (or a superclass)."""
    while node in parents:
        parent = parents[node]
        if isinstance(parent, ast.Try) and node in parent.body:
            for handler in parent.handlers:
                names = [handler.type] if not isinstance(handler.type, ast.Tuple) else list(handler.type.elts)
                if handler.type is None or any(isinstance(n, ast.Name) and n.id in
                                               ("ImportError", "ModuleNotFoundError", "Exception") for n in names):
                    return True
        node = parent
    return False


def unresolved_imports(path: Path, allowed: set[str]) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots = [node.module.split(".")[0]]
        else:
            continue
        for root in roots:
            if root not in allowed and not guarded(node, parents):
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno}: {root}")
    return bad


@pytest.mark.skipif(not LOCK.is_file(), reason="pack/ not unzipped (needs runtime/locks/requirements.amd64.txt)")
def test_every_import_resolves_in_the_judged_image() -> None:
    files = repo_python_files()
    local = {p.stem for p in files} | {p.relative_to(ROOT).parts[0] for p in files}
    allowed = set(sys.stdlib_module_names) | image_modules() | local
    bad = [line for f in files for line in unresolved_imports(f, allowed)]
    assert not bad, "unguarded imports not in the judged image (guard with try/except ImportError):\n" + "\n".join(bad)

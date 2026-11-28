"""The arena's ee_probe loads the candidate's own policy package, not the evaluator's (B41 gate, Devin 19:01)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from tools.eval.ee_probe import TREE_PACKAGES, use_tree


def _tree_modules() -> dict[str, object]:
    return {name: mod for name, mod in sys.modules.items() if name.split(".")[0] in TREE_PACKAGES}


def test_candidate_only_module_resolves_after_evaluator_policy_import(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    importlib.import_module("policy.common.config")  # what tools.hf_pull does before the probe loads the candidate
    saved = _tree_modules()
    (tmp_path / "policy" / "learned").mkdir(parents=True)
    (tmp_path / "policy" / "__init__.py").write_text("")
    (tmp_path / "policy" / "learned" / "__init__.py").write_text("")
    (tmp_path / "policy" / "learned" / "candidate_only.py").write_text("ORIGIN = 'candidate'\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        use_tree(tmp_path)
        assert importlib.import_module("policy.learned.candidate_only").ORIGIN == "candidate"
        assert Path(importlib.import_module("policy").__file__).parent == tmp_path / "policy"
    finally:
        for name in _tree_modules():
            del sys.modules[name]
        sys.modules.update(saved)

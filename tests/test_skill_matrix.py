import importlib
import json

import pytest

from tools.eval.packs import REPO_ROOT
from tools.tasks_extra.skill_matrix import (
    generate, legal_placements, load_matrix_identity, matrix_identity, normalized, public_phrasings,
)
from tools.tasks_extra.skill_matrix_report import grouped_cells, metrics, render, result_index

PACK = REPO_ROOT / "pack"


@pytest.fixture
def engine(monkeypatch):
    stamp = PACK / "PUBLISHED_FROM"
    if not stamp.exists() or not stamp.read_text().startswith("a4979fcf"):
        pytest.skip("requires the a4979fcf pack")
    monkeypatch.syspath_prepend(str(PACK / "engine"))
    return importlib.import_module("rc_engine.tasks.tabletop")


def test_skill_matrix_loads_covers_legal_cells_and_is_reproducible(tmp_path, engine):
    out = tmp_path / "pack"
    manifest = generate(PACK, out)
    again = tmp_path / "again"
    assert generate(PACK, again) == manifest
    assert load_matrix_identity(out) == manifest["matrix_identity"]
    other = generate(PACK, tmp_path / "other", manifest["seed"] + 1)
    assert other["tasks"].keys() == manifest["tasks"].keys()
    assert other["matrix_identity"] != manifest["matrix_identity"]
    with pytest.raises(ValueError, match="result matrix identity"):
        result_index(manifest, {"matrix_identity": other["matrix_identity"]}, 31, "eval")
    assert len(manifest["tasks"]) >= 100
    assert {"upside_down", "nut_on_bolt"} <= manifest["unsupported"].keys()

    load_packs = importlib.import_module("rc_engine.packs").load_packs
    catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    assert set(load_packs(out, catalog)) == manifest["tasks"].keys()
    cells = [entry for group in manifest["tasks"].values() for entry in group]
    key = lambda cell: (cell["part"], cell["start"], cell["seat"], cell["support"], cell["bore"])
    assert {key(cell) for cell in cells} == {
        (move.part, move.start, move.seat, move.support, move.bore) for move in legal_placements(engine)
    }
    assert {cell["part"] for cell in cells} == engine.KIT.keys()
    assert {cell["start"] for cell in cells} == {"lying", "standing", "on_edge"}
    assert {cell["n_steps"] for cell in cells} == {1, 2, 3}
    assert {"tray", "washer_on_bolt", "bolt_through_washer"} <= {cell["seat"] for cell in cells}

    forbidden = public_phrasings(PACK / "engine" / "rc_engine" / "assets")
    assert len(forbidden) > 2
    for path in out.glob("*.json"):
        assert path.read_bytes() == (again / path.name).read_bytes()
        doc = json.loads(path.read_text())
        assert doc["visibility"] == "public"  # served by the practice engine, not a real hidden task
        assert len(doc["instructions"]) >= 2
        assert not {normalized(text) for text in doc["instructions"]} & forbidden
        assert {c["n_steps"] for c in manifest["tasks"][doc["task_id"]]} == {len(doc["goals"])}
    changed = next(again.glob("*.json"))
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="task files do not match"):
        load_matrix_identity(again)


def test_public_phrasings_include_conditional_variants(tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "public.json").write_text(json.dumps({
        "variants": [{"instructions": ["Put the bolt in.", {"text": "Seat the nearer bolt!", "when": ["nearest:b:tray"]}]}]
    }))
    assert public_phrasings(tmp_path) == {"put the bolt in", "seat the nearer bolt"}


def test_matrix_metrics_keep_missing_distinct_and_do_not_duplicate_combos():
    base = {"kind": "bolt", "size": "m24x70", "start": "lying",
            "seat": "bore_m24", "support": "", "bore": "", "n_steps": 2}
    manifest = {"seed": 1, "pack": "a4979fcf42", "tasks": {
        "combo": [base, {**base, "kind": "nut", "seat": "hex_m24"}],
        "lost": [base],
    }}
    manifest["matrix_identity"] = matrix_identity(manifest)
    result = {"matrix_identity": manifest["matrix_identity"],
              "meta": {"pack": "a4979fcf"}, "config": {"profile": "eval", "seeds": [31], "tasks": ["combo", "lost"]},
              "episodes": [{"task": "combo", "seed": 31, "success": False, "score": 7.5}]}
    episodes = result_index(manifest, result, 31, "eval")
    assert sorted(map(len, grouped_cells(manifest).values())) == [1, 2]
    assert metrics(set(manifest["tasks"]), episodes) == (0, 1, 2, 7.5, 7.5)
    result["episodes"] *= 2
    with pytest.raises(ValueError, match="duplicate episode"):
        result_index(manifest, result, 31, "eval")


def test_subset_report_only_counts_scheduled_tasks():
    base = {"kind": "bolt", "size": "m24x70", "start": "lying",
            "seat": "bore_m24", "support": "", "bore": "", "n_steps": 1}
    manifest = {"pack": "a4979fcf42", "seed": 1, "unsupported": {}, "tasks": {
        "scored": [base], "lost": [base], "unscheduled_same_cell": [base],
        "unscheduled_other_cell": [{**base, "seat": "tray_standing"}],
    }}
    manifest["matrix_identity"] = matrix_identity(manifest)
    result = {"matrix_identity": manifest["matrix_identity"],
              "meta": {"pack": "a4979fcf", "commit": "code", "weights": "weights"},
              "config": {"profile": "eval", "seeds": [31], "tasks": ["scored", "lost"]},
              "episodes": [{"task": "scored", "seed": 31, "success": False, "score": 7.5}]}
    report = render(manifest, {"B41": result}, 31, "eval")
    assert "| B41 | code | weights | — | 0/1 (of 2); 7.50; 7.50 |" in report
    assert "| bolt | m24x70 | lying | bore_m24 | — | — | 1 | 0/1 (of 2); 7.50; 7.50 |" in report
    assert "| bolt | m24x70 | lying | tray_standing | — | — | 1 | not run |" in report
    assert "| 2 | Standing tray | B41 | not run |" in report
    result["episodes"][0]["task"] = "unscheduled_same_cell"
    with pytest.raises(ValueError, match="unexpected or duplicate episode"):
        result_index(manifest, result, 31, "eval")


def test_legacy_matrix_identity_requires_explicit_matching_seed():
    manifest = {"pack": "a4979fcf42", "seed": 62001, "unsupported": {}, "tasks": {}}
    manifest["matrix_identity"] = matrix_identity(manifest)
    result = {"meta": {"pack": "a4979fcf", "commit": "code", "weights": "weights"},
              "config": {"profile": "eval", "seeds": [31], "tasks": []}, "episodes": []}
    with pytest.raises(ValueError, match="missing matrix identity"):
        result_index(manifest, result, 31, "eval")
    with pytest.raises(ValueError, match="legacy generator seed does not match"):
        result_index(manifest, result, 31, "eval", legacy_identity=62002)
    report = render(manifest, {"old": result}, 31, "eval", legacy_identity=62001)
    assert "**Unverified legacy matrix identity:** old; generator seed 62001 asserted" in report
    result["matrix_identity"] = {**manifest["matrix_identity"], "manifest_sha256": "different"}
    with pytest.raises(ValueError, match="result matrix identity does not match"):
        result_index(manifest, result, 31, "eval", legacy_identity=62001)

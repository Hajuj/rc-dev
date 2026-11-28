import importlib
import json
import sys
from types import SimpleNamespace

import pytest

from tools.eval.packs import REPO_ROOT
from tools.eval import scene_trace
from tools.eval.scene_trace import trace_state
from tools.tasks_extra.skill_matrix import (
    FROZEN_IDENTITY, LEANING_IDENTITY, generate, legal_placements, load_matrix_identity, matrix_identity, normalized, public_phrasings,
)
from tools.tasks_extra.skill_matrix_report import grouped_cells, metrics, render, render_pair, result_index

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
    assert any(c["part"] == "bolt_m24x70" and c["seat"] == "bore_m30" for c in cells)
    assert any(c["part"] == "nut_m24" and c["seat"] == "hex_m36" for c in cells)
    assert {"plain", "ordered", "decoy", "ordered+decoy"} <= {cell["modifier"] for cell in cells}

    forbidden = public_phrasings(PACK / "engine" / "rc_engine" / "assets")
    assert len(forbidden) > 2
    for path in out.glob("*.json"):
        assert path.read_bytes() == (again / path.name).read_bytes()
        doc = json.loads(path.read_text())
        assert doc["visibility"] == "public"  # served by the practice engine, not a real hidden task
        assert len(doc["instructions"]) >= 2
        assert not {normalized(text) for text in doc["instructions"]} & forbidden
        assert {c["n_steps"] for c in manifest["tasks"][doc["task_id"]]} == {len(doc["goals"])}
        modifier = manifest["tasks"][doc["task_id"]][0]["modifier"]
        assert ("decoy" in modifier) == bool(doc.get("decoys"))
        assert ("ordered" in modifier) == doc["ordered"]
    changed = next(again.glob("*.json"))
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="task files do not match"):
        load_matrix_identity(again)


def test_leaning_set_is_separate_and_covers_every_leaning_placement(tmp_path, engine):
    out = tmp_path / "leaning"
    manifest = generate(PACK, out, seed_set="leaning")
    assert manifest["matrix_identity"] == load_matrix_identity(out) == LEANING_IDENTITY != FROZEN_IDENTITY
    legal = legal_placements(engine, {"leaning"})
    assert len(legal) == 14 and len(manifest["tasks"]) == 28
    cells = [cell for group in manifest["tasks"].values() for cell in group]
    assert {cell["start"] for cell in cells} == {"leaning"}
    assert {(c["part"], c["seat"], c["support"], c["bore"]) for c in cells} == {
        (m.part, m.seat, m.support, m.bore) for m in legal}
    assert "leaning" not in {move.start for move in legal_placements(engine)}  # the frozen set is unchanged
    for path in out.glob("*.json"):
        doc = json.loads(path.read_text())
        assert [p["spawn"]["pose"] for p in doc["parts"]].count("leaning") == 1
        assert all(bool(doc.get("decoys")) == (" Leave " in text) for text in doc["instructions"])
        assert not any("followed by leave" in text or "then leave" in text for text in doc["instructions"])
    with pytest.raises(ValueError, match="cannot be changed"):
        generate(PACK, tmp_path / "bad", seed=1, seed_set="leaning")
    with pytest.raises(ValueError, match="reserved"):
        generate(PACK, tmp_path / "bad", seed=LEANING_IDENTITY["generator_seed"])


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


def test_frozen_matrix_hash(tmp_path, engine):
    out = tmp_path / "frozen"
    manifest = generate(PACK, out, seed_set="frozen")
    assert manifest["seed_set"] == "frozen"
    assert len(manifest["tasks"]) == 182
    assert load_matrix_identity(out) == FROZEN_IDENTITY == {
        "generator_seed": 82001,
        "manifest_sha256": "4ba5f2346a93b6d91600047d17412be89617f6990b9625e15a109e702df0f050",
    }
    with pytest.raises(ValueError, match="cannot be changed"):
        generate(PACK, tmp_path / "bad", seed=72001, seed_set="frozen")
    with pytest.raises(ValueError, match="reserved"):
        generate(PACK, tmp_path / "bad", seed=82001)


def test_paired_skill_matrix_delta_excludes_missing_episodes():
    cell = {"kind": "bolt", "size": "m24x70", "start": "lying", "seat": "bore_m30",
            "support": "", "bore": "", "n_steps": 1, "modifier": "decoy"}
    manifest = {"pack": "a4979fcf42", "seed": 62001, "seed_set": "dev",
                "tasks": {"returned": [cell], "missing": [cell]}}
    manifest["matrix_identity"] = matrix_identity(manifest)
    common = {"matrix_identity": manifest["matrix_identity"],
              "meta": {"pack": "a4979fcf", "commit": "code", "weights": "weights"},
              "config": {"profile": "eval", "seeds": [31], "tasks": ["returned", "missing"]}}
    camera = {**common, "evaluation_mode": "camera", "episodes": [
        {"task": "returned", "seed": 31, "success": False, "score": 3.0}]}
    oracle = {**common, "evaluation_mode": "privileged", "episodes": [
        {"task": "returned", "seed": 31, "success": True, "score": 90.0},
        {"task": "missing", "seed": 31, "success": True, "score": 70.0}]}
    report = render_pair(manifest, camera, oracle, 31, "eval")
    assert "| 0/1 (of 2); 3.00; 3.00 | 2/2 (of 2); —; 80.00 | +100.0 pp; +87.00 (1) |" in report
    assert "| modifier | Camera | Privileged |" in report
    with pytest.raises(ValueError, match="one camera result"):
        render_pair(manifest, oracle, camera, 31, "eval")
    with pytest.raises(ValueError, match="camera rankings require camera-only results"):
        render(manifest, {"Oracle": oracle}, 31, "eval")
    for change in ({"max_steps": 10}, {"room": "real_cell"}, {"act_budget_s": 90}, {"tasks": ["returned"]}):
        different = {**oracle, "config": {**oracle["config"], **change}}
        with pytest.raises(ValueError, match="identical rollout settings"):
            render_pair(manifest, camera, different, 31, "eval")


def test_scene_trace_records_phase_and_task_binding():
    phase = SimpleNamespace(value="pregrasp")
    state = SimpleNamespace(placement_index=1, phase=phase, retries=0, bore_retries=0, topples=0, notes=[])
    placement = SimpleNamespace(part_track_id="track1", seat="tray", on="", pose="standing")
    part = SimpleNamespace(track_id="track1", part_id="bolt", start_state=SimpleNamespace(value="lying"))
    episode = SimpleNamespace(controller=SimpleNamespace(state=state), stage="run", look_purpose="part",
                              spec=SimpleNamespace(ordered=True, placements=[placement]),
                              scene=SimpleNamespace(parts=[part]))
    event = trace_state(episode)
    assert (event["placement"], event["phase"], event["look"], event["ordered"]) == (1, "pregrasp", "part", True)
    assert event["program"] == [{"part": "track1", "seat": "tray", "on": "", "pose": "standing"}]
    assert event["scene"] == {"track1": {"kit": "bolt", "start": "lying"}}


def test_scene_trace_failure_preserves_action(monkeypatch):
    action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}

    class Policy:
        episode = object()

        def act(self, obs):
            return action

    monkeypatch.setitem(sys.modules, "policy.learned.scene_policy", SimpleNamespace(ScenePolicy=Policy))
    assert scene_trace.TracedScenePolicy().act({"step": 1}) is action

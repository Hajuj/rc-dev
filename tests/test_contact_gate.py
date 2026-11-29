"""Contact-load probe and gate (tools/eval/contact_probe.py, contact_gate.py): synthetic contacts, a tiny MuJoCo
scene and a stand-in engine. No pack engine, no Modal."""
from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from tools.eval import contact_gate as gate
from tools.eval import contact_probe as probe
from tools.eval.contact_probe import Contact, GeomInfo, Role

# Geom table of a synthetic scene: ids are the list positions.
GEOMS = [
    GeomInfo("gripper/left_pad1", "gripper/left_follower"),              # 0
    GeomInfo("gripper/right_pad1", "gripper/right_follower"),            # 1
    GeomInfo("", "gripper/left_follower", mesh="follower"),              # 2: finger link collision mesh
    GeomInfo("bolt_a_hit_0", "bolt_a", mesh="hexhead_bolt_a"),           # 3: bolt head
    GeomInfo("bolt_a_hit_1", "bolt_a"),                                  # 4: bolt shank
    GeomInfo("table", "world"),                                          # 5
    GeomInfo("fixture_block", "fixture"),                                # 6
    GeomInfo("wrist_3_collision", "wrist_3_link"),                       # 7
]
ROLES = [probe.geom_role(info, frozenset({"bolt_a"})) for info in GEOMS]
LIMITS = {probe.PAD_HEAD_FORCE: 50.0, probe.FINGER_TABLE_FORCE: 50.0, probe.FINGER_TABLE_PENETRATION: 1.0,
          probe.PAD_PART_FORCE: None, probe.FINGER_PART_FORCE: None}


def peaks(**values: float) -> dict[str, float]:
    return {**dict.fromkeys(probe.CONTACT_KEYS, 0.0), **values}


def test_roles_from_engine_names() -> None:
    assert ROLES == [Role.PAD, Role.PAD, Role.FINGER, Role.BOLT_HEAD, Role.PART, Role.TABLE, Role.OTHER, Role.OTHER]
    assert probe.pair_key(Role.BOLT_HEAD, Role.PAD) == probe.PAD_HEAD_FORCE  # either order
    assert probe.pair_key(Role.FINGER, Role.TABLE) == probe.pair_key(Role.TABLE, Role.PAD) == probe.FINGER_TABLE_FORCE
    assert probe.pair_key(Role.PAD, Role.OTHER) is None and probe.pair_key(Role.PART, Role.TABLE) is None
    assert probe.pair_key(Role.FINGER, Role.BOLT_HEAD) == probe.PAD_HEAD_FORCE  # a finger link on the head counts
    assert probe.pair_key(Role.FINGER, Role.PART) == probe.FINGER_PART_FORCE  # a finger link pressing on a part


def test_squeeze_on_the_head_is_seen_although_it_cancels_in_the_tcp_sum() -> None:
    # The audit's M16 case: both pads on the head, 88 N each, opposite directions: net force on the gripper = 0.
    contacts = [Contact(0, 3, (88.0, 0.0, 0.0), -0.0002), Contact(3, 1, (88.0, 0.0, 0.0), -0.0002)]
    loads = probe.sample_loads(contacts, ROLES)
    assert loads[probe.PAD_HEAD_FORCE] == pytest.approx(88.0)
    assert loads[probe.PAD_PART_FORCE] == loads[probe.FINGER_TABLE_FORCE] == loads[probe.FINGER_TABLE_PENETRATION] == 0


def test_one_pair_sums_its_contact_points_and_pairs_do_not_add_up() -> None:
    contacts = [Contact(0, 4, (10.0, 0.0, 0.0), 0.0), Contact(0, 4, (10.0, 0.0, 0.0), 0.0),  # two points, one pair
                Contact(1, 4, (-15.0, 0.0, 0.0), 0.0),
                Contact(2, 4, (0.0, 0.0, -62.0), -0.0004),  # a finger link pressing down on the shank
                Contact(0, 6, (300.0, 0.0, 0.0), -0.01), Contact(7, 5, (300.0, 0.0, 0.0), -0.01)]  # not our pairs
    loads = probe.sample_loads(contacts, ROLES)
    assert loads[probe.PAD_PART_FORCE] == pytest.approx(20.0)
    assert loads[probe.FINGER_PART_FORCE] == pytest.approx(62.0)
    assert loads[probe.PAD_HEAD_FORCE] == loads[probe.FINGER_TABLE_FORCE] == loads[probe.FINGER_TABLE_PENETRATION] == 0


def test_fingertip_in_the_table_gives_force_and_depth() -> None:
    # The audit's tilted grasp: a fingertip 4.2 mm into the table at 144 N; the pad also touches, more lightly.
    contacts = [Contact(5, 2, (0.0, 0.0, 100.0), -0.0042), Contact(2, 5, (0.0, 0.0, -44.0), -0.0030),  # one pair,
                Contact(0, 5, (0.0, 0.0, -30.0), -0.0011)]                                 # listed in both orders
    loads = probe.sample_loads(contacts, ROLES)
    assert loads[probe.FINGER_TABLE_FORCE] == pytest.approx(144.0)
    assert loads[probe.FINGER_TABLE_PENETRATION] == pytest.approx(4.2)
    assert probe.sample_loads([Contact(5, 2, (0.0, 0.0, 0.0), 0.0005)], ROLES)[probe.FINGER_TABLE_PENETRATION] == 0


def test_accumulator_uses_control_step_means_like_the_engine() -> None:
    acc = probe.ContactAccumulator()
    for force in [500.0] + [0.0] * 9:  # one substep impulse in a 10-substep control step
        acc.add(peaks(pad_head_force_n=force))
    assert acc.end_control_step()[probe.PAD_HEAD_FORCE] == pytest.approx(50.0)
    for _ in range(10):  # a sustained 88 N squeeze
        acc.add(peaks(pad_head_force_n=88.0, finger_table_penetration_mm=0.4))
    acc.end_control_step()
    for _ in range(10):
        acc.add(peaks(pad_head_force_n=20.0))
    acc.end_control_step()
    assert acc.peaks[probe.PAD_HEAD_FORCE] == pytest.approx(88.0)  # the peak stays
    assert acc.peaks[probe.FINGER_TABLE_PENETRATION] == pytest.approx(0.4)
    before = dict(acc.peaks)
    acc.end_control_step()  # no samples: nothing changes
    assert acc.peaks == before
    acc.reset()
    assert acc.peaks == dict.fromkeys(probe.CONTACT_KEYS, 0.0)


def test_default_limits_are_the_audit_pass_bar() -> None:
    limits = gate.load_limits()
    assert limits == {probe.PAD_HEAD_FORCE: 50.0, probe.PAD_PART_FORCE: None, probe.FINGER_PART_FORCE: None,
                      probe.FINGER_TABLE_FORCE: 50.0, probe.FINGER_TABLE_PENETRATION: 1.0}


def test_limits_come_from_config(tmp_path, monkeypatch) -> None:
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"pad_head_force_n": 30, "_note": "tighter"}))
    assert gate.load_limits(path)[probe.PAD_HEAD_FORCE] == 30.0
    assert gate.load_limits(path)[probe.FINGER_TABLE_FORCE] is None  # left out = report only
    monkeypatch.setenv(gate.LIMITS_ENV, str(path))
    row = {"task": "t", "seed": 0, "contact_peaks": peaks(pad_head_force_n=40.0)}
    assert gate.contact_check([row])["status"] == "FAIL"  # 40 N passes the default 50 N, not this file's 30 N
    for bad in ({"pad_head_force": 50}, {"pad_head_force_n": -1}, {"pad_head_force_n": "50"}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            gate.load_limits(path)


@pytest.mark.parametrize(("measured", "over"), [
    (peaks(pad_head_force_n=88.0), {probe.PAD_HEAD_FORCE}),                       # pads on the M16 head
    (peaks(pad_head_force_n=69.0), {probe.PAD_HEAD_FORCE}),                       # standing bolt held by its head
    (peaks(finger_table_force_n=84.0, finger_table_penetration_mm=0.3), {probe.FINGER_TABLE_FORCE}),
    (peaks(finger_table_force_n=12.0, finger_table_penetration_mm=3.4), {probe.FINGER_TABLE_PENETRATION}),
    (peaks(finger_table_force_n=144.0, finger_table_penetration_mm=4.7),
     {probe.FINGER_TABLE_FORCE, probe.FINGER_TABLE_PENETRATION}),
    (peaks(pad_head_force_n=50.0, finger_table_force_n=50.0, finger_table_penetration_mm=1.0), set()),  # at the bar
    (peaks(pad_part_force_n=400.0, finger_part_force_n=400.0), set()),            # report only
])
def test_violations_catch_the_audit_loads(measured: dict[str, float], over: set[str]) -> None:
    assert set(gate.violations(measured, LIMITS)) == over


def test_gate_check_fail_pass_skip_and_warn() -> None:
    bad = {"task": "bolt_to_tray", "seed": 3, "contact_peaks": peaks(pad_head_force_n=88.0)}
    good = {"task": "bolt_to_tray", "seed": 4, "contact_peaks": peaks(pad_head_force_n=31.0, pad_part_force_n=60.0)}
    unmeasured = {"task": "bolt_to_tray", "seed": 5, "contact_peaks": None, "safety_peaks": {"tcp_force_n": 20.0}}

    failed = gate.contact_check([bad, good, unmeasured], LIMITS, mode="enforce")
    assert (failed["status"], failed["over"], failed["measured"], failed["reps"]) == ("FAIL", 1, 2, 3)
    assert failed["examples"] == [{"rep": "bolt_to_tray/3", probe.PAD_HEAD_FORCE: 88.0}]
    assert "1 of 2 reps over" in failed["detail"] and "1 reps not measured" in failed["detail"]
    assert failed["worst"][probe.PAD_HEAD_FORCE] == {"value": 88.0, "rep": "bolt_to_tray/3"}

    assert gate.contact_check([good], LIMITS, mode="enforce")["status"] == "PASS"
    skipped = gate.contact_check([unmeasured], LIMITS, mode="enforce")  # no data is never a pass
    assert skipped["status"] == "SKIP" and "RC_CONTACT_PROBE=1" in skipped["detail"]
    warned = gate.contact_check([bad], LIMITS, mode="warn")
    assert warned["status"] == "PASS" and warned["detail"].startswith("WARN") and warned["over"] == 1
    with pytest.raises(ValueError):
        gate.contact_check([bad], LIMITS, mode="off")


def test_arena_rows_and_gate_check(monkeypatch) -> None:
    from tools.eval import arena

    row = {"task": "bolt_to_tray", "seed": 0, "success": True, "score": 80.0, "steps": 400, "quality": 0.9,
           "safety_peaks": {"tcp_force_n": 40.0}, "contact_peaks": peaks(finger_table_force_n=144.0)}
    compact = arena.compact(row, "public")
    assert compact["contact"][probe.FINGER_TABLE_FORCE] == 144.0 and compact["peaks"] == {"tcp_force_n": 40.0}
    assert "contact" not in arena.compact({**row, "contact_peaks": None}, "public")  # old runs keep their shape
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.LIMITS_ENV, raising=False)
    assert arena._contact_check({"episodes": [compact]})["status"] == "FAIL"
    assert arena._contact_check({"episodes": [arena.compact({**row, "contact_peaks": None}, "public")]})[
        "status"] == "SKIP"


def test_cli_exit_codes_and_report(tmp_path, capsys) -> None:
    bad = tmp_path / "bad" / "episodes.json"
    bad.parent.mkdir()
    bad.write_text(json.dumps({"episodes": [
        {"task": "bolt_and_nut_to_fixture", "seed": 1, "contact_peaks": peaks(finger_table_penetration_mm=4.7)}]}))
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"episodes": [{"task": "t", "seed": 0, "contact_peaks": peaks()}]}))
    none = tmp_path / "none.json"
    none.write_text(json.dumps({"episodes": [{"task": "t", "seed": 0}]}))
    assert gate.main([str(good)]) == 0
    assert gate.main([str(none)]) == 2
    assert gate.main([str(bad.parent), str(good)]) == 1  # a run directory works; the worst code wins
    out = capsys.readouterr().out
    assert "CONTACT GATE FAIL" in out and "| bolt_and_nut_to_fixture/1 |" in out and "4.70" in out


def test_run_eval_keeps_probe_keys_per_episode() -> None:
    from tools.eval.run_eval import record_contact_peaks

    replies = iter([
        {"info": {"safety_peaks": {"tcp_force_n": 10.0, "pad_head_force_n": 20.0, "finger_table_force_n": 0.0}}},
        {"info": {"safety_peaks": {"tcp_force_n": 12.0, "pad_head_force_n": 88.0, "finger_table_force_n": 0.0}}},
        {"info": {"safety_peaks": {"tcp_force_n": 12.0}}},  # an engine without the probe
        {"info": {}},
    ])
    engine = SimpleNamespace(step=lambda episode_id, *a, **k: next(replies))
    seen = record_contact_peaks(engine)
    for episode in ("ep1", "ep1", "ep2", "ep2"):
        engine.step(episode, {"type": "joint_delta"})
    assert seen == {"ep1": {"pad_head_force_n": 88.0, "finger_table_force_n": 0.0}}
    assert seen.get("ep2") is None


# ---------------------------------------------------------------- MuJoCo: real contact data

SCENE = """
<mujoco>
  <option timestep="0.002"/>
  <default><geom solref="0.004 1"/></default>
  <asset>
    <mesh name="hexhead_bolt_a" vertex="-0.012 -0.012 0  0.012 -0.012 0  0.012 0.012 0  -0.012 0.012 0
                                        -0.012 -0.012 0.01  0.012 -0.012 0.01  0.012 0.012 0.01  -0.012 0.012 0.01"/>
  </asset>
  <worldbody>
    <geom name="table" type="box" size="0.5 0.5 0.02" pos="0 0 -0.02"/>
    <body name="bolt_a">
      <freejoint/>
      <geom name="bolt_a_hit_0" type="mesh" mesh="hexhead_bolt_a" mass="0.1"/>
    </body>
    <body name="gripper/left_follower" pos="0 0 0.0139">
      <joint type="slide" axis="0 0 1" damping="50"/>
      <geom name="gripper/left_pad1" type="box" size="0.01 0.01 0.00375" mass="1"/>
    </body>
    <body name="gripper/right_follower" pos="0.2 0 0.004">
      <joint type="slide" axis="0 0 1" damping="50"/>
      <geom name="gripper/right_follower_collision" type="box" size="0.005 0.005 0.00375" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
PAD_PUSH_N, FINGER_PUSH_N, LINK_WEIGHT_N = 88.0, 100.0, 1.0 * 9.81  # 1 kg links: light ones tunnel through
SUBSTEPS = 10


def _scene():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    data.xfrc_applied[model.body("gripper/left_follower").id, 2] = -PAD_PUSH_N
    data.xfrc_applied[model.body("gripper/right_follower").id, 2] = -FINGER_PUSH_N
    return mujoco, model, data


def test_mujoco_contacts_give_the_pressed_loads() -> None:
    mujoco, model, data = _scene()
    roles = probe.model_roles(model, [model.body("bolt_a").id])
    assert roles[model.geom("gripper/left_pad1").id] is Role.PAD
    assert roles[model.geom("gripper/right_follower_collision").id] is Role.FINGER
    assert roles[model.geom("bolt_a_hit_0").id] is Role.BOLT_HEAD and roles[model.geom("table").id] is Role.TABLE
    for _ in range(1000):
        mujoco.mj_step(model, data)
    loads = probe.sample_loads(probe.read_contacts(model, data, roles), roles)
    assert loads[probe.PAD_HEAD_FORCE] == pytest.approx(PAD_PUSH_N + LINK_WEIGHT_N, rel=0.03)
    assert loads[probe.FINGER_TABLE_FORCE] == pytest.approx(FINGER_PUSH_N + LINK_WEIGHT_N, rel=0.03)
    assert loads[probe.FINGER_TABLE_PENETRATION] > 0.0
    assert loads[probe.PAD_PART_FORCE] == 0.0  # the only part geom here is a head


def test_install_publishes_peaks_through_safety_peaks_and_resets_per_rep() -> None:
    mujoco, model, data = _scene()

    class SafetyMeter:  # the engine's interface: built once per env, measure() once per live substep
        def __init__(self, model, part_bodies):
            self.model = model

        def measure(self, data):
            return 0.0, 0.0, 0.0

    class TabletopEnv:
        def __init__(self):
            self._safety = SafetyMeter(model, {"bolt_a": model.body("bolt_a").id})
            self.safety_peaks = {"tcp_force_n": 0.0}

        def reset(self, seed, options=None):
            self.safety_peaks = {"tcp_force_n": 0.0}
            self.step(None)  # the engine settles the scene during reset
            return "obs"

        def step(self, action):
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model, data)
                self._safety.measure(data)
            return SimpleNamespace(limits={"safety_peaks": dict(self.safety_peaks)}, done=False)

    arm_limits, tabletop = SimpleNamespace(SafetyMeter=SafetyMeter), SimpleNamespace(TabletopEnv=TabletopEnv)
    probe.install(arm_limits, tabletop)
    env = TabletopEnv()
    assert "options" in inspect.signature(env.reset).parameters
    for _ in range(100):
        result = env.step(None)
    published = result.limits["safety_peaks"]
    assert published["tcp_force_n"] == 0.0  # the engine's own keys are untouched
    assert published[probe.PAD_HEAD_FORCE] >= 0.97 * PAD_PUSH_N
    assert published[probe.FINGER_TABLE_FORCE] >= 0.97 * FINGER_PUSH_N
    assert gate.contact_check([{"task": "t", "seed": 0, "contact_peaks": published}], LIMITS, "enforce")[
        "status"] == "FAIL"

    data.xfrc_applied[:] = 0.0  # the next rep presses on nothing
    for _ in range(200):
        mujoco.mj_step(model, data)
    assert env.reset(0) == "obs"
    after = env.step(None).limits["safety_peaks"]
    # The last rep's peaks are gone: what is left is each link resting under its own weight.
    assert after[probe.PAD_HEAD_FORCE] == pytest.approx(LINK_WEIGHT_N, rel=0.05)
    assert after[probe.FINGER_TABLE_FORCE] == pytest.approx(LINK_WEIGHT_N, rel=0.05)


def test_a_probe_error_never_breaks_the_engine(capsys) -> None:
    class SafetyMeter:
        def __init__(self, model, part_bodies):
            self.model = model

        def measure(self, data):
            return 1.0, 2.0, 3.0

    class TabletopEnv:
        def __init__(self):
            self._safety = SafetyMeter(object(), {})  # not a MuJoCo model: the probe cannot read it

        def reset(self, seed, options=None):
            return "obs"

        def step(self, action):
            self._safety.measure(object())
            return SimpleNamespace(limits={"safety_peaks": {"tcp_force_n": 1.0}}, done=False)

    probe.install(SimpleNamespace(SafetyMeter=SafetyMeter), SimpleNamespace(TabletopEnv=TabletopEnv))
    env = TabletopEnv()
    assert env.reset(0) == "obs"
    assert env.step(None).limits["safety_peaks"] == {"tcp_force_n": 1.0}  # no probe keys, the step still returns
    assert "[contact_probe] disabled" in capsys.readouterr().err


# ---------------------------------------------------------------- incomplete data, caches and carried verdicts

def test_pass_needs_every_rep_measured_to_its_end() -> None:
    clean = {"task": "t", "seed": 0, "contact_peaks": peaks(pad_head_force_n=10.0)}
    unmeasured = {"task": "t", "seed": 1, "contact_peaks": None}
    dropped = {"task": "t", "seed": 2, "contact_peaks": {**peaks(pad_head_force_n=10.0), probe.PROBE_DROPPED: 1.0}}
    bad_then_dropped = {"task": "t", "seed": 3,
                        "contact_peaks": {**peaks(pad_head_force_n=88.0), probe.PROBE_DROPPED: 1.0}}

    partial = gate.contact_check([clean, unmeasured], LIMITS, "enforce")
    assert partial["status"] == "PENDING" and "1 reps not measured" in partial["detail"]
    lost_probe = gate.contact_check([clean, dropped], LIMITS, "enforce")
    assert lost_probe["status"] == "PENDING" and "lost the probe part-way" in lost_probe["detail"]
    missing_rows = gate.contact_check([clean], LIMITS, "enforce", expected=3)
    assert missing_rows["status"] == "PENDING" and "2 reps never came back" in missing_rows["detail"]
    assert gate.contact_check([clean], LIMITS, "enforce", expected=1)["status"] == "PASS"
    assert gate.contact_check([clean, bad_then_dropped, unmeasured], LIMITS, "enforce")["status"] == "FAIL"
    assert gate.contact_check([clean, unmeasured], LIMITS, "warn")["status"] == "PASS"  # warn never holds the gate
    assert gate.contact_check([unmeasured], LIMITS, "enforce", expected=5)["status"] == "SKIP"  # the probe was off


def test_cli_does_not_hide_a_failure_behind_missing_data(tmp_path) -> None:
    def run(name: str, payload: dict) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        return str(path)

    bad = run("bad.json", {"episodes": [{"task": "t", "seed": 0, "contact_peaks": peaks(pad_head_force_n=88.0)}]})
    none = run("none.json", {"episodes": [{"task": "t", "seed": 0}]})
    short = run("short.json", {"config": {"tasks": ["t"], "seeds": [0, 1]},  # a lost shard: 1 of 2 reps came back
                               "episodes": [{"task": "t", "seed": 0, "contact_peaks": peaks()}]})
    assert gate.main([none, bad]) == gate.main([bad, none]) == 1
    assert gate.main([short]) == 2


def test_run_eval_marks_a_rep_whose_probe_stopped() -> None:
    from tools.eval.run_eval import record_contact_peaks

    replies = iter([
        {"info": {"safety_peaks": {"tcp_force_n": 10.0, **peaks(pad_head_force_n=20.0)}}},
        {"info": {"applied": 0, "deadline_expired": True}},  # no step applied: not a probe failure
        {"info": {"safety_peaks": {"tcp_force_n": 12.0}}},   # the probe switched itself off
    ])
    engine = SimpleNamespace(step=lambda episode_id, *a, **k: next(replies))
    seen = record_contact_peaks(engine)
    engine.step("ep", 0, {})
    engine.step("ep", 1, {})
    assert probe.PROBE_DROPPED not in seen["ep"]
    engine.step("ep", 2, {})
    assert seen["ep"][probe.PROBE_DROPPED] == 1.0 and seen["ep"][probe.PAD_HEAD_FORCE] == 20.0
    assert gate.contact_check([{"task": "t", "seed": 0, "contact_peaks": seen["ep"]}], LIMITS, "enforce")[
        "status"] == "PENDING"


def test_cached_runs_must_cover_the_engine_switches(monkeypatch) -> None:
    from tools.eval import gate as eval_gate
    from tools.eval.shards import engine_env, engine_env_covers

    assert engine_env() == {}
    assert engine_env_covers(None, {}) and engine_env_covers({}, {"RC_SAFETY_STOP": "measure"})
    assert engine_env_covers({"RC_CONTACT_PROBE": "1"}, {})  # the probe only measures: it serves a plain request
    assert not engine_env_covers(None, {"RC_CONTACT_PROBE": "1"})  # an old run has no contact data
    assert not engine_env_covers({}, {"RC_SAFETY_STOP": "enforce"})
    assert not engine_env_covers({"RC_SAFETY_STOP": "enforce"}, {})
    assert engine_env_covers({"RC_SAFETY_STOP": "enforce", "RC_CONTACT_PROBE": "1"},
                             {"RC_SAFETY_STOP": "enforce", "RC_CONTACT_PROBE": "1"})

    arm = eval_gate.Arm("candidate", "c" * 40, "a67a2c5dee192e70")
    monkeypatch.setattr(eval_gate, "_full_sha", lambda ref: arm.commit)
    plain = {"config": {"tasks": ["t"], "seeds": [0], "profile": "public", "room": None},
             "meta": {"commit": "ccccccc", "weights": "rc-policy-weights@a67a2c5", "pack": "a4979fcf"},
             "episodes": [{"task": "t", "seed": 0}]}
    probed = {**plain, "meta": {**plain["meta"], "engine_env": {"RC_CONTACT_PROBE": "1"}}}
    assert eval_gate.matches(plain, arm, ["t"], [0], "public", "a4979fcf")
    assert eval_gate.matches(probed, arm, ["t"], [0], "public", "a4979fcf")
    monkeypatch.setenv("RC_CONTACT_PROBE", "1")
    assert not eval_gate.matches(plain, arm, ["t"], [0], "public", "a4979fcf")  # would give a SKIP: run it again
    assert eval_gate.matches(probed, arm, ["t"], [0], "public", "a4979fcf")
    monkeypatch.setenv("RC_SAFETY_STOP", "enforce")
    assert not eval_gate.matches(probed, arm, ["t"], [0], "public", "a4979fcf")  # measured, not enforced


def _arena_result(contact: list[dict | None], act_s: float = 1.0, lost: int = 0) -> dict:
    """An arena result as `evaluate` builds it: one public rep per entry of `contact` (None = not measured)."""
    from tools.eval import arena

    rows = [arena.compact({"task": "bolt_to_tray", "seed": i, "success": True, "score": 80.0, "steps": 400,
                           "quality": 0.9, "policy_seconds": act_s, "contact_peaks": c}, "public")
            for i, c in enumerate(contact)]
    return {"episodes": rows, "metrics": arena.summarize(rows), "expected": len(rows) + lost, "complete": True}


def test_a_carried_gate_verdict_only_gets_worse(monkeypatch) -> None:
    from tools.eval import arena

    monkeypatch.setattr(arena, "load_banked", lambda: None)
    stored = {"verdict": "PASS", "failed": [], "pending": [], "at": "Sun 00:10",
              "checks": {"pytest": {"status": "PASS", "detail": ""}, "contact_loads": {"status": "SKIP", "detail": ""}}}
    violating = _arena_result([peaks(pad_head_force_n=88.0)])
    clean = _arena_result([peaks(pad_head_force_n=5.0)])
    plain = _arena_result([None])

    failed = arena.carried_gate(stored, violating)
    assert failed["verdict"] == "FAIL" and failed["failed"] == ["contact_loads"] and failed["at"] == "Sun 00:10"
    assert stored["verdict"] == "PASS"  # the stored dict is not edited in place
    assert arena.carried_gate(stored, clean)["verdict"] == "PASS"
    assert arena.carried_gate(stored, plain)["verdict"] == "PASS"  # no probe before or after: nothing changes
    slow = arena.carried_gate(stored, _arena_result([peaks(pad_head_force_n=5.0)], act_s=arena.ACT_GATE_S + 1.0))
    assert slow["verdict"] == "FAIL" and slow["failed"] == ["act_budget"]  # a new failure shows at once
    assert arena.carried_gate(None, violating) is None

    # A re-evaluation alone never clears a failure: only `arena gate` does.
    assert arena.carried_gate(failed, plain)["verdict"] == "FAIL"  # a re-run without the probe
    kept = arena.carried_gate(failed, clean)  # even measured clean episodes
    assert kept["verdict"] == "FAIL" and kept["failed"] == ["contact_loads"]
    assert "88.0" in kept["checks"]["contact_loads"]["detail"] and "arena gate" in kept["checks"]["contact_loads"]["detail"]
    again = arena.carried_gate(kept, clean)
    assert again["checks"]["contact_loads"]["detail"] == kept["checks"]["contact_loads"]["detail"]  # note added once
    stopped = {"verdict": "FAIL", "failed": ["stops"], "pending": [],
               "checks": {"stops": {"status": "FAIL", "detail": "2 protective stops (banked 0)"}}}
    measure_only = arena.carried_gate(stopped, clean)  # e.g. a re-run that only measured, with no stop to count
    assert measure_only["verdict"] == "FAIL" and measure_only["failed"] == ["stops"]
    legacy = {"verdict": "FAIL", "failed": ["pytest"], "pending": [],
              "checks": {"pytest": {"status": "FAIL", "detail": "1 failed"}}}
    assert arena.carried_gate(legacy, clean)["verdict"] == "FAIL"  # checks that do not depend on episodes are carried


def test_arena_contact_check_counts_reps_that_never_came_back(monkeypatch) -> None:
    from tools.eval import arena

    monkeypatch.setattr(arena, "load_banked", lambda: None)
    full = _arena_result([peaks(), peaks()])
    one_lost = _arena_result([peaks(), peaks()], lost=1)
    assert arena._contact_check(full)["status"] == "PASS"
    assert arena._contact_check(one_lost)["status"] == "PENDING"  # the suite's 5% tolerance is for scoring only
    assert "1 reps never came back" in arena._contact_check(one_lost)["detail"]
    assert arena._contact_check(_arena_result([peaks(pad_head_force_n=88.0)], lost=1))["status"] == "FAIL"
    assert arena._contact_check(_arena_result([None, None], lost=1))["status"] == "SKIP"  # the probe was off
    stored = {"verdict": "PASS", "failed": [], "pending": [], "checks": {}}
    assert arena.carried_gate(stored, one_lost)["verdict"] == "PENDING"

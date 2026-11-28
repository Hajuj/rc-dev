"""Evaluate B15 on contestant-engine wrist images captured after driving the arm to look poses."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import asdict
import importlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, StartState
from policy.controller.motion import joint_move
from policy.episode import TargetTracker
from policy.kinematics import Kinematics, Pose
from policy.perception.camera import camera_from_mujoco, rotation_z
from tools.train.perception.eval_fixture import ROOMS, body_pose, parse_seeds
from tools.train.perception.record_gt import get_render_pose

PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
LOOK_HEIGHT_M = 0.25
# A conservative increment for the 0.6 m/s flange limit during the engine's 5 ms substeps.
STEP_RAD = 0.014
JOINT_TOL_RAD = 0.004
FIXTURE_XY_ERROR_M = 0.005
FIXTURE_YAW_ERROR_DEG = 3.0
PART_XY_ERROR_M = 0.010


def _engine_catalog(task_packs: Path | None):
    tasks = importlib.import_module("rc_engine.tasks")
    catalog = tasks.builtin_catalog()
    extra = []
    if task_packs:
        extra = importlib.import_module("rc_engine.packs").load_packs(task_packs, catalog)
    return catalog, extra


def _clear_path(env, path: list[np.ndarray]) -> bool:
    """Check the eval motion in a separate MuJoCo state, leaving the capture simulation untouched."""
    mj = importlib.import_module("mujoco")
    trial = mj.MjData(env.model)
    trial.qpos[:] = env.data.qpos
    trial.mocap_pos[:], trial.mocap_quat[:] = env.data.mocap_pos, env.data.mocap_quat
    robot = env._robot_geom
    box = getattr(env, "_box", None)
    arm_limits = importlib.import_module("rc_engine.arm_limits")
    for q in path:
        trial.qpos[:6] = q
        mj.mj_kinematics(env.model, trial)
        if box is not None and (arm_limits.joint_violation(q) or arm_limits.plane_violation(box.points(trial))):
            return False
        mj.mj_comPos(env.model, trial)
        mj.mj_collision(env.model, trial)
        contacts = trial.contact
        if np.any(robot[contacts.geom1] ^ robot[contacts.geom2]):
            return False
    return True


def _look_path(env, kin: Kinematics, start: np.ndarray, xy: np.ndarray, height_m: float) -> list[np.ndarray]:
    # Approach from above when the fingers would sweep through the block or another part.
    headings = [None] + [(yaw,) for yaw in np.linspace(-np.pi, np.pi, 8, endpoint=False)]
    for yaws in headings:
        goal = kin.look_pose(xy, height_m, start) if yaws is None else kin.look_pose(xy, height_m, start, yaws=yaws)
        if not goal.ok:
            continue
        direct = joint_move(start, goal.q, STEP_RAD)
        if _clear_path(env, direct):
            return direct
        pose = kin.wrist_camera(goal.q)
        hover = kin.solve_ik(Pose(pose.position + [0, 0, 0.10], pose.rotation), goal.q,
                             frame="wrist_camera", local=True)
        if hover.ok:
            path = joint_move(start, hover.q, STEP_RAD) + joint_move(hover.q, goal.q, STEP_RAD)
            if _clear_path(env, path):
                return path
    return []


def _drive(env, kin: Kinematics, tracker: TargetTracker, xy: np.ndarray, surface_m: float, joint_delta):
    # look_pose takes height above the table. Seating views keep the standoff above the raised block.
    path = _look_path(env, kin, tracker.target, xy, LOOK_HEIGHT_M + surface_m)
    if not path:
        return None, 0, "no clear look path", None
    goal = path[-1]
    clamps = 0
    for q in [*path, *([goal] * 12)]:
        dq = np.clip(q - tracker.target, -STEP_RAD, STEP_RAD)
        tracker.apply(dq)
        step = env.step(joint_delta(tuple(dq), 1.0))
        clamps += sum(step.limits["speed_scaled"].values())
        stop = step.limits.get("protective_stop")
        if stop is not None:
            return None, clamps, "protective stop", stop
    if np.max(np.abs(step.obs.joint_pos - goal)) > JOINT_TOL_RAD:
        return None, clamps, "arm did not settle", None
    return step.obs.joint_pos, clamps, None, None


def _capture(env, kin: Kinematics, q: np.ndarray, schema):
    wrist = next(cam for cam in env.spec.cameras if cam.name == "wrist")
    pose = kin.wrist_camera(q)
    camera = camera_from_mujoco(pose.position, pose.rotation, float(env.model.camera("wrist").fovy[0]))
    sim = env.data.camera("wrist")
    base = env.data.body("base_link").xpos
    if not (np.allclose(camera.position, sim.xpos - base, atol=1e-5)
            and np.allclose(camera.rotation, sim.xmat.reshape(3, 3), atol=1e-5)):
        raise RuntimeError("Wrist FK disagrees with the venue engine")
    rgb = env._grab(env.data, "wrist", (wrist.width, wrist.height))
    jpeg = base64.b64decode(schema._jpeg_b64(rgb, 90))
    gt = get_render_pose({"render_pose": env.render_pose()})
    return camera, jpeg, gt["bodies"]


def _fixture(bodies: dict, base_z: float) -> FixtureEstimate:
    pos, rot = body_pose(bodies, "fixture", base_z)
    return FixtureEstimate(tuple(pos), float(np.arctan2(rot[1, 0], rot[0, 0])))


def _seat_xy(fixture: FixtureEstimate, seat_id: str) -> np.ndarray:
    return np.asarray(fixture.position[:2]) + rotation_z(fixture.yaw)[:2, :2] @ (
        np.asarray(SEATS[seat_id].xy) * 0.001)


def _family(env) -> str:
    return "+".join(sorted({"stack" if g.on else SEATS[g.seat].kind.name.lower() if g.seat in SEATS
                            else g.seat or "other" for g in env.task.goals}))


def _episode(env, kin: Kinematics, task: str, seed: int, profile: str, room: str | None,
             save: Path | None):
    schema = importlib.import_module("rc_engine.schema")
    options = {"profile": profile, **({"room": room} if room else {})}
    env.reset(seed, options)
    initial = get_render_pose({"render_pose": env.render_pose()})
    bodies = initial["bodies"]
    base_z = bodies["base_link"][2]
    fixture = _fixture(bodies, base_z)
    rng = np.random.default_rng(seed)
    offset = rng.uniform(-FIXTURE_XY_ERROR_M, FIXTURE_XY_ERROR_M, 2)
    prior_fixture = FixtureEstimate((*tuple(np.asarray(fixture.position[:2]) + offset), fixture.position[2]),
                                    fixture.yaw + np.deg2rad(rng.uniform(-FIXTURE_YAW_ERROR_DEG,
                                                                        FIXTURE_YAW_ERROR_DEG)))
    targets = [("seat", seat, _seat_xy(prior_fixture, seat), prior_fixture) for seat in SEATS]
    for name, (part_id, _) in initial["parts"].items():
        if part_id not in KIT:
            continue
        position, _ = body_pose(bodies, name, base_z)
        angle = rng.uniform(0, 2 * np.pi)
        xy = position[:2] + PART_XY_ERROR_M * np.array([np.cos(angle), np.sin(angle)])
        prior = PartEstimate(name, part_id, (*tuple(xy), TABLE_Z_M), (1, 0, 0, 0), StartState.UNKNOWN)
        targets.append(("part", name, xy, prior))
    for index, (kind, name, xy, prior) in enumerate(targets):
        if index:
            # Each first look starts from the same untouched scene and the actual arm HOME pose.
            env.reset(seed, options)
        surface_m = FIXTURE_TOP_Z * 0.001 if kind == "seat" else 0.0
        q, clamps, failure, stop = _drive(env, kin, TargetTracker(kin), xy, surface_m, schema.JointDelta)
        row = dict(task=task, seed=seed, profile=profile, room=initial["room"], family=_family(env),
                   kind=kind, name=name, prior=asdict(prior), clamps=clamps, steps=env.step_count, failure=failure)
        if stop is not None:
            row["protective_stop"] = stop
        if q is not None:
            camera, jpeg, captured = _capture(env, kin, q, schema)
            if kind == "seat":
                fixture = _fixture(captured, base_z)
                truth = _seat_xy(fixture, name)
                if SEATS[name].kind == SeatKind.HEX_POCKET:
                    row["hex_yaw_rad"] = fixture.yaw
            else:
                truth = body_pose(captured, name, base_z)[0][:2]
            row.update(xy=truth.tolist(), camera_position=camera.position.tolist(),
                       camera_rotation=camera.rotation.tolist(), fovy=float(env.model.camera("wrist").fovy[0]))
            if save:
                filename = f"{profile}_{task}_{seed}_{initial['room']}_{name}.jpg"
                (save / filename).write_bytes(jpeg)
                row["image"] = filename
            yield row, jpeg
        else:
            yield row, None


def evaluate_row(row: dict, jpeg: bytes | None) -> dict:
    # A replay starts from the capture metadata, even when its input was already scored.
    measurements = {"error_mm", "latency_ms", "confidence", "refined_yaw_rad", "yaw_error_deg"}
    row = {key: value for key, value in row.items() if key not in measurements}
    if jpeg is None:
        return row
    from policy.perception.refine import refine_part, refine_seat

    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    cam = camera_from_mujoco(row["camera_position"], row["camera_rotation"], row["fovy"])
    prior = row["prior"]
    start = perf_counter()
    if row["kind"] == "seat":
        result = refine_seat(image, cam, row["name"], FixtureEstimate(**prior))
    else:
        result = refine_part(image, cam, PartEstimate(**prior))
    latency = (perf_counter() - start) * 1000
    xy = None if result is None else result.position[:2]
    error = None if xy is None else 1000 * float(np.linalg.norm(np.asarray(xy) - row["xy"]))
    if row["kind"] == "seat" and result is not None:
        row["confidence"] = result.confidence
        if result.yaw is not None:
            row["refined_yaw_rad"] = result.yaw
            if "hex_yaw_rad" in row:
                yaw_delta = np.rad2deg(result.yaw - row["hex_yaw_rad"])
                row["yaw_error_deg"] = float(abs((yaw_delta + 30.0) % 60.0 - 30.0))
    return {**row, "latency_ms": latency, "error_mm": error}


def collect(task_packs: Path | None, cases: list, save: Path | None = None, capture_only: bool = False):
    catalog, _ = _engine_catalog(task_packs)
    kin = Kinematics()
    if not kin._clearance_geoms:
        raise RuntimeError("Kinematics clearance geometry unavailable. Apply the MuJoCo enum fix from #15.")
    cv2.setNumThreads(1)
    for task, group in itertools.groupby(sorted(cases), key=lambda case: case[0]):
        env = catalog.make(task)
        env.render = False
        env.enforce_safety_stop = True
        try:
            for _, seed, profile, room in group:
                for row, jpeg in _episode(env, kin, task, seed, profile, room, save):
                    yield row if capture_only else evaluate_row(row, jpeg)
        finally:
            env.close()


def _stats(rows: list[dict]) -> dict:
    errors = sorted(r.get("error_mm") if r.get("error_mm") is not None else float("inf") for r in rows)
    measured = [r["latency_ms"] for r in rows if "latency_ms" in r]
    rank95 = int(np.ceil(0.95 * len(rows))) - 1
    median = float(np.median(errors))
    stops = Counter(r.get("protective_stop", {}).get("limit", "unknown") for r in rows
                    if r.get("failure") == "protective stop")
    return {
        "n": len(rows), "found": sum(np.isfinite(errors)).item(),
        "arm_failures": sum(bool(r.get("failure")) for r in rows),
        "protective_stops": dict(sorted(stops.items())),
        "clamps": sum(r["clamps"] for r in rows),
        "median_mm": median if np.isfinite(median) else None,
        "p95_mm": errors[rank95] if np.isfinite(errors[rank95]) else None,
        "under_2mm": sum(e < 2 for e in errors),
        "p95_ms": float(np.percentile(measured, 95)) if measured else None,
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        profile = row["profile"] if row["profile"] == "eval" else (
            "public" if row["task"] in PUBLIC_TASKS else "extra")
        kind = row["kind"]
        groups[("all", "all", kind)].append(row)
        groups[("suite", profile, kind)].append(row)
        groups[("room", row["room"], kind)].append(row)
        groups[("family", row["family"], kind)].append(row)
        groups[("seat_or_kit", row["name"] if kind == "seat" else row["prior"]["part_id"], kind)].append(row)
        if kind == "seat" and row["task"] == "bolt_and_nut_to_fixture":
            # Disjoint acceptance seeds: public 20–29 and the 20 B33 seeds 0–19.
            if ((row["profile"] == "eval" and 0 <= row["seed"] < 20)
                    or (row["profile"] == "public" and row["room"] == "real_cell" and 20 <= row["seed"] < 30)):
                groups[("seat_acceptance", row["name"], kind)].append(row)
                groups[("seat_acceptance", "all", kind)].append(row)
    return [dict(group=group, value=value, kind=kind, **_stats(group_rows))
            for (group, value, kind), group_rows in sorted(groups.items())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-packs", type=Path)
    parser.add_argument("--tasks", default=",".join(PUBLIC_TASKS))
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--rooms", default=",".join(ROOMS))
    parser.add_argument("--profile", choices=("public", "eval"), default="public")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-views", action="store_true")
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if not args.replay and (args.tasks == "extra" or args.profile == "eval") and not args.task_packs:
        parser.error("--task-packs is required for extra tasks or the eval profile")
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.replay:
        source = args.replay
        rows = (evaluate_row(row, (source / row["image"]).read_bytes() if "image" in row else None)
                for row in map(json.loads, (source / "rows.jsonl").read_text().splitlines()))
    else:
        tasks = args.tasks.split(",") if args.tasks != "extra" else _engine_catalog(args.task_packs)[1]
        rooms = args.rooms.split(",") if args.profile == "public" else [None]
        cases = list(itertools.product(tasks, parse_seeds(args.seeds), [args.profile], rooms))
        save = args.out if args.save_views or args.capture_only else None
        rows = collect(args.task_packs, cases, save, args.capture_only)
    with (args.out / "rows.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(row), file=out, flush=True)
    if not args.capture_only:
        observed = list(map(json.loads, (args.out / "rows.jsonl").read_text().splitlines()))
        (args.out / "summary.json").write_text(json.dumps(summarize(observed), indent=2))


if __name__ == "__main__":
    main()

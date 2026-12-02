"""Run a camera-only closed-loop FLUX checkpoint with the pack's judged runner."""

from __future__ import annotations

import gzip
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Thread
from time import perf_counter

import numpy as np

from policy.common.config import ELBOW_INDEX, JOINT_LIMIT_RAD, TABLE_Z_M
from policy.common.kit import KIT
from policy.controller.grasp import MM, grasp_candidate
from policy.controller.motion import joint_move, limit_flange_speed
from policy.entry import TeamPolicy
from policy.episode import DT, EpisodeState, TargetTracker
from policy.kinematics import Kinematics, nearest_equivalent
from policy.perception.config import (FIXTURE_BLOCK_X_M, FIXTURE_BLOCK_Y_M, FIXTURE_TOP_ABOVE_TABLE_M,
                                      FIXTURE_TRAY_WALL_Z_M, FIXTURE_TRAY_X_M, FIXTURE_TRAY_Y_M)
from policy.safety import (FLANGE_SPEED_PLAN_MPS, J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M,
                           SAFETY_JOINT_MARGIN_RAD, chunk, hold, joint_delta)
from tools.train.flux.modal_bench import MemoryPeaks, decode_jpegs
from tools.train.flux.modal_lora import FP8R_CHANNELS, HORIZON, build_fp8r_checkpoint, modal
from tools.train.flux.rollout_engine import capture_repetitions

CHUNK_SIZE = 16
ACT_LIMIT_SECONDS = 60.0
TASKS = ["bolt_to_tray", "ex_bolt_m16_to_tray", "ex_bolt_m24_to_tray"]
WAYPOINT_TASKS = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
FLUX_FLANGE_SPEED_MPS = 0.25
HANDOFF_DISTANCE_M = 0.06
APPROACH_MIN_TCP_ABOVE_TABLE_M = 0.25
APPROACH_GRIPPER_RADIUS_M = 0.105
WAYPOINT_CAMERA_HEIGHT_M = 0.48
HANDOFF_TIMEOUT_STEPS = 400


def part_extent_m(kit) -> float:
    return MM * max(kit.length + kit.height, kit.across_flats, kit.outer_diameter)


UNKNOWN_PART_EXTENT_M = max(map(part_extent_m, KIT.values()))


def approach_clear(tcp, scene, grasp, fingertip_drop_m):
    if (tcp[2] <= max(TABLE_Z_M + APPROACH_MIN_TCP_ABOVE_TABLE_M, grasp[2] + HANDOFF_DISTANCE_M)
            or np.linalg.norm(tcp - grasp) <= HANDOFF_DISTANCE_M):
        return False
    fixture = scene.fixture
    dx, dy, dz = tcp - fixture.position
    c, s = np.cos(fixture.yaw), np.sin(fixture.yaw)
    x, y = c * dx + s * dy, -s * dx + c * dy
    horizontal_margin = APPROACH_GRIPPER_RADIUS_M + HANDOFF_DISTANCE_M
    vertical_margin = fingertip_drop_m + HANDOFF_DISTANCE_M
    for (x0, x1), (y0, y1), height in (
            (FIXTURE_BLOCK_X_M, FIXTURE_BLOCK_Y_M, FIXTURE_TOP_ABOVE_TABLE_M),
            (FIXTURE_TRAY_X_M, FIXTURE_TRAY_Y_M, FIXTURE_TRAY_WALL_Z_M)):
        distance = np.hypot(max(x0 - x, x - x1, 0.), max(y0 - y, y - y1, 0.))
        if distance <= horizontal_margin and dz <= height + vertical_margin:
            return False
    for part in scene.parts:
        extent = part_extent_m(part.kit) if part.kit else UNKNOWN_PART_EXTENT_M
        offset = tcp - part.position
        if (np.linalg.norm(offset[:2]) <= extent + horizontal_margin
                and offset[2] <= extent + vertical_margin):
            return False
    return True


def governed_actions(kin, start, gripper, plan, *, speed_mps=FLANGE_SPEED_PLAN_MPS,
                     allowed=None):
    if plan.ndim != 2 or plan.shape[1] != 7 or not 0 < len(plan) <= HORIZON or not np.isfinite(plan).all():
        return []
    tracker = TargetTracker(kin, start)
    flange = kin.flange_position(start)
    actions = []
    for row in plan:
        goal = np.clip(nearest_equivalent(row[:6], tracker.target), -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
        margin = SAFETY_JOINT_MARGIN_RAD
        goal[0] = np.clip(goal[0], J1_RANGE[0] + margin, J1_RANGE[1] - margin)
        goal[ELBOW_INDEX] = np.clip(goal[ELBOW_INDEX], J3_RANGE[0] + margin, J3_RANGE[1] - margin)
        request = goal - tracker.target
        for scale in (1, 0.5, 0.25, 0.125):
            delta = tracker.applied_delta(scale * tracker.applied_delta(request))
            end = tracker.target + delta
            midpoint = tracker.target + delta / 2
            middle_flange = kin.flange_position(midpoint)
            next_flange = kin.flange_position(end)
            speed = max(np.linalg.norm(middle_flange - flange), np.linalg.norm(next_flange - middle_flange)) / (DT / 2)
            if (speed <= speed_mps
                    and min(kin.safety_box_margin(end), kin.safety_box_margin(midpoint)) >= SAFETY_BOX_MARGIN_M
                    and len(limit_flange_speed(kin, tracker.target, [end], speed_mps)) == 1):
                if allowed is not None and not allowed(midpoint, end):
                    return actions
                grip = gripper if allowed is not None else float(np.clip(1 - row[6], 0, 1))
                actions.append((delta.tolist(), grip))
                tracker.apply(delta)
                flange = next_flange
                break
        else:
            break
    return actions


def governed_chunk(kin, start, gripper, plan, *, speed_mps=FLANGE_SPEED_PLAN_MPS):
    if plan.shape != (HORIZON, 7) or not np.isfinite(plan).all():
        return hold(gripper)
    actions = governed_actions(kin, start, gripper, plan[:CHUNK_SIZE], speed_mps=speed_mps)
    return chunk(actions) if actions else hold(gripper)


def policy_inputs(obs):
    joints = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float32)
    gripper = float(obs["proprio"]["gripper"])
    if joints.shape != (6,) or not np.isfinite(joints).all() or not 0 <= gripper <= 1:
        raise ValueError("invalid measured proprioception")
    return [obs["instruction"]], np.asarray([[*joints, 0, 1 - gripper]], dtype=np.float32)


def stabilize_flex_masks():
    import torch

    try:
        from natten.backends import flex
    except ImportError as exc:
        raise RuntimeError("the rollout requires the v13 NATTEN flex backend") from exc
    # NATTEN rebuilds mask_mod closures with identical geometry, invalidating Dynamo's identity guard.
    cached_mask = lru_cache(maxsize=32)(flex.get_na_flex_mask)

    @torch.compiler.disable
    def stable_mask(**geometry):
        return cached_mask(**{k: tuple(v) if isinstance(v, list) else v for k, v in geometry.items()})

    flex.get_na_flex_mask = stable_mask
    torch._dynamo.config.recompile_limit = max(24, torch._dynamo.config.recompile_limit)


class SplitPlan:
    def __init__(self):
        self.pending = None

    def actions(self, obs, kin, target, gripper, predict, allowed=None, *, chunk_len=CHUNK_SIZE):
        key = (obs["episode_id"], obs["step"])
        plan = None
        if self.pending is not None and self.pending[0] == key:
            plan = self.pending[1]
        self.pending = None
        if plan is None:
            plan = predict()
            if plan.shape != (HORIZON, 7) or not np.isfinite(plan).all():
                raise ValueError("invalid FLUX action plan")
        actions = governed_actions(kin, target, gripper, plan[:chunk_len],
                                   speed_mps=FLUX_FLANGE_SPEED_MPS, allowed=allowed)
        if chunk_len == CHUNK_SIZE and len(actions) == CHUNK_SIZE and len(plan) > CHUNK_SIZE:
            self.pending = (key[0], key[1] + CHUNK_SIZE), plan[CHUNK_SIZE:]
        return actions


class FluxRolloutPolicy:
    def __init__(self, checkpoint, warmups, denoising_steps):
        self.checkpoint = checkpoint
        self.warmups = warmups
        self.denoising_steps = denoising_steps
        self.state = EpisodeState(Kinematics())
        self.errors = 0
        self.timings = {}
        self.split = SplitPlan()

    def load(self):
        import torch

        if hasattr(self, "model"):
            return
        started = perf_counter()
        config = json.loads((self.checkpoint / "run.json").read_text())["config"]
        with torch.inference_mode():
            stabilize_flex_masks()
            self.model = build_fp8r_checkpoint(self.checkpoint, config)
            self.model.config.num_inference_steps = self.denoising_steps
            torch.cuda.synchronize()
            self.load_s = perf_counter() - started
            started = perf_counter()
            for obs in self.warmups:
                self.predict(*policy_inputs(obs), decode_jpegs(obs["images"]))
            self.warmup_s = perf_counter() - started
        print(json.dumps({"load_s": self.load_s, "warmup_s": self.warmup_s}), flush=True)

    def predict(self, instruction, state, images):
        import torch

        batch = {"task": instruction, "state": state, **images}
        with torch.inference_mode():
            processed = {key: torch.from_numpy(value).to("cuda") if isinstance(value, np.ndarray) else value
                         for key, value in batch.items()}
            return self.model.predict_action_chunk(processed)[..., FP8R_CHANNELS][0].float().cpu().numpy()

    def act(self, obs):
        episode_id, step = obs["episode_id"], obs["step"]
        cached = self.state.begin_step(episode_id, step)
        if cached is not None:
            return cached
        started = perf_counter()
        jpeg = model = govern = 0.0
        try:
            def predict():
                nonlocal jpeg, model
                instruction, state = policy_inputs(obs)
                stage = perf_counter()
                images = decode_jpegs(obs["images"])
                jpeg = perf_counter() - stage
                stage = perf_counter()
                prediction = self.predict(instruction, state, images)
                model = perf_counter() - stage
                return prediction

            stage = perf_counter()
            actions = self.split.actions(obs, self.state.kinematics, self.state.target, self.state.gripper, predict)
            action = chunk(actions) if actions else hold(self.state.gripper)
            govern = perf_counter() - stage - jpeg - model
        except Exception as exc:
            self.errors += 1
            if self.errors <= 3:
                print(f"FLUX act hold: {exc!r}", flush=True)
            action = hold(self.state.gripper)
        action = self.state.commit(episode_id, step, action)
        self.timings[episode_id, step] = {"jpeg_ms": 1000 * jpeg, "model_ms": 1000 * model,
                                          "governance_ms": 1000 * govern,
                                          "policy_ms": 1000 * (perf_counter() - started)}
        return action


class HybridGuard:
    waypoint_trial = False

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.handoffs = {}
        self.learned_steps = {}
        self._handoff_at = None
        self.split = SplitPlan()
        self.waypoint_steps = {}
        self._staging = {}
        self._learned_until = {}

    def load(self):
        super().load()
        if self.waypoint_trial and (self.scene_reader is None or self.goal_reader is None):
            raise RuntimeError("the waypoint trial requires both ScenePolicy readers")
        self.core.load()

    def _act(self, obs):
        self._live_obs = obs
        return super()._act(obs)

    def _waypoint_actions(self, grasp, clear):
        start = np.asarray(self.state.target, float)
        goal = self._look_joints(grasp[:2], WAYPOINT_CAMERA_HEIGHT_M, near=start)
        if goal is None or not clear(goal) or self.clearance is None:
            return []
        lift = self._lift(start) if not clear(start) else []
        if not clear(start) and (not lift or not clear(lift[-1])):
            return []
        high_start = lift[-1] if lift else start
        path = limit_flange_speed(self.kin, start, lift, FLUX_FLANGE_SPEED_MPS)
        first_high = len(path)
        path.extend(limit_flange_speed(self.kin, high_start, joint_move(high_start, goal, 0.04),
                                       FLUX_FLANGE_SPEED_MPS))
        previous = start
        guarded = []
        table_floor = min(self.kin.table_clearance(start)[0], HANDOFF_DISTANCE_M)
        for i, q in enumerate(path):
            mid = (previous + q) / 2
            if (min(self.kin.table_clearance(x)[0] for x in (mid, q)) < table_floor
                    or (i >= first_high and not (clear(mid) and clear(q)))
                    or not self._clear_of_arm_and_fixture([mid, q])):
                return []
            actions = governed_actions(self.kin, previous, self.state.gripper,
                                       np.array([[*q, 1. - self.state.gripper]]),
                                       speed_mps=FLUX_FLANGE_SPEED_MPS)
            if not actions or not np.allclose(actions[0][0], q - previous, rtol=0., atol=1e-8):
                return []
            guarded.append(joint_delta(*actions[0]))
            previous = q
        return guarded

    def _plan(self, ep, observed_gripper):
        episode = ep.episode_id
        obs = self._live_obs
        if episode not in self.handoffs and self._handoff_at == (episode, obs["step"]):
            self.handoffs[episode] = {"step": obs["step"], "reason": "planned_contact_margin"}
        if episode not in self.handoffs and obs["step"] >= HANDOFF_TIMEOUT_STEPS:
            self.handoffs[episode] = {"step": obs["step"], "reason": "approach_timeout"}
        if episode not in self.handoffs and episode in self._learned_until \
                and obs["step"] >= self._learned_until[episode]:
            self.handoffs[episode] = {"step": obs["step"], "reason": "learned_window"}
        if episode not in self.handoffs and ep.spec is not None and ep.spec.placements and ep.scene is not None:
            part = ep.scene.part(ep.spec.placements[0].part_track_id)
            if part is None or part.kit is None:
                self.handoffs[episode] = {"step": obs["step"], "reason": "no_part_estimate"}
            else:
                grasp = grasp_candidate(part, part.kit, self.controller_params).position

                def clear(q):
                    tcp = self.kin.tcp(q).position
                    return (approach_clear(tcp, ep.scene, grasp, self.controller_params.fingertip_below_tcp_m)
                            and self.kin.table_clearance(q)[0] > HANDOFF_DISTANCE_M)

                joints = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
                if self.waypoint_trial:
                    if episode not in self._staging:
                        staged = self._waypoint_actions(grasp, clear)
                        if not staged or len(staged) >= HANDOFF_TIMEOUT_STEPS - obs["step"]:
                            self.handoffs[episode] = {"step": obs["step"], "reason": "no_clear_waypoint"}
                            return super()._plan(ep, observed_gripper)
                        self._staging[episode] = staged
                    staged = self._staging[episode]
                    if staged:
                        actions, self._staging[episode] = staged[:CHUNK_SIZE], staged[CHUNK_SIZE:]
                        self.waypoint_steps[episode] = self.waypoint_steps.get(episode, 0) + len(actions)
                        return actions
                    if clear(self.state.target) and not clear(joints) and episode not in self._learned_until:
                        return [hold(self.state.gripper)]
                if not clear(joints) or not clear(self.state.target):
                    self.handoffs[episode] = {"step": obs["step"], "reason": "contact_margin"}
                else:
                    entering_contact = False

                    def allowed(mid, end):
                        nonlocal entering_contact
                        entering_contact = not (clear(mid) and clear(end))
                        return not entering_contact

                    def predict():
                        return self.core.predict(*policy_inputs(obs), decode_jpegs(obs["images"]))

                    try:
                        until = HANDOFF_TIMEOUT_STEPS
                        if self.waypoint_trial:
                            until = min(until, self._learned_until.setdefault(episode, obs["step"] + HORIZON))
                        chunk_len = min(CHUNK_SIZE, until - obs["step"])
                        actions = self.split.actions(obs, self.kin, self.state.target, self.state.gripper,
                                                     predict, allowed, chunk_len=chunk_len)
                    except Exception as exc:
                        self.core.errors += 1
                        if self.core.errors <= 3:
                            print(f"FLUX hybrid fallback: {exc!r}", flush=True)
                        actions = []
                    if actions:
                        if entering_contact:
                            self._handoff_at = episode, obs["step"] + len(actions)
                        self.learned_steps[episode] = self.learned_steps.get(episode, 0) + len(actions)
                        return [joint_delta(values, grip) for values, grip in actions]
                    self.handoffs[episode] = {"step": obs["step"], "reason": "no_free_space_action"}
        return super()._plan(ep, observed_gripper)


class HybridRolloutPolicy(HybridGuard, TeamPolicy):
    pass


def rollout_candidates(policy, waypoint_trial=False):
    if waypoint_trial:
        from policy.learned.scene_policy import ScenePolicy

        class WaypointPolicy(HybridGuard, ScenePolicy):
            waypoint_trial = True

        return (("hybrid", WaypointPolicy(policy)), ("scripted", ScenePolicy()))
    return (("flux", policy), ("hybrid", HybridRolloutPolicy(policy)), ("scripted", TeamPolicy()))


if modal is not None:
    from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, EngineProcesses, gl_renderer
    from tools.run_meta import app_tags
    from tools.train.flux.modal_bench import cache, flux_image
    from tools.train.flux.modal_lora import checkpoints

    ROOT = Path(__file__).resolve().parents[3]
    PACK = ROOT / "pack"
    rollout_policy = Path(os.environ.get("RC_FLUX_ROLLOUT_POLICY_DIR", ROOT / "policy"))
    scene_weights = os.environ.get("RC_FLUX_SCENE_WEIGHTS_DIR")
    adapter_dir = os.environ.get("RC_FLUX_ADAPTER_DIR")
    app = modal.App("rc-b28-flux-rollout", tags=app_tags("rc-b28-flux-rollout"))
    base_image = flux_image.env({"RC_WEIGHTS_DIR": "/weights"}) if scene_weights else flux_image
    image = (
        base_image
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "RC_EMBODIMENT": "ur12e_robotiq_2f140",
              "RC_PACK_DIR": "/opt/pack", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
              "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/scratch/hf", "PYTHONPATH": "/root:/opt/engine",
              "RC_SAFETY_STOP": "enforce", "RC_FLUX_TRAJECTORY": "/scratch/flux-trajectory.jsonl"})
        .add_local_python_source("tools")
        .add_local_dir(rollout_policy, "/root/policy", ignore=["**/__pycache__"])
        .add_local_dir(ROOT / "rc_sdk" / "rc_sdk", "/root/rc_sdk")
        .add_local_dir(ROOT / "tools" / "tasks_extra", "/root/tools/tasks_extra")
        .add_local_dir(ROOT / "tools" / "eval" / "profiles", "/root/tools/eval/profiles")
        .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine")
        .add_local_dir(PACK / "runner" / "rc_runner", "/opt/pack/runner/rc_runner")
        .add_local_dir(PACK / "checks" / "rc_checks", "/opt/pack/checks/rc_checks")
    )
    if scene_weights:
        image = image.add_local_dir(scene_weights, "/weights", ignore=[".cache/**"])
    if adapter_dir:
        image = image.add_local_dir(adapter_dir, "/rollout-adapter", ignore=[".cache/**"])

    @app.function(image=image, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=1200,
                  volumes={"/cache": cache.with_mount_options(read_only=True),
                           "/out": checkpoints.with_mount_options(read_only=True)},
                  block_network=True, single_use_containers=True, max_containers=1)
    def rollout(run_id: str, step: int, seeds: list[int], denoising_steps: int, waypoint_trial: bool,
                adapter_revision: str = ""):
        import torch
        from rc_sdk.server import PolicyServer
        from tools.eval.packs import build_task_packs
        from tools.eval.run_eval import EvalConfig, _runner, run_episodes

        path = Path("/rollout-adapter") if adapter_revision else Path("/out") / run_id / f"step-{step:04d}"
        if json.loads((path / "run.json").read_text())["step"] != step:
            raise ValueError("checkpoint metadata does not match requested step")
        packs = build_task_packs("/scratch/rc-packs")
        tasks = WAYPOINT_TASKS if waypoint_trial else TASKS
        http_times = {}

        def record_act(episode_id, step, ms):
            http_times[episode_id, step] = ms

        results, traces = {}, {}
        with MemoryPeaks(children=True) as memory, EngineProcesses(
                1, extra_args=("--task-packs", str(packs)), log_dir=Path("/scratch"),
                engine_module="tools.train.flux.rollout_engine") as engine:
            engine_client = _runner()[2].EngineClient(engine.urls[0])
            warmups = {}
            try:
                for task in tasks:
                    for seed in seeds:
                        obs = engine_client.reset(task, seed)["observation"]
                        warmups.setdefault(obs["instruction"], obs)
            finally:
                engine_client.close()
            policy = FluxRolloutPolicy(path, list(warmups.values()), denoising_steps)
            for name, candidate in rollout_candidates(policy, waypoint_trial):
                with PolicyServer(8080, candidate) as server:
                    server.start_load()
                    thread = Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    try:
                        rows = run_episodes(engine.urls[0], "http://127.0.0.1:8080",
                                            EvalConfig(tasks, seeds, act_budget_s=ACT_LIMIT_SECONDS), warmup_acts=0,
                                            record_act=record_act)
                    finally:
                        server.shutdown()
                        thread.join()
                trace = Path("/scratch/flux-trajectory.jsonl").read_text()
                traces[name] = capture_repetitions(rows, trace, http_times, policy.timings)
                if name == "hybrid":
                    starts = {(rec["task"], rec["seed"]): rec["episode_id"]
                              for rec in map(json.loads, trace.splitlines()) if rec["step"] == 0}
                    for row in rows:
                        ident = starts[row["task"], row["seed"]]
                        row["handoff"] = candidate.handoffs.get(ident)
                        row["learned_actions_emitted"] = candidate.learned_steps.get(ident, 0)
                        if waypoint_trial:
                            row["waypoint_actions_emitted"] = candidate.waypoint_steps.get(ident, 0)
                results[name] = rows
                print(json.dumps({"variant": name, "steps": [r["steps"] for r in rows],
                                  "points": [r["score"] for r in rows]}), flush=True)
            renderer = gl_renderer(engine.gl)
        result = {"variants": results, "load_s": policy.load_s, "warmup_s": policy.warmup_s,
                "act_errors": policy.errors, "renderer": renderer, "gpu": torch.cuda.get_device_name(),
                "sampled_combined_gib": memory.combined_gib, "sampled_gpu_gib": memory.gpu_gib,
                "denoising_steps": denoising_steps, "planned_flange_mps": FLUX_FLANGE_SPEED_MPS,
                "force_mode": "enforce", "adapter_revision": adapter_revision or None}
        return result, gzip.compress(json.dumps(traces, separators=(",", ":")).encode())

    @app.local_entrypoint()
    def main(run_id: str = "b23-gate400-v1", step: int = 400, seeds: str = "0,1",
             denoising_steps: int = 2, artifact: str = "", waypoint_trial: bool = False,
             adapter_revision: str = "", results_file: str = ""):
        indices = [int(seed) for seed in seeds.split(",")]
        if (not re.fullmatch(r"[\w-]+", run_id) or step < 1 or len(set(indices)) != len(indices)
                or any(not 0 <= seed < 2**32 for seed in indices) or not 1 <= denoising_steps <= 4):
            raise ValueError("invalid run, checkpoint, seeds or denoising step count")
        if not artifact or not Path(artifact).parent.is_dir() or Path(artifact).exists():
            raise ValueError("provide a new trajectory artifact path in an existing directory")
        if waypoint_trial and (len(indices) < 10 or not scene_weights or rollout_policy == ROOT / "policy"):
            raise ValueError("waypoint trial requires at least 10 seeds, pinned ScenePolicy source and weights")
        if adapter_revision and (not adapter_dir or not re.fullmatch(r"[0-9a-f]{40}", adapter_revision)):
            raise ValueError("an adapter revision requires an exact HF SHA and a staged adapter")
        if results_file and (not Path(results_file).parent.is_dir() or Path(results_file).exists()
                             or Path(results_file).resolve() == Path(artifact).resolve()):
            raise ValueError("provide a separate, new results file in an existing directory")
        result, payload = rollout.remote(run_id, step, indices, denoising_steps, waypoint_trial, adapter_revision)
        with Path(artifact).open("xb") as out:
            out.write(payload)
        report = json.dumps({**result, "trajectory_artifact": artifact}, indent=2)
        if results_file:
            with Path(results_file).open("x") as out:
                out.write(report + "\n")
        print(report)

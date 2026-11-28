"""Run a camera-only closed-loop FLUX checkpoint with the pack's judged runner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Thread
from time import perf_counter

import numpy as np

from policy.common.config import ELBOW_INDEX, JOINT_LIMIT_RAD
from policy.episode import DT, EpisodeState, TargetTracker
from policy.kinematics import Kinematics, nearest_equivalent
from policy.safety import (FLANGE_SPEED_PLAN_MPS, J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M,
                           SAFETY_JOINT_MARGIN_RAD, chunk, hold)
from tools.train.flux.modal_bench import CAMERAS, OFFLINE_STAGE, MemoryPeaks, decode_jpegs, load_offline_frames
from tools.train.flux.modal_lora import FP8R_CHANNELS, HORIZON, build_fp8r_checkpoint, modal

CHUNK_SIZE = 16
ACT_LIMIT_SECONDS = 60.0
TASKS = ["bolt_to_tray", "ex_bolt_m16_to_tray", "ex_bolt_m24_to_tray"]


def governed_chunk(kin, start, gripper, plan):
    if plan.shape != (HORIZON, 7) or not np.isfinite(plan).all():
        return hold(gripper)
    tracker = TargetTracker(kin, start)
    flange = kin.flange_position(start)
    actions = []
    for row in plan[:CHUNK_SIZE]:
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
            if (speed <= FLANGE_SPEED_PLAN_MPS
                    and min(kin.safety_box_margin(end), kin.safety_box_margin(midpoint)) >= SAFETY_BOX_MARGIN_M):
                actions.append((delta.tolist(), float(np.clip(1 - row[6], 0, 1))))
                tracker.apply(delta)
                flange = next_flange
                break
        else:
            break
    return chunk(actions) if actions else hold(gripper)


class FluxRolloutPolicy:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.state = EpisodeState(Kinematics())
        self.errors = 0

    def load(self):
        import torch

        started = perf_counter()
        config = json.loads((self.checkpoint / "run.json").read_text())["config"]
        with torch.inference_mode():
            self.model = build_fp8r_checkpoint(self.checkpoint, config)
            self.model.config.single_frame_encode = True
            torch.cuda.synchronize()
            self.load_s = perf_counter() - started
            started = perf_counter()
            frames, _ = load_offline_frames(OFFLINE_STAGE, 0, 4)
            for frame in frames:
                self.predict(frame["task"], frame["state"], {f"images.{view}": frame[f"images.{view}"]
                                                            for view in CAMERAS})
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
        try:
            joints = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float32)
            gripper = float(obs["proprio"]["gripper"])
            if joints.shape != (6,) or not np.isfinite(joints).all() or not 0 <= gripper <= 1:
                raise ValueError("invalid measured proprioception")
            state = np.asarray([[*joints, 0, 1 - gripper]], dtype=np.float32)
            prediction = self.predict([obs["instruction"]], state, decode_jpegs(obs["images"]))
            action = governed_chunk(self.state.kinematics, self.state.target, self.state.gripper, prediction)
        except Exception as exc:
            self.errors += 1
            if self.errors <= 3:
                print(f"FLUX act hold: {exc!r}", flush=True)
            action = hold(self.state.gripper)
        return self.state.commit(episode_id, step, action)


if modal is not None:
    from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, EngineProcesses, gl_renderer
    from tools.run_meta import app_tags
    from tools.train.flux.modal_bench import cache, flux_image
    from tools.train.flux.modal_lora import checkpoints

    ROOT = Path(__file__).resolve().parents[3]
    PACK = ROOT / "pack"
    app = modal.App("rc-b28-flux-rollout", tags=app_tags("rc-b28-flux-rollout"))
    image = (
        flux_image
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "RC_EMBODIMENT": "ur12e_robotiq_2f140",
              "RC_PACK_DIR": "/opt/pack", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
              "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/scratch/hf"})
        .add_local_python_source("tools")
        .add_local_dir(ROOT / "policy", "/root/policy")
        .add_local_dir(ROOT / "rc_sdk" / "rc_sdk", "/root/rc_sdk")
        .add_local_dir(ROOT / "tools" / "tasks_extra", "/root/tools/tasks_extra")
        .add_local_dir(ROOT / "tools" / "eval" / "profiles", "/root/tools/eval/profiles")
        .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine")
        .add_local_dir(PACK / "runner" / "rc_runner", "/opt/pack/runner/rc_runner")
        .add_local_dir(PACK / "checks" / "rc_checks", "/opt/pack/checks/rc_checks")
    )

    @app.function(image=image, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=1200,
                  volumes={"/cache": cache.with_mount_options(read_only=True),
                           "/out": checkpoints.with_mount_options(read_only=True)},
                  block_network=True, single_use_containers=True, max_containers=1)
    def rollout(run_id: str, step: int, seed: int):
        import torch
        from rc_sdk.server import PolicyServer
        from tools.eval.packs import build_task_packs
        from tools.eval.run_eval import EvalConfig, run_episodes

        path = Path("/out") / run_id / f"step-{step:04d}"
        packs = build_task_packs("/scratch/rc-packs")
        with MemoryPeaks(children=True) as memory, PolicyServer(8080, FluxRolloutPolicy(path)) as server:
            with EngineProcesses(1, extra_args=("--task-packs", str(packs)), log_dir=Path("/scratch")) as engine:
                server.start_load()
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    rows = run_episodes(engine.urls[0], "http://127.0.0.1:8080",
                                        EvalConfig(TASKS, [seed], act_budget_s=ACT_LIMIT_SECONDS), warmup_acts=0)
                finally:
                    server.shutdown()
                    thread.join()
                renderer = gl_renderer(engine.gl)
        return {"rows": rows, "load_s": server.policy.load_s, "warmup_s": server.policy.warmup_s,
                "act_errors": server.policy.errors, "renderer": renderer, "gpu": torch.cuda.get_device_name(),
                "sampled_combined_gib": memory.combined_gib, "sampled_gpu_gib": memory.gpu_gib}

    @app.local_entrypoint()
    def main(run_id: str = "b23-gate400-v1", step: int = 400, seed: int = 0):
        if not re.fullmatch(r"[\w-]+", run_id) or step < 1:
            raise ValueError("a valid run and checkpoint step are required")
        print(json.dumps(rollout.remote(run_id, step, seed), indent=2))

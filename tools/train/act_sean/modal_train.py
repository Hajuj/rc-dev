"""Stage the pinned B43 datasets, fit on H100 in v13 and publish the offline checkpoint."""
from __future__ import annotations

import json
import re
from pathlib import Path

try:
    import modal
except ImportError as exc:
    raise SystemExit("B43 training requires the Modal client") from exc

from policy.common.config import HF_ORG
from tools.modal_common import HF_SECRET, base_image
from tools.run_meta import app_tags

APP = "rc-b43-act-sean-train"
MODEL_REPO = "rc-act-sean-v2"
BASE_REVISION = "4919faa268753e6f1a2c8f84499737e42c5a643e"
IMAGE_REF = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/demos")
OUTPUT = Path("/checkpoints")
DEMOS = modal.Volume.from_name("rc-act-sean-training-data", create_if_missing=True)
RESULTS = modal.Volume.from_name("rc-act-sean-checkpoints", create_if_missing=True)
FIT_TIMEOUT = 3600
CONTINUATION_SECONDS = 3 * 3600
WARM_CODE_REVISION = "cf7941d86fb3cfd8dc5825b771acb4213fc185a3"
WARM_MODEL_REVISION = "97ea18c569c97699606b277fbe3ff77188edb285"
WARM_STEP = 8000
app = modal.App(APP, tags=app_tags(APP))
judged = (
    modal.Image.from_registry(IMAGE_REF, add_python=None)
    .entrypoint([])
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/scratch/huggingface",
          "XDG_CACHE_HOME": "/scratch/cache", "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("policy", "tools.train.act_sean")
    .add_local_file(ROOT / "policy/kinematics_model.xml", "/root/policy/kinematics_model.xml")
)


@app.function(image=base_image, volumes={str(DATA): DEMOS}, cpu=4, memory=8192, timeout=1800,
              secrets=[HF_SECRET], max_containers=2)
def stage(revision: str = BASE_REVISION, dart: bool = False) -> int:
    from huggingface_hub import snapshot_download

    if not re.fullmatch(r"[0-9a-f]{40}", revision) or (not dart and revision != BASE_REVISION):
        raise ValueError("expected the pinned full dataset revision")
    repo = "rc-act-sean" if dart else "rc-act-demos"
    dest = DATA / repo / revision
    snapshot_download(f"{HF_ORG}/{repo}", revision=revision, repo_type="dataset", local_dir=dest,
                      allow_patterns=["episodes.jsonl", "episodes/*.npz"], max_workers=16)
    manifest = (dest / "episodes.jsonl").read_text().splitlines()
    if (len(manifest) < 500 if dart else len(manifest) != 2067):
        raise ValueError(f"{repo}@{revision}: unexpected episode count {len(manifest)}")
    if not all((dest / json.loads(line)["file"]).is_file() for line in manifest):
        raise ValueError(f"missing episode data from {repo}@{revision}")
    DEMOS.commit()
    print(f"[act_sean] staged {repo}@{revision} episodes={len(manifest)}", flush=True)
    return len(manifest)


@app.function(image=judged, volumes={str(DATA): DEMOS.read_only(), str(OUTPUT): RESULTS},
              cpu=16, memory=98304, gpu="H100", timeout=FIT_TIMEOUT, block_network=True, max_containers=1)
def train(dart_revision: str, git_revision: str, steps: int = 12000, seconds: int = 3000) -> dict:
    from tools.train.act_sean.train import fit

    if not re.fullmatch(r"[0-9a-f]{40}", dart_revision) or not re.fullmatch(r"[0-9a-f]{40}", git_revision):
        raise ValueError("dataset and code revisions must be full commit SHAs")
    if not 1 <= steps <= 12000 or not 1 <= seconds <= FIT_TIMEOUT - 300:
        raise ValueError("fit exceeds B43 training limits")
    result = fit(DATA / "rc-act-demos" / BASE_REVISION, DATA / "rc-act-sean" / dart_revision,
                 OUTPUT / git_revision / dart_revision, steps, seconds,
                 {"baseline_revision": BASE_REVISION, "dart_revision": dart_revision,
                  "git_revision": git_revision, "image": IMAGE_REF}, RESULTS.commit)
    print(f"[act_sean] fit result {json.dumps(result)}", flush=True)
    return result


def _checkpoint(dart_revision: str, git_revision: str, step: int | None) -> tuple[Path, Path]:
    run = OUTPUT / git_revision / dart_revision
    if step is None:
        return run / "best", run / "best.json"
    snapshot = run / f"step-{step}"
    return snapshot, snapshot / "metadata.json"


@app.function(image=judged, volumes={str(DATA): DEMOS.read_only(), str(OUTPUT): RESULTS},
              cpu=16, memory=98304, gpu="H100", timeout=CONTINUATION_SECONDS + 300,
              block_network=True, max_containers=1)
def continue_train(dart_revision: str, git_revision: str) -> dict:
    from tools.train.act_sean.train import fit

    if any(not re.fullmatch(r"[0-9a-f]{40}", rev) for rev in (dart_revision, git_revision)):
        raise ValueError("dataset and code revisions must be full commit SHAs")
    warm, meta = _checkpoint(dart_revision, WARM_CODE_REVISION, None)
    if json.loads(meta.read_text())["step"] != WARM_STEP:
        raise ValueError("expected the published step-8000 checkpoint")
    out = OUTPUT / git_revision / dart_revision
    out.mkdir(parents=True, exist_ok=False)
    RESULTS.commit()
    result = fit(DATA / "rc-act-demos" / BASE_REVISION, DATA / "rc-act-sean" / dart_revision,
                 out, 200000, CONTINUATION_SECONDS,
                 {"baseline_revision": BASE_REVISION, "dart_revision": dart_revision,
                  "git_revision": git_revision, "image": IMAGE_REF, "warm_step": WARM_STEP,
                  "warm_revision": WARM_MODEL_REVISION}, RESULTS.commit, resume=(warm, WARM_STEP))
    print(f"[act_sean] continuation result {json.dumps(result)}", flush=True)
    return result


@app.function(image=judged, volumes={str(OUTPUT): RESULTS.read_only()},
              cpu=4, memory=8192, timeout=240, block_network=True)
def verify(dart_revision: str, git_revision: str, jpeg: bytes, step: int | None = None) -> dict:
    import base64
    import os

    from policy.common.config import HOME_Q
    from policy.learned.act_sean import CAMERAS, SeanACTPolicy
    from tools.train.act_sean.train import verify_action

    if step is not None:
        RESULTS.reload()
    weights, meta = _checkpoint(dart_revision, git_revision, step)
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    agent = SeanACTPolicy()
    agent.load()
    views = dict.fromkeys(CAMERAS, base64.b64encode(jpeg).decode("ascii"))
    obs = {"episode_id": "offline-act-sean", "step": 0, "goal": views, "images": views,
           "proprio": {"joint_pos": HOME_Q, "gripper": 1.0}}
    return {"actions": verify_action(agent, obs), **json.loads(meta.read_text())}


@app.function(image=base_image, volumes={str(OUTPUT): RESULTS}, cpu=2, memory=4096, timeout=600,
              secrets=[HF_SECRET], max_containers=1)
def publish(dart_revision: str, git_revision: str, step: int | None = None) -> dict:
    from tools.hf_push import push

    if step is not None:
        RESULTS.reload()
    weights, meta = _checkpoint(dart_revision, git_revision, step)
    metadata = json.loads(meta.read_text())
    (weights / "README.md").write_text(
        f"# Sean ACT v2\n\nLeRobot ACT with three live and three goal cameras and 16-step chunks. "
        f"Trained on the Reality Check team expert demos and phase-gated DART episodes. "
        f"See the source at commit \x60{git_revision}\x60. Offline load uses only this snapshot.\n\n"
        "Rendered training data uses SimReady Hardware by projectsim, "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        f"\x60\x60\x60json\n{json.dumps(metadata, indent=2)}\n\x60\x60\x60\n",
    )
    result = push("model", weights, MODEL_REPO, board=False,
                  message=f"B43 ACT v2, {'best holdout' if step is None else 'continuation'} checkpoint "
                          f"at step {metadata['step']}")
    output = {**metadata, "repo_id": result.repo_id, "revision": result.sha, "url": result.url}
    print(f"[act_sean] published {json.dumps(output)}", flush=True)
    return output


@app.function(image=base_image, cpu=0.25, memory=512, timeout=CONTINUATION_SECONDS + 1800, max_containers=1)
def continue_pipeline(dart_revision: str, git_revision: str, jpeg: bytes) -> dict:
    fit_call = continue_train.spawn(dart_revision, git_revision)
    print(f"[act_sean] continuation fit call {fit_call.object_id}", flush=True)
    run = f"/{git_revision}/{dart_revision}"
    published: dict[int, dict] = {}

    def publish_ready() -> None:
        try:
            entries = RESULTS.listdir(run, recursive=True)
        except FileNotFoundError:
            return
        paths = (Path(entry.path) for entry in entries)
        steps = sorted(int(m[1]) for path in paths if path.name == "metadata.json"
                       and (m := re.fullmatch(r"step-(\d+)", path.parent.name)))
        for step in steps:
            if step in published:
                continue
            verified = verify.remote(dart_revision, git_revision, jpeg, step)
            print(f"[act_sean] offline verification {json.dumps(verified)}", flush=True)
            published[step] = publish.remote(dart_revision, git_revision, step)

    while True:
        try:
            result = fit_call.get(timeout=15)
        except TimeoutError:
            publish_ready()
            continue
        publish_ready()
        if result["step"] not in published:
            raise RuntimeError("continuation ended without publishing its last checkpoint")
        return {"fit": result, "published": list(published.values())}


@app.function(image=base_image, cpu=0.25, memory=512, timeout=8500, max_containers=1)
def pipeline(dart_call_id: str, git_revision: str, jpeg: bytes) -> dict:
    baseline = stage.spawn()
    dataset = modal.FunctionCall.from_id(dart_call_id).get()
    if dataset["repo"] != f"{HF_ORG}/rc-act-sean" or dataset["episodes"] < 500:
        raise RuntimeError("B43 DART did not publish at least 500 accepted episodes")
    dart_rev = dataset["revision"]
    dart = stage.spawn(dart_rev, True)
    baseline.get()
    dart.get()
    train.remote(dart_rev, git_revision)
    verified = verify.remote(dart_rev, git_revision, jpeg)
    print(f"[act_sean] offline verification {json.dumps(verified)}", flush=True)
    return publish.remote(dart_rev, git_revision)

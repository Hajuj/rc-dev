# Ground-truth episode format (B35 / B20)

The recorder drives a **public tabletop** task over engine HTTP. It requests
`render_pose: true` on reset and on every step. It works with a local venue
engine or with a B21 Modal engine URL serving the same pack. No simulator
changes or policy server are needed.

From the repo root, with the venue pack installed and the engine listening:

```sh
python -m tools.train.perception.record_gt --engine http://127.0.0.1:8090 \
  --seeds 0-19 --rooms all --steps 2 --out runs/b35-gt
```

This records the two public fastener tasks by default, for every seed × room
pair (`workshop`, `office`, `industrial_bay`, `real_cell`), with **public**
jitter. To record with the wider B33 profile, first run
`python -m tools.eval.packs /path/to/combined-packs` and launch the engine with
`--task-packs /path/to/combined-packs`. Then record with `--profile eval` and
a fresh output directory. Venue engine HTTP forbids forced rooms with
`eval`; it deterministically draws a room from the seed. Use enough seeds to
cover all four, or select known seeds for each room. The label always uses the
room actually rendered.

Use `--task-packs tools/tasks_extra` to add its public task definitions on the
recorder side (they must also be loaded on the server); use `--tasks id1,id2`
to choose a subset. The recorder reads goals from the local definition matching
the server's task and episode variant; keep the two sides on the same revisions.
By default it pans slightly back and forth near home with the gripper open.
To replay an expert sequence, pass `--actions file.json` containing an array of
`{"type":"joint_delta","values":[0,0,0,0,0,0],"gripper":1}` objects, one per
applied step. The file length becomes the default step budget with this option.
Use `--frame-every N` to save images every N steps without dropping label rows.
Output is one JSON stats line per episode, including the maximum absolute target
error against the engine snapshots. An episode is published only after successful recording.

## On disk

```text
<task>_s<seed>_<room>_<profile>/
  meta.json
  steps.jsonl
  goal/{wrist,left,right}.jpg
  frames/{wrist,left,right}/{step:05d}.jpg
```

**`meta.json`** (example):

```json
{
  "task": "bolt_to_tray",
  "seed": 0,
  "room": "workshop",
  "profile": "public",
  "instruction": "Put the bolt in the tray.",
  "variant": 0,
  "goals": [{"part": "bolt", "seat": "tray"}],
  "clutter": [],
  "parts": {"part_bolt": ["bolt_m16x50", "pla"]},
  "base_z": 0.187,
  "fixture_pose": [0.59, 0.01, -0.187, 1.0, 0.0, 0.0, 0.0],
  "frame_every": 1
}
```

- `goals` is the selected variant's original task JSON list, including any
  `on` or `pose` fields. `clutter` is the engine snapshot's list of active
  clutter IDs; prefix these IDs with `part_` to look up their bodies.
- `parts` is exactly `render_pose.parts`, keyed by engine body name, with
  values `[kit_id, material]`. `base_z` is the world z of `base_link`.
  `fixture_pose` is the reset fixture pose in the robot **base frame**. Poses
  are `[x,y,z,qw,qx,qy,qz]` (metres, MuJoCo wxyz order). This engine's base
  differs from world by only its z offset.
- Optional `camera_poses`: actual post-jitter world poses keyed by side-view
  role (`left`, `right`), in the same seven-number format and MuJoCo camera
  convention. Venue HTTP does not expose them; omit rather than label with
  nominal poses. An in-process writer can use world-space camera transforms
  after reset. The live wrist pose is derived from the `tool0` body and the
  fixed mount (`policy.perception.camera.wrist_camera`, which takes a base-frame
  tool pose).

**`steps.jsonl`**: contiguous rows starting with reset at step 0, including the
final observation. Each row contains:

| Field | Meaning |
| --- | --- |
| `step` | Engine observation step; also the frame index |
| `joint_pos` | Six measured joint positions, in radians |
| `target` | Six commanded joint targets, in radians, for this observation |
| `gripper` | Measured opening (0 closed, 1 open) |
| `action` | The incoming wire action, the `joint_delta` sent to get from the previous row to this row; `null` on reset |
| `bodies` | All engine `render_pose.bodies` entries, unchanged, in the **world frame** |

The target starts at `HOME_Q` and comes from replaying each applied action,
including the runner's increment, joint-range and speed clamps. The recorder
compares it with `simulator_state.target` at every row and rejects errors over
`1e-12` rad. This is not `joint_pos` or the lagged servo command. An action's
`gripper` field is the requested opening, not the measured one.

`goal/` saves the per-episode goal JPEGs from the reset observation (the same
ones sent on `/act`), not the nominal task goal from `GET /tasks`. The frames
are unmodified engine JPEG bytes at steps divisible by `frame_every`, always
including step 0.

B20 writers can reuse `episode_metadata`, `step_label` and `write_views` or
write this layout directly. `read_episode(path)` reads and validates the
metadata, rows and expected image paths. LeRobot v3 is an export of this
format; pair a source row's observation with the **next** row's action when
exporting observation/action pairs.

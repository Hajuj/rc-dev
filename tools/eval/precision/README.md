# Bolt-in-bore precision diagnostics (local engine on 127.0.0.1:8090, `render_pose`)

Run from a checkout of the policy to test, with `PYTHONPATH=$PWD:$PWD/rc_sdk` and `RC_WEIGHTS_DIR=<weights>`:

- `placed_offset.py <task> <seed> <public|eval>`: runs one episode with the manifest policy; prints one JSON line per placed bolt with its xy offset from the bore centre in the fixture frame (`dx_mm, dy_mm, err_mm`), tilt, and the episode's `q`/`limit`.
- `held_tip_error.py <task> <seed>`: runs ScenePolicy until the controller plans the insert; prints the held-bolt tip estimate error vs ground truth in the TCP frame (`tcp-frame err (x,y,z)` mm, y = closing, z = approach), the bore-mouth estimate error, and `grasp_z_zz` (−1 = top-down pick).

Run one episode at a time: concurrent episodes on the same engine give HTTP 409.
Findings 02:40 (`41e0f94` + `c5bf134`): bore mouth within 0.15 mm; held tip off by y ≈ −0.7, z ≈ −1.5 mm for top-down near-head picks → `bolt_held_offset_y_m/z_m` (branch `ricktho/hole-precise-look`).

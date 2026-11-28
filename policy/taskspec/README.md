# policy/taskspec (owner: Matteo)

`parse(instruction, scene, goal_obs) -> TaskSpec` (`policy/common/types.py`).

Closed grammar over the kit (B17):
- kind: bolt / nut / washer; size: smaller / shorter / larger / longer / bigger / M16 / M24×70 ...;
  position: "nearer the tray", "nearest", "farther" (used only when it picks out exactly one part).
- seat: tray; "the hole that matches its size" / "its hole" → matching bore; "its hex pocket" → matching pocket;
  washer "over the hole"; "on the bolt"; "standing (on its head) in the tray".
- order: "then", "first ... after" → `ordered=True`; "and" → any order.

Cross-check against the goal images (B18): which part ends in which seat. When parse and goal-diff disagree,
trust the goal-diff for seats and the parse for order. Tests: every public instruction plus our paraphrase set
(`tests/test_taskspec.py`).

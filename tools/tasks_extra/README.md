# tools/tasks_extra (owner: Matteo)

Our own task pack for hidden-task generalisation: the same JSON as `pack/engine/rc_engine/assets/tasks/*.json`,
registered with `packs.py:load_packs(dir, catalog)`. Only SimReady kit parts (`policy/common/kit.py`).

Coverage target (B19), every row at least one task, each with a paraphrased instruction pool:

| Shape | Parts |
|---|---|
| part -> tray | each bolt, each nut, washer_m33 |
| bolt -> its hole | M16x50, M24x70, M30x100 (lying, on head, leaning) |
| nut -> its hex pocket | M24, M30, M36 (flat, on edge) |
| washer over the 35 mm hole; bolt through washer into the hole (`on`) | washer_m33 + M30x100 |
| washer on a bolt standing on its head (`on`, no seat) | washer_m33 + a bolt |
| bolt standing on its head in the tray (`pose: standing`) | each bolt |
| two placements, any order / ordered ("then") | bolt + nut, two bolts, two nuts |
| size-only ("the larger nut") and position ("nearer the tray") phrasing | pairs of one kind |
| clutter (M12-M20) and decoys | all |

This pack is for training and eval only; never copy hidden-task guesses into `policy/`.

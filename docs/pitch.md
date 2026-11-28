# Reality Check — judging pitch draft

## Spoken script (~3 minutes)

The robot has to do more than move a bolt. It has to pick the right fastener, put it in the right seat, and finish the whole job. The hidden tasks carry most of the score, so we designed around the shared hardware kit and what the cameras actually see, not the public examples or a fixed fixture pose. We optimize for completion first, then precision, then speed.

Our approach separates seeing, understanding, and acting. The side cameras give us a rough map of the table. The wrist camera moves in for a closer measurement before a grasp or insertion, so the controller can work from the observed part and seat poses. A closed-grammar parser turns the instruction into a placement plan: which part, which destination, and in what order. The goal-image diff checks which fixture seats should be occupied. That gives us a second source of evidence when the wording alone is ambiguous.

The same scripted controller is designed to run in two modes. In development, simulator ground truth feeds it as an expert, so we can test motion independently of vision and generate labeled rollouts. At judging time it gets camera-based estimates instead. It plans a grasp, reorients the part if needed, and places or inserts it, with checks after grasping and seating. Separating those stages lets us tell a bad pose estimate from a bad motion plan.

That separation matters on the real arm, where finalists run their sim submission unchanged. We use measured joints to estimate where the wrist is, but plan joint increments from the commanded target, starting at home and accounting for the runner's limits. We choose motion that clears the table, bound joint steps and arm speed, and hold if we can't produce a valid action. These are safeguards, not evidence of real-arm performance.

We split work across parallel agent sessions on separate backlog rows. Modal gives us compute for expert rollouts, tuning, and evaluation. We judge changes on the same MuJoCo engine, with a proxy task pack and wider scene variation to check that they generalize beyond the public examples.

So far, the results ledger records the starter submission, not a score for this hybrid approach: zero of twenty-four judged repetitions completed, for a score of zero. That was a submission pipeline check. The result that matters next is whether the integrated policy finishes reliably under wider variation and stays within its runtime budget.

`TODO(refresh)` Sunday morning: update the spoken results with the latest judged submission and proxy/wider-variation evaluation from the ledger; say explicitly if any evidence is still missing.

## Slide outline

### 1. See the parts, read the job

- Side views locate the scene; a wrist close-up refines part and seat poses.
- The closed grammar extracts the part, destination, and order.
- The goal-image diff checks fixture-seat occupancy against the placement plan.

**Suggested visual:** Annotated side and wrist frames next to the goal wrist image, with the target seat highlighted and an example instruction traced to its placement.

### 2. One controller, with real-arm safeguards

- Simulator ground truth drives the expert; camera estimates drive the judging policy.
- The state machine grasps, reorients, and places or inserts, with verification checkpoints.
- Commanded-target tracking, table clearance, and action limits constrain motion; invalid output becomes a hold.

**Suggested visual:** A two-input controller diagram with a pick-to-seat sequence and a small inset showing wrist clearance above the table.

### 3. Test beyond the public examples

- Separate agent branches let the team work in parallel; Modal runs rollouts, tuning, and evaluation.
- Compare on the judged engine across public tasks, our proxy pack, wider variation, and the real-cell room.
- Starter pipeline check: 0/24 completions, score 0.00. `TODO(refresh)` Add the latest judged score and evaluated policy, completion, mean Q, median steps, `/act` p95, and peak memory, labeled by pack/profile and sample size.

**Suggested visual:** A compact scorecard with separate rows for the starter check, the latest judged submission, and the wider-variation evaluation; omit results that haven't been measured.

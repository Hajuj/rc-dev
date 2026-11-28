# Reality Check — judging pitch

## Spoken script (up to 3 minutes)

Can a robot read an assembly instruction, find the right fastener, and put it in the right place? In EngineExchange submission 114, we scored 12.13 overall. On bolt to tray, we scored 97.04: four out of four runs completed, each with 100 percent precision. We didn't finish the public bolt-and-nut task, and the hidden tasks scored zero. So tray placement works; full assembly is still the test.

We split the policy into seeing, understanding, and acting. Side views help locate parts; wrist views refine poses up close. A closed grammar turns the instruction into a part, destination, and order. We check that plan against which seats are filled in the goal image. The same scripted controller uses simulator ground truth as an expert for development and camera estimates at judging time. That lets us debug grasping and placement separately from vision and use expert rollouts as training data.

One example of that separation is our B16 fixture CNN, in PR 33. On held-out simulation episodes, it found the fixture 100 percent of the time versus about 34 percent for classical vision. Its 95th-percentile position error was 0.56 millimetres. That's a perception result, not part of submission 114's score.

We built Arena to compare candidates on the same test suite before submitting. Its public split scored 48.7 versus 48.5 officially. The hidden proxy was too optimistic: it rewarded too many tray tasks. We now balance the proxy ranking by placement type so tray tasks don't dominate just because there are more of them.

Safety is a gate, not a bonus. We track the arm's commanded joint target and constrain speed and workspace. We raised the tray release to keep the fingertips and part clear of the fixture. Across Arena candidates, peak tool force fell from 922 to 124 newtons, and the submitted candidate recorded zero protective stops in its Arena gate. Those are simulation results, not a real-arm trial.

Devin was part of the workforce: parallel sessions took separate jobs across four Modal workspaces. One could train perception while another replayed a force spike and a third evaluated a candidate. People owned the decisions; Arena gave them comparable evidence. The next step is to turn that reliable single placement into reliable multi-part assembly.

`TODO(refresh)` Sunday by noon: check whether a newer official submission supersedes #114; if so, update the opening, scorecard, and their matched Arena comparison together.

## Slide outline

### 1. See the fixture, understand the job

- Side and wrist views estimate the scene; the closed grammar and goal-image diff identify placements and order.
- One scripted controller takes simulator state for expert rollouts or camera estimates for judging.
- B16 fixture CNN ([PR #33](https://github.com/Hajuj/rc-dev/pull/33)): 100% found vs ~34% classical (34.4% unrounded); 0.56 mm p95 position error on held-out simulation data.

**Suggested visual:** Side and wrist frames with fixture keypoints, alongside a goal image with occupied seats highlighted and a paired fixture detection bar chart.

### 2. Gate the candidate before it reaches the arm

- Track the commanded joint target; constrain workspace and speed.
- Raise the tray release so the gripper and carried part clear the fixture.
- Arena candidate peak tool force: 922 → 124 N; the submitted candidate had 0 protective stops in its Arena gate.

**Suggested visual:** Before-and-after tray-release paths with the two Arena peak-force values labeled as different candidates, not a single-repetition comparison.

### 3. Use parallel work to find the next failure

- EngineExchange #114: **12.13 overall**; `bolt_to_tray` **97.04, 4/4 at 100% precision**; public assembly and hidden tasks scored zero.
- Arena's public score was **48.7 vs 48.5 official**; the hidden proxy overpredicted, so Arena now weights placement types equally in its ranking.
- Devin sessions ran in parallel across **4 Modal workspaces**, splitting training, debugging, and evaluation.

**Suggested visual:** Public Arena vs official bars next to the official scorecard, with a small diagram of four parallel workspaces feeding the same Arena gate.

Results references: [results ledger](results.md), [Arena leaderboard](../arena/ARCH_LEADERBOARD.md), and Arena force records for [the earlier candidate](../arena/results/pr30-on-main.json) and [the submitted candidate](../arena/results/cand-1715.json). The peak-force comparison is between candidates, not an isolated measurement of the release-height change.

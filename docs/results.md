# Results ledger (append only)

| time | dev commit | sub branch | HF rev | tasks / pack | seeds | completion | mean Q | median steps | act p95 ms | peak GiB | leaderboard | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sat 13:59 | 04e137d | main@04e137d | a67a2c5 | judged: 2 public + 4 hidden | judged | 0/24 | – | 1200 (public) | 3 | 3.4 | 0.00 | B01 starter example (pipeline check). Public bolt_and_nut rep 4 ended at step 397 "Policy error"; check warning: unguarded `import modal` (fixed) |
| Sat 14:29 | 71c50e8 | devin/b13b-parts-classify | – | `bolt_to_tray`, `bolt_and_nut_to_fixture`; public profile on public pack `d2d6c871` and venue pack `f864e36a` | 0–49 per task per pack | – | – | – | – | – | – | B13b close-look CPU eval, 100 episodes and 300 parts per pack. Both packs: kind + size 299/300 (99.67%), start state 300/300, XY median/p95/max 0.209/1.030/1.712 mm (300/300 <3 mm). Per-call median/p95: public 174.881/220.373 ms, venue 174.549/214.677 ms (not /act latency). Limiting case: M16 nut classified as M12 washer on both packs. Both FK checks passed on the venue pack. |
| Sat 14:36 | 21343f1 | devin/b24-teampolicy | a67a2c5 | bolt_to_tray, bolt_and_nut_to_fixture / venue f864e36a, public profile | 0–3 each | 0/8 | – | 1200 | 0.790 | 1.21 | – | Local CPU engine, real reset JPEGs and live proprioception; no transport in timing. 0 clamps / 9,600 steps; no success Q/limiter. Both tasks: seeds 0–1 had only unclassified parts, seeds 2–3 had no fixture estimate; no motion. Peak RSS includes the engine. |
| Sat 14:53 | 916713a | devin/b24-venue-integration (local) | a67a2c5 | bolt_to_tray, bolt_and_nut_to_fixture / venue f864e36a, public profile | 0–3 each | 1/8 | 1.0 (completed) | 1200 | 14.508 | 1.89 | – | Local B24 + kinematics #15; live wrist on every consumed view and live proprioception throughout. Tray 1/4 (seed 1, 438 steps, no limiting measure reported), fixture 0/4; fixture localized in 6/8 (2 recovered). 0 clamps / 8,838 steps; worst cumulative act 7.12 s. RSS includes engine and software rendering. |
| Sat 14:53 | 916713a | devin/b24-venue-integration (local) | a67a2c5 | bolt_to_tray, bolt_and_nut_to_fixture / venue f864e36a, B33 wider profile | 0–3 each | 0/8 | – | 1200 | 14.562 | 1.87 | – | Same local setup; 0/4 each; fixture localized in 6/8 (4 recovered). 0 clamps / 9,600 steps; worst cumulative act 9.75 s. Organizer-private eval profile not used. |
| Sat 15:13 | 59b77ab | eval (modal A10+A10G) | JobSeekers/rc-policy-weights@a67a2c5 | 31 tasks (public); pack f864e36a | 0-1 | 0/62 | – | – | 7 | n/a | – | B22 first Modal baseline: TeamPolicy (B24) on main, starter weights, public profile; 0/N parts classified (B13b not merged) |
| Sat 15:34 | 14ac2bb | devin/b28-flux-bench | DROID `7305ef6`; base `d540a6a` | B28 real-frame microbenchmark, organiser v3.0 ep 0; budget from practice `a4979fcf` | N/A (no rollout) | – | – | – | 631 FP8r / 854 BF16 | 44.014 FP8r / 50.695 BF16 | – | RTX PRO 6000 compiled, 16-target model call (not HTTP); 47.56 s / 64.37 s projected with JPEG. [Full matrix, failures, and Modal billing](flux_lora_plan.md#measured-benchmark-matrix): $6.31 including staging. |
| Sat 15:38 | 487dba7 | devin/b13b-extra-eval | – | 29 `tools/tasks_extra` tasks (B33 `eval` profile), plus both public tasks (public profile); practice `a4979fcf` | 0–19 extra, 0–49 public per task | – | – | – | – | – | – | B13b CPU wrist-camera override eval. Extra (580 episodes, 1,659 parts): kind+size 1,583/1,659 (95.42%), state 1,586/1,659 (95.60%), XY median/p95/max 0.138/2.249/36.102 mm (1,581/1,659 <3 mm), classifier median/p95 173.900/220.544 ms. Public (100 episodes, 300 parts): 300/300 kind+size and state, XY 0.209/1.030/1.712 mm, classifier 174.765/222.796 ms. Zero box, J1, J3, flange-speed or other stops in both sweeps. Main’s B24 queued zero public arm looks; a separate pilot with the pending clearance fix reached 10/12 looks (two force stops). Earlier `d2d6c871`/`f864e36a` rows are historical. |
| Sat 15:49 | – | devin/b28-flux-bench | DROID `7305ef6` | B28 offline eager, organiser v3.0 ep 0; budget from practice `a4979fcf` | N/A (no rollout) | – | – | – | 1606 FP8r / 1371 BF16 | 73.47 FP8r / 84.31 BF16 | – | RTX PRO 6000, 16-target model call (not HTTP); 120.69 s / 103.11 s projected with JPEG, both over 90 s. Zero Hub calls, network blocked. [Follow-up and pilot](flux_lora_plan.md#offline-eager-follow-up-rtx-pro-6000): two organiser-only B200 attempts stopped at update 0; no checkpoint. |
| Sat 16:17 | – | devin/b28-flux-bench | DROID `7305ef6` | B28 LoRA pilot; organiser v3.0 ep 0–3 only | 42 | – | – | – | – | – | – | 0/25 updates; upstream halo-window experiment hit FlexAttention mask compilation limit and OOM on B200 (116.64 GiB requested, 20.81 GiB free). No loss, update throughput, combined peak, or checkpoint. GPU memory at failure: 157.53 GiB. Estimated ~$0.35 for this attempt; see [pilot](flux_lora_plan.md#organiser-only-pilot-and-proposed-full-run). |
| Sat 16:52 | – | devin/b28-flux-bench | DROID `7305ef6` + private UR12e adapter | B28 B200 LoRA pilot; organiser v3.0 ep 0–3, 32 cached windows | 42 | – | – | – | – | 30.14 | – | 25/25 updates, 1.330 s median steady update, 3.009 windows/s; first/last five mean loss 1.40981/1.24690. Checkpoint saved; no rollout. [Pilot](flux_lora_plan.md#organiser-only-pilot-and-proposed-full-run). |
| Sat 16:57 | 17a909a | devin/b24-safe-survey | a67a2c5 | ARENA v1: 2 public + 29 proxy tasks, both profiles, pack a4979fcf | 0–2 | 12/186 | 1.0 | 387 | 369.6 (worst rep) | – | – | Mean 6.092 all / 5.759 ranked; cumulative /act max 9.599 s. Measure-only: 0 recorded stops, 10 reps over the 150 N force gate (max 921.89 N). No missing episodes. No submission or suite-v2 expansion. |
| Sat 17:01 | – | devin/b28-flux-bench | DROID `7305ef6` + private UR12e adapter step 25 | B28 compiled FP8r checkpoint; offline organiser v3.0 ep 0 | N/A (no rollout) | – | – | – | 641 | 42.02 | – | v13 RTX PRO 6000, 20 model calls; 48.44 s/rep p95 projection with JPEG, 31.13 s load, 233.00 s cold warmup. No Hub calls, no HTTP or rollout. |
| Sat 17:04 | 806baca | devin/candidate-1715 | a67a2c5 | Local replay of ARENA v1: 2 public + 29 proxy tasks, public and eval profiles, pack a4979fcf | 0–2 | 31/186 | 0.971 | 297 (completed) | 0.147 | 2.412 | – | Camera-only with B12 multi-view and tray clearance. Mean 16.005 all / 14.914 ranked; 24/93 public profile, 7/93 eval profile. No protective stops, clamps, or missing episodes; max TCP force 123.786 N (public) and 113.524 N (eval); max cumulative /act 5.225 s. Four completions limited by nut position. Peak RSS includes the engine. Local simulation, not a gate result. |
| Sat 17:18 | `fc73530` | devin/b28-flux-bench | DROID `7305ef6` + mixed UR12e adapter `052f2424` | B28 one-B200 mixed pilot; B23 `4919faa2` + organiser v3.0 ep 0–3; 24:8 cached windows, 3:1 microbatches | 42 | – | – | – | – | 28.61 | – | 25/25 updates, 1.176 s median steady update, 3.401 windows/s, first/last five mean training loss 1.50998/1.15171; held-out and rollout not run for this checkpoint. |
| Sat 17:39 | 2247015 | main@2247015 | a67a2c5 | EngineExchange #114: 2 public + 4 hidden, v13 | judged | 4/8 (public) | 1.000 (completed) | 740 (public, all reps) | 3.6 | 1.0 | 12.13 | Tray 4/4 (97.04); bolt+nut 0/4; all hidden task scores 0. Hidden aggregate: 2 policy timeouts, no per-rep details. No public action clamps or act-budget overruns; safety-stop notes not provided. |
| Sat 17:46 | `8f67dcf` + seed-exclusion follow-up | devin/b28-flux-bench | DROID `7305ef6` + B23 UR12e adapter `d6bd92e` | B28 v13 B200 gate; B23 `4919faa2`, 160 train episodes / 384 cached windows; 64 seed-disjoint holdout episodes | 42 | – | – | – | – | 28.44 | – | 400/400 updates; 0.994 s/update, 4.026 windows/s steady medians; first/last 25 training means 1.24647/0.14780. Holdout means (steps 25/100/200/300/400) 1.22886/0.45761/0.23930/0.17911/0.16805. No rollout. |
| Sat 17:54 | `ab48833` | devin/b28-flux-bench | DROID `7305ef6` + B23 UR12e adapter `d6bd92e` | B28 compiled FP8r checkpoint; offline organiser v3.0 ep 0 | N/A (no rollout) | – | – | – | 627 | 42.03 | – | v13 RTX PRO 6000; 47.35 s/rep p95 projection with JPEG and without runner overhead; 31.15 s load + 224.43 s warmup. Finite 32×7 plans, network blocked, zero Hub calls. |
| Sat 18:04 | `8593ac6` | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `bolt_to_tray`, public profile, pack `a4979fcf` | 0 | 0/1 | – | 1088 | 932.0 | 110.77 shared | 263.66 | Camera-only + proprio, v13 RTX PRO 6000. 0 stops or clamps, measured /act 59.203 s over 68 returned calls; 60.0 s budget exhausted on next call. |
| Sat 18:04 | `8593ac6` | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m16_to_tray`, public profile, pack `a4979fcf` | 0 | 0/1 | – | 1152 | 900.5 | 110.77 shared | 286.16 | 0 stops or clamps, measured /act 59.619 s over 72 returned calls; 60.0 s budget exhausted on next call. |
| Sat 18:04 | `8593ac6` | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m24_to_tray`, public profile, pack `a4979fcf` | 0 | 0/1 | – | 848 | 1174.6 | 110.77 shared | 231.81 | 0 stops or clamps, measured /act 59.221 s over 53 returned calls; 60.0 s budget exhausted on next call. Shared engine+policy peak includes render memory (71.54 GiB GPU); 31.80 s load + 241.16 s warmup once. Force was measured, not enforced; all three exceeded 150 N. |
| Sat 18:07 | `294c85f` | devin/b28-flux-bench | B23 UR12e adapter `c2108365` | Two-B200 warm-start validation, B23 + organiser 1,949-window cache; unchanged 64-window holdout | 42 | – | – | – | – | 64.80 | – | Steps 401–403 with fresh optimizer and gate normalization. Training loss 2.95196 / 3.62034 / 3.53935; holdout mean 0.19169, median 0.14892. Adapter-only export; not a standalone submission. |
| Sat 18:01 | e469e34 | devin/b08-main-bolt-nut | – | Privileged `ex_bolt_m{16,24,30}_to_hole`; public profile; pack `a4979fcf` | 0–19 per size | 51/60 | 0.660 | 349 (completed) | – | – | – | B08 main port: M16 16/20, M24 17/20, M30 18/20; 0 stops and 0 reps ≥150 N; peak 110.717 N and 0.246 m/s flange. hajuj CPU app `ap-0HGxyQt9PInVSHDdJyNHLz`, 239.363 worker-s in calls (274.800 process CPU-s). |
| Sat 18:07 | a1807f9 | devin/b08-main-bolt-nut | a67a2c5 | Camera-only `bolt_and_nut_to_fixture`; public profile; pack `a4979fcf` | 0–19 | 4/20 | 0.630 (completed) | 783.5 (completed) | 245.8 | – | – | 14/20 scored, mean 19.14 points; 6 TCP-force and 2 front-plane stops; 6 reps ≥150 N, max 185.936 N and 0.379 m/s flange. No clamps, max cumulative /act 5.437 s. hajuj A10/A10G app `ap-jtWcw6MQ6OOeny5VKcFTPi`: 530.317 worker-s, estimated ~$0.19 GPU+CPU in calls, not billed cost. |
| Sat 18:09 | 0273852 | devin/b08-main-bolt-nut | a67a2c5 | Camera-only `bolt_and_nut_to_fixture`; public profile; pack `a4979fcf` | 0–5 | 0/6 | – | – | 323.0 | – | – | Instrumented repeat of the same policy; 4/6 scored, mean 5.00 points. Two force stops (bolt retreat, nut-topple transit) and two front-plane stops (nut pregrasp transit); 2 reps ≥150 N, max 185.936 N and 0.379 m/s flange. No clamps, max cumulative /act 5.194 s. hajuj A10 app `ap-ym1flUqYMQ5QGjDjA19VN2`: 152.363 worker-s, estimated ~$0.05 GPU+CPU in calls, not billed cost. |
| Sat 18:15 | 545617e | devin/b08-main-bolt-nut | a67a2c5 | Camera-only `bolt_and_nut_to_fixture`; public profile; pack `a4979fcf` | 0 | 0/1 | – | 573 (stopped) | 327.8 | – | – | Local CPU replay of the revised approach: 7.50 points, 1 TCP-force stop (165.713 N at step 573, during bolt retreat), 1 rep ≥150 N, 0 clamps, 2.685 s /act. The matching hajuj sweep `ap-znGDdxyfFKx5dMihaUvDYD` was stopped with no running containers and returned 20 `RemoteError('')` records, no usable episodes or worker timings. |
| Sat 18:07 | B18 | devin/b18-goal-home-q | – | pack a4979fcf: 2 public + 29 extra, public profile (4 rooms) and B33 eval (2 seed-drawn rooms) | public 0; eval 0–1 | – | – | – | – | – | – | With GT fixture pose, replacing the stale offline goal camera pose with HOME_Q raised exact bore/pocket match from 2/124 to 92/124 (public) and 0/62 to 46/62 (eval). No remaining false positives. TeamPolicy already used HOME_Q; not a manipulation rollout. |
| Sat 18:16 | `77312b6` | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `bolt_to_tray`, public profile, pack `a4979fcf` | 1 | 0/1 | – | 1104 | 876.9 | 111.26 shared | 372.05 | 0 stops or clamps; 59.506 s across 69 returned /act calls, 60.0 s budget exhausted. Camera-only + proprio, v13 RTX PRO 6000. Shared engine+policy peak includes 71.88 GiB GPU; 30.31 s load + 247.27 s warmup once. |
| Sat 18:16 | `77312b6` | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m16_to_tray`, public profile, pack `a4979fcf` | 1 | 0/1 | – | 864 | 1082.1 | 111.26 shared | 395.49 | 0 stops or clamps; 58.974 s across 54 returned /act calls, 60.0 s budget exhausted. |
| Sat 18:16 | `77312b6` | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m24_to_tray`, public profile, pack `a4979fcf` | 1 | 0/1 | – | 896 | 1092.2 | 111.26 shared | 434.06 | 0 stops or clamps; 59.394 s across 56 returned /act calls, 60.0 s budget exhausted. All three reps exceeded 150 N in measure-only mode; event counts were not retained. |
| Sat 18:29 | `79f360e` + B28 retry probe | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `bolt_to_tray`, public profile, pack `a4979fcf` | 0 | 0/1 | – | 520 | 420.9 | 110.66 shared | 0 points | 2 denoising steps; 12.953 s cumulative /act; 1 TCP force event and protective stop at 151.68 N; 0 clamps. Modal `ap-Y18OezyxgDDnzHIKfojmaB`. |
| Sat 18:29 | `79f360e` + B28 retry probe | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `bolt_to_tray`, public profile, pack `a4979fcf` | 1 | 0/1 | – | 1080 | 526.6 | 110.66 shared | 0 points | 2 denoising steps; 28.015 s cumulative /act; 1 TCP force event and protective stop at 168.00 N; 0 clamps. Modal `ap-Y18OezyxgDDnzHIKfojmaB`. |
| Sat 18:29 | `79f360e` + B28 retry probe | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m16_to_tray`, public profile, pack `a4979fcf` | 0 | 0/1 | – | 669 | 567.4 | 110.66 shared | 0 points | 2 denoising steps; 18.458 s cumulative /act; 1 TCP force event and protective stop at 151.29 N; 0 clamps. Modal `ap-Y18OezyxgDDnzHIKfojmaB`. |
| Sat 18:29 | `79f360e` + B28 retry probe | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m16_to_tray`, public profile, pack `a4979fcf` | 1 | 0/1 | – | 460 | 477.3 | 110.66 shared | 0 points | 2 denoising steps; 11.946 s cumulative /act; 1 TCP force event and protective stop at 154.80 N; 0 clamps. Modal `ap-Y18OezyxgDDnzHIKfojmaB`. |
| Sat 18:29 | `79f360e` + B28 retry probe | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m24_to_tray`, public profile, pack `a4979fcf` | 0 | 0/1 | – | 328 | 466.9 | 110.66 shared | 0 points | 2 denoising steps; 8.488 s cumulative /act; 1 TCP force event and protective stop at 162.98 N; 0 clamps. Modal `ap-Y18OezyxgDDnzHIKfojmaB`. |
| Sat 18:29 | `79f360e` + B28 retry probe | devin/b28-flux-bench | B23 UR12e adapter `d6bd92e` compiled FP8r | `ex_bolt_m24_to_tray`, public profile, pack `a4979fcf` | 1 | 0/1 | – | 232 | 540.5 | 110.66 shared | 0 points | 2 denoising steps; 6.325 s cumulative /act; 1 TCP force event and protective stop at 241.25 N; 0 clamps. Modal `ap-Y18OezyxgDDnzHIKfojmaB`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 flux | `bolt_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 1200 | 441.7 | 110.86 shared | 0.00 pts | 15.729 s /act; 0.00 N peak; 0 >150 N events; no stop; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 flux | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 427.9 | 110.86 shared | 0.00 pts | 15.400 s /act; 0.00 N peak; 0 >150 N events; no stop; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 111 | 427.8 | 110.86 shared | 0.00 pts | 1.621 s /act; 156.24 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 505 | 424.3 | 110.86 shared | 0.00 pts | 6.449 s /act; 164.15 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 1200 | 432.0 | 110.86 shared | 0.00 pts | 15.326 s /act; 0.00 N peak; 0 >150 N events; no stop; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 987 | 413.1 | 110.86 shared | 0.00 pts | 12.384 s /act; 162.19 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 hybrid | `bolt_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 126 | 565.7 | 110.86 shared | 0.00 pts | 1.133 s /act; 150.02 N peak; 1 >150 N events; tcp_force_n stop; 64 FLUX steps; no recorded handoff; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 hybrid | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 446.0 | 110.86 shared | 0.00 pts | 14.552 s /act; 0.00 N peak; 0 >150 N events; no stop; 1088 FLUX steps; no recorded handoff; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 347 | 496.2 | 110.86 shared | 92.90 pts | 3.519 s /act; 54.89 N peak; 0 >150 N events; no stop; 104 FLUX steps; handoff at 192 (no_free_space_action); Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 424.5 | 110.86 shared | 0.10 pts | 12.476 s /act; 90.38 N peak; 0 >150 N events; no stop; 871 FLUX steps; handoff at 1013 (no_free_space_action); Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 343 | 409.8 | 110.86 shared | 93.07 pts | 2.691 s /act; 1.89 N peak; 0 >150 N events; no stop; 101 FLUX steps; handoff at 189 (no_free_space_action); Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 probe | devin/b28-flux-bench | 2c6a8c1 hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 442.2 | 110.86 shared | 0.00 pts | 15.872 s /act; 0.00 N peak; 0 >150 N events; no stop; 1072 FLUX steps; no recorded handoff; Modal `ap-D8y9xgtITCOW9u4DMg02y6`. |
| Sat 20:10 | B28 contact continuation | devin/b28-flux-bench | 11ae3baa5910156084e615dce3abec23dae8c785 | Step 900: unchanged B23 + organiser training cache; matched 64-window holdout | 42 | – | – | – | – | 65.07 train | – | Two B200s; first/last 25 mean losses 0.84313/0.38790 across steps 701–900. Holdout mean 0.13963, median 0.11920. |
| Sat 20:24 | B28 contact continuation | devin/b28-flux-bench | 04cf9190be6c754b989cfa03532ff9ff833fe0c9 | Step 1100: unchanged B23 + organiser training cache; matched 64-window holdout | 42 | – | – | – | – | 65.73 train | – | Two B200s; first/last 25 mean losses 0.60538/0.34941 across steps 901–1100. Holdout mean 0.12911, median 0.10168. Modal `ap-bwRmzTDwDWokJlzkikiovZ`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 flux | `bolt_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 490 | 422.6 | 110.86 shared | 0.00 pts | 6.643 s /act; 167.72 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 flux | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 441.5 | 110.86 shared | 0.00 pts | 15.592 s /act; 0.00 N peak; 0 >150 N events; no stop; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 638 | 439.0 | 110.86 shared | 0.00 pts | 8.213 s /act; 174.30 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 126 | 430.2 | 110.86 shared | 0.00 pts | 1.672 s /act; 153.12 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 350 | 412.5 | 110.86 shared | 0.00 pts | 6.359 s /act; 269.00 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 158 | 402.5 | 110.86 shared | 0.00 pts | 1.996 s /act; 176.04 N peak; 1 >150 N events; tcp_force_n stop; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 hybrid | `bolt_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 126 | 561.3 | 110.86 shared | 0.00 pts | 1.132 s /act; 159.07 N peak; 1 >150 N events; tcp_force_n stop; no recorded handoff; Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 hybrid | `bolt_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 524 | 447.4 | 110.86 shared | 86.95 pts | 4.174 s /act; 112.18 N peak; 0 >150 N events; no stop; handoff at 400 (approach_timeout); Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 327 | 416.5 | 110.86 shared | 93.76 pts | 1.606 s /act; 54.58 N peak; 0 >150 N events; no stop; handoff at 166 (planned_contact_margin); Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 607 | 426.5 | 110.86 shared | 84.83 pts | 4.178 s /act; 86.03 N peak; 0 >150 N events; no stop; handoff at 400 (approach_timeout); Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 359 | 449.2 | 110.86 shared | 92.41 pts | 2.011 s /act; 1.74 N peak; 0 >150 N events; no stop; handoff at 198 (planned_contact_margin); Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:32 | B28 probe | devin/b28-flux-bench | 04cf919 hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 619 | 413.1 | 110.86 shared | 84.55 pts | 4.111 s /act; 3.73 N peak; 0 >150 N events; no stop; handoff at 400 (approach_timeout); Modal `ap-Tgxceg5G2QbLABYnaSWzGN`. |
| Sat 20:39 | B28 contact continuation | devin/b28-flux-bench | d45a3b1553045d81ad286895a57a762a6718d986 | Step 1300: 1,787 force-filtered B23 + organiser windows; matched 64-window holdout | 42 | – | – | – | – | 66.76 train | – | Two B200s; first/last 25 mean losses 0.38006/0.21805 across steps 1101–1300. Holdout mean 0.11155, median 0.08730 with unchanged normalization. Modal `ap-wiCVEZICDoty4u45PywJLO`. |
| Sat 20:44 | B28 contact continuation | devin/b28-flux-bench | 95e35e202c83f6b93b3c285d7eda70b1b8b5b848 | Step 1500: 1,787 force-filtered B23 + organiser windows; matched 64-window holdout | 42 | – | – | – | – | 64.32 train | – | Two B200s; first/last 25 mean losses 0.22976/0.22619 across steps 1301–1500. Holdout mean 0.09688, median 0.07453 with unchanged normalization. Modal `ap-FsqwC3VcXiJjfIyXZ9J7tb`. |
| Sat 21:02 | B28 contact continuation | devin/b28-flux-bench | 2cbbb40e2a5936dec4076c97995cfaa1778b1437 | Step 1700: 1,787 force-filtered B23 + organiser windows; matched 64-window holdout | 42 | – | – | – | – | 65.31 train | – | Two B200s; first/last 25 mean losses 0.32250/0.18205. Holdout mean 0.09273, median 0.07424 with unchanged normalization. Modal `ap-KQJds8KHhZABfN1tTL5edc`. |
| Sat 21:02 | B28 contact continuation | devin/b28-flux-bench | f789c79887f003dfea9908a09e5e369e657d1545 | Step 1900: 1,787 force-filtered B23 + organiser windows; matched 64-window holdout | 42 | – | – | – | – | 67.41 train | – | Two B200s; first/last 25 mean losses 0.19235/0.13765. Holdout mean 0.08170441, median 0.06865 with unchanged normalization. Modal `ap-Z9uB1AhTgSJnwI8WM6Oe8d`. |
| Sat 21:02 | B28 contact continuation | devin/b28-flux-bench | 3bd049b1ec63a50c97c6e052871c3c2147c41336 | Step 2100: 1,787 force-filtered B23 + organiser windows; matched 64-window holdout | 42 | – | – | – | – | 67.31 train | – | Two B200s; first/last 25 mean losses 0.16719/0.21130. Holdout mean 0.08170327, median 0.06773 with unchanged normalization. Modal `ap-GcCSoJOBInkDRg98Xbzqgc`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b flux | `bolt_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 355 | 422.8 | 110.68 shared | 0.00 pts | 4.900 s /act; 150.22 N peak; 1 events >150 N; TCP-force stop; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b flux | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 413.2 | 110.68 shared | 0.00 pts | 15.194 s /act; 0.00 N peak; 0 events >150 N; no stop; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 973 | 412.8 | 110.68 shared | 0.00 pts | 13.203 s /act; 179.29 N peak; 1 events >150 N; TCP-force stop; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 419.2 | 110.68 shared | 0.00 pts | 17.713 s /act; 49.47 N peak; 0 events >150 N; no stop; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 1066 | 411.5 | 110.68 shared | 0.00 pts | 13.570 s /act; 178.64 N peak; 1 events >150 N; TCP-force stop; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 400.1 | 110.68 shared | 0.00 pts | 14.965 s /act; 69.06 N peak; 0 events >150 N; no stop; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b hybrid | `bolt_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 249 | 118.0 | 110.68 shared | 97.69 pts | 0.376 s /act; 6.39 N peak; 0 events >150 N; no stop; handoff 76 (contact_margin); 0 learned actions; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b hybrid | `bolt_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 347 | 125.0 | 110.68 shared | 92.90 pts | 1.164 s /act; 111.90 N peak; 0 events >150 N; no stop; handoff 158 (planned_contact_margin); 9 learned actions; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 241 | 122.0 | 110.68 shared | 98.16 pts | 0.763 s /act; 54.59 N peak; 0 events >150 N; no stop; handoff 94 (planned_contact_margin); 6 learned actions; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 342 | 173.2 | 110.68 shared | 93.11 pts | 0.836 s /act; 86.03 N peak; 0 events >150 N; no stop; handoff 170 (contact_margin); 0 learned actions; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 235 | 44.6 | 110.68 shared | 98.52 pts | 0.238 s /act; 1.74 N peak; 0 events >150 N; no stop; handoff 88 (contact_margin); 0 learned actions; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:08 | B28 probe | devin/b28-flux-bench | 3bd049b hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 399 | 166.0 | 110.68 shared | 90.89 pts | 0.833 s /act; 3.70 N peak; 0 events >150 N; no stop; handoff 166 (contact_margin); 0 learned actions; Modal `ap-JlMUQfAJXoByki8SGtSA8I`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 flux | `bolt_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 265 | 446.3 | 110.99 shared | 0.00 pts | 3.886 s /act; 152.19 N peak; 1 events >150 N; TCP-force stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 flux | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 449.9 | 110.99 shared | 0.00 pts | 16.397 s /act; 101.77 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 93 | 417.4 | 110.99 shared | 0.00 pts | 1.239 s /act; 171.15 N peak; 1 events >150 N; TCP-force stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 flux | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 873 | 428.0 | 110.99 shared | 0.00 pts | 11.748 s /act; 166.95 N peak; 1 events >150 N; TCP-force stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 0/1 | 0.00 | 745 | 430.9 | 110.99 shared | 0.00 pts | 10.160 s /act; 151.60 N peak; 1 events >150 N; TCP-force stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 flux | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 425 | 422.2 | 110.99 shared | 0.00 pts | 5.864 s /act; 155.71 N peak; 1 events >150 N; TCP-force stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 hybrid | `bolt_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 251 | 137.9 | 110.99 shared | 97.57 pts | 0.463 s /act; 4.92 N peak; 0 events >150 N; no stop; handoff 76 (contact_margin); 0 learned actions; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 hybrid | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 4.0 | 110.99 shared | 0.00 pts | 3.331 s /act; 113.36 N peak; 0 events >150 N; no stop; handoff 157 (planned_contact_margin); 8 learned actions; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 238 | 142.7 | 110.99 shared | 98.34 pts | 0.811 s /act; 54.59 N peak; 0 events >150 N; no stop; handoff 92 (planned_contact_margin); 4 learned actions; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 hybrid | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 342 | 191.6 | 110.99 shared | 93.11 pts | 0.927 s /act; 86.03 N peak; 0 events >150 N; no stop; handoff 170 (contact_margin); 0 learned actions; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 235 | 147.3 | 110.99 shared | 98.52 pts | 0.440 s /act; 1.75 N peak; 0 events >150 N; no stop; handoff 88 (contact_margin); 0 learned actions; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | a8961a1 hybrid | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 399 | 190.2 | 110.99 shared | 90.89 pts | 0.972 s /act; 3.70 N peak; 0 events >150 N; no stop; handoff 166 (contact_margin); 0 learned actions; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | – scripted | `bolt_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 251 | 113.8 | 110.99 shared | 97.57 pts | 0.405 s /act; 4.92 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | – scripted | `bolt_to_tray`, public, `a4979fcf` | 1 | 0/1 | 0.00 | 1200 | 4.0 | 110.99 shared | 0.00 pts | 2.978 s /act; 113.33 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | – scripted | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 234 | 130.5 | 110.99 shared | 98.58 pts | 0.381 s /act; 54.59 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | – scripted | `ex_bolt_m16_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 342 | 222.7 | 110.99 shared | 93.11 pts | 1.076 s /act; 86.03 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | – scripted | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 0 | 1/1 | 1.00 | 235 | 151.9 | 110.99 shared | 98.52 pts | 0.436 s /act; 1.75 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 21:43 | 28e6319 | devin/b28-flux-bench | – scripted | `ex_bolt_m24_to_tray`, public, `a4979fcf` | 1 | 1/1 | 1.00 | 399 | 180.0 | 110.99 shared | 90.89 pts | 0.976 s /act; 3.70 N peak; 0 events >150 N; no stop; Modal `ap-KuxTGy6Vfgdiwri8ZWfWoD`. |
| Sat 18:17 | B18 | devin/b18-goal-pockets | – | pack a4979fcf: 2 public + 29 extra, public profile (4 rooms) and held-out B33 eval (2 seed-drawn rooms) | public 0; eval 0–1 | – | – | – | – | – | – | With GT fixture pose, geometry-aware nut and washer sampling improved exact bore/pocket match from 92/124 to 124/124 (public) and 46/62 to 59/62 (eval), no false positives. Three eval misses were M30 pockets clipped by the wrist image. PR #7 thresholds alone: 120/124 and 57/62; no gain on top of this change. Not a manipulation rollout. |
| Sat 18:13 | d6f572b | devin/force-outliers | 033650d | Local v13: 2 public + 29 proxy tasks, both profiles, pack a4979fcf | 0–2 | 31/186 | 0.997 (completed) | 297 (completed) | 963.3 (worst rep) | 3.149 (process RSS) | – | Same completions, 16.116 mean points, zero stops/clamps, 123.786 N max and 0/186 at or above 150 N as the matched unpatched baseline 7eb80ff. All six targeted force-outlier replays below 150 N (max 95.81 N, five completions vs zero unpatched). |
| Sat 18:32 | bac5e23 | devin/b08-main-bolt-nut | – | Privileged `ex_bolt_m{16,24,30}_to_hole`; public profile; pack `a4979fcf` | 0–19 per size | 51/60 | 0.684 | 349 (completed) | – | – | – | Hajuj `ap-xJCX5FWJ7433gqPtuFeLKy`: M16 16/20, M24 17/20, M30 18/20; no protective stops, reps ≥150 N, or clamps; peak TCP force 110.661 N; 259.678 CPU worker-s (~$0.003 estimated inside calls). |
| Sat 18:33 | bac5e23 | devin/b08-main-bolt-nut | a67a2c5 | Camera-only `bolt_and_nut_to_fixture`; public profile; pack `a4979fcf` | 0–19 | 7/20 | 0.530 | 731 (completed) | 428.0 (worst rep) | – | – | Hajuj `ap-e7CucATVfClIx8rBN65grR`: 16/20 scored (>0), mean 30.05 pts; zero protective stops and reps ≥150 N; peak TCP force 30.794 N and flange speed 0.438 m/s. 633.612 GPU worker-s (~$0.22 estimated GPU + CPU inside calls); max cumulative /act 8.765 s. |
| Sat 18:38 | 70d9099 | devin/b08-main-bolt-nut | – | Privileged `ex_bolt_m{16,24,30}_to_hole`; public profile; pack `a4979fcf` | 0–19 per size | 51/60 | 0.676 | 349 (completed) | – | – | – | Final review-fix confirmation, hajuj `ap-poIija9RJ68FFuJ7xy8RXI`: M16 16/20, M24 17/20, M30 18/20; zero protective stops, reps ≥150 N, or clamps; peak TCP force 110.661 N; 257.886 CPU worker-s (~$0.0034 estimated inside calls). |
| Sat 18:40 | 70d9099 | devin/b08-main-bolt-nut | a67a2c5 | Camera-only `bolt_and_nut_to_fixture`; public profile; pack `a4979fcf` | 0–19 | 7/20 | 0.530 | 731 (completed) | 427.8 (worst rep) | – | – | Final review-fix confirmation, hajuj `ap-wCSmErepxYOXGaZG1Vu8Rc`: 16/20 scored (>0), mean 30.05 pts; zero protective stops and reps ≥150 N; peak TCP force 30.794 N and flange speed 0.438 m/s. 609.506 GPU worker-s (~$0.218 estimated GPU + CPU inside calls); max cumulative /act 6.484 s. |
| Sat 19:11 | 6d8dd84 | main@6d8dd84 (sub-1902) | 033650d | EngineExchange #134: 2 public + 4 hidden, v13 | judged | 3/8 (public) | 1.000 (completed) | 1200 (public) | 3.9 | 6.6 | 10.62 | Tray 3/4 (72.27; rep 4 missed at 1,200), assembly 0/4 (3.75), hidden 5.95/0/0/0. Zero public clamps and zero public or hidden abnormal endings; safety-stop notes absent. Arena v2 23.11 vs banked 7.96 did not carry over: #114 remains best at 12.13. |
| Sat 19:46 | d2b77be | arch/scene-cand@d2b77be | c5bf134 | Arena v2 learned: 2 public + 29 proxy tasks, both profiles, pack a4979fcf | 0–2 | 106/186 | 0.901 | 247 | 3.28 (judged probe) | 4.287 (judged probe) | – | Ranked 53.46 (103/180), below `90916cd` at 55.47. Public 3/6 at 54.55; 0 stops, 0 clamps, 0/186 at ≥150 N (92.08 N max), max /act 8.202 s/rep, four policy timeouts. Judged v13: six loads 9.875–10.894 s; cold first /act 113.68–128.04 ms. Gate FAIL at local pytest; selftest, EE probe and judged image PASS. |
| Sat 20:15 | 624700f | arena/scene-b08 | c5bf134 | Arena v2 learned: 2 public + 29 proxy tasks, both profiles, pack a4979fcf | 0–2 | 117/186 | 0.864 | 299 | 424.8 (worst rep); 3.11 (judged probe) | 4.278 (judged probe) | – | Ranked 56.74 vs B41 55.47 and banked 7.96 (paired Δ vs banked +48.69 [44.78, 52.62]); public 3/6 at 52.07 vs B41 54.37. Zero stops, clamps, policy failures or reps ≥150 N; peak 92.08 N, max cumulative /act 5.527 s. Patched learned gate PASS; exact-pin local pytest 924 passed, pinned selftest ALL PASS; six judged loads max 11.27 s. Hajuj public ap-upEWPfMvN4s0aW5z9iwqzK, eval ap-XDsmpM5hvxPBGdOsKMnMfv, judged ap-oWptesjcZpiqSj3o6Y7v0M. Suite 3562.6 worker-s; $2.24 planned, excluding probe. |
| 2026-11-28 20:39 | #145 | `2f5b2893136239edf34bffa34f0386064a2ae529` (PR #58, tag sub-2039) | JobSeekers/rc-policy-weights@c5bf1347983bb2f64cca7b5d9370902bb5440f25 | official **30.30**; bolt_to_tray 100.2, bolt_and_nut_to_fixture 0; hidden 7.5/0/87.29/0; 0 timeouts; load 7.0 s; 4.5 GiB; act p95 43.7 ms | Arena v2 58.54 (124/186) |
| Sat 21:02 | dfadc35 | arena/sean-act-v2 (on main 6d8dd84) | JobSeekers/rc-act-sean-v2@97ea18c5 | ARENA v2 learned: 31 tasks, public and eval profiles, pack a4979fcf | 0–2 | 2/186 | 1.000 (2 completions) | 152.5 (completed) | 41.5 (worst suite rep); 44.3 (judged HTTP) | 6.321 (judged CPU+GPU peak) | — | B43 NO PROMOTE: ranked 0.862 vs 7.961 banked, 2 protective stops, 6 reps ≥150 N (peak 1,098.6 N), 0 clamped reps. Suite max /act 4.705 s/rep; offline v13 GPU test projects 34.814 s/1,200 steps vs 60 s. CPU test projects 113.192 s. |
| 2026-11-28 21:41 | #156 | `7f2acfce9f85d4d88eff0464bcc708db090416d3` (tag sub-2141) | JobSeekers/rc-policy-weights@c5bf1347983bb2f64cca7b5d9370902bb5440f25 | official **50.22**; bolt_to_tray 100.2, bolt_and_nut_to_fixture 42.65; hidden 5.95/0/87.29/79.34; 1 hidden policy_timeout; load 7.0 s; 4.5 GiB; act p95 6.5 ms | Arena v2 60.28 (141/186); 10-seed public 67.51, 0 stops |
| 2026-11-28 22:43 | #173 | `a61d3af2a2b8ced7a249151b972292750e9a838b` (tag sub-2243) | JobSeekers/rc-policy-weights@c5bf1347983bb2f64cca7b5d9370902bb5440f25 | official **67.95** (engine-v2, rules v8): bolt_to_tray 101.84 (4/4), bolt_and_nut_to_fixture 61.93 (84.65/76.28/7.50/79.29), hidden 78.30/0/98.67/76.25; all reps ended normally; 4.5 GiB; /act p50/p95 3/17 ms | scene-v3-bolt-5 (ScenePolicy); arena learned ranked 75.21, 10-seed public 83.31, 0 stops, 0 reps ≥150 N |
| 2026-11-28 23:44 | #186 | `da204bf1d2d92379412c77c06f4f85809536a8e7` (tag sub-2344) | JobSeekers/rc-policy-weights@c5bf1347983bb2f64cca7b5d9370902bb5440f25 | official **85.62** (engine-v2, rules v8): bolt_to_tray 101.84 (4/4), bolt_and_nut_to_fixture 61.93 (84.65/76.28/7.50/79.29), hidden 78.30/94.25/98.67/76.25; all reps ended normally; 4.4 GiB; /act p50/p95 3/18 ms | scene-v3-bolt-7 (+ standing in tray); arena learned ranked 89.42, 10-seed public 83.30, 0 stops, 0 reps ≥150 N |
| 2026-11-29 01:44 | #213 | `41e0f944d5482868ed6e8767ff67a76d6edd23b1` (tag sub-0144) | JobSeekers/rc-policy-weights@c5bf1347983bb2f64cca7b5d9370902bb5440f25 | official **87.98**, scored 01:48, submitted by `salazar_victor` (Ricktho): bolt_to_tray 101.84 (4/4), bolt_and_nut_to_fixture 78.05 (4/4), hidden 78.30/94.25/98.67/78.08; mean public Q 0.819, median public steps 359; 4.4 GiB; /act p50/p95 4.3/101.0 ms | #69 + #67 combo, lean recovery and tray release; Arena ranked 89.30, public 10-seed 89.94 (20/20); PR #68 contact FAIL (13/100 over, 75.47 N finger/table) |

### B43 — step-32,000 ARENA v2 gate

| When (London) | Code | Weights | Suite | Seeds | Completed | Mean Q | Median completed steps | Worst-rep /act p95 | Peak memory | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| Sat 22:01 | arena/sean-act-v2@dfadc35 (on 6d8dd84) | JobSeekers/rc-act-sean-v2@92ebdf17136c66a7297bec832e90a762f0b3855b | ARENA v2, 31 tasks, pack a4979fcf, public + eval | 0–2 | 4/186 (4 public, 0 eval) | 1.000 (4 completions) | 153 | 42.2 ms | Not measured | **NO PROMOTE:** 1.325 ranked vs 7.961 banked; 136 protective stops, 175 reps ≥150 N (peak 1,511.8 N), 0 clamped reps. Max /act 14.254 s/rep. Both banked safety counts were zero. No phase label in peak telemetry: 112/175 peaks had closed jaw and closed target (<0.2), 21 open/open (≥0.8), 21 open→close command, 7 closed→open command, 14 mixed. This is a gripper-state breakdown, not phase attribution. |
| Sat 23:13 | arena/sean-act-v2@dfadc35 (on 6d8dd84) | JobSeekers/rc-act-sean-v2@a620dbcf64137f61c7ba8044483e256446dd819b | v13-learned pre-check, pack a4979fcf, public `bolt_to_tray` and `bolt_and_nut_to_fixture` | 0–2 | 1/6 | 1.000 | 325 | 46.6 ms | Not measured | **No full gate:** 1 TCP-speed protective stop, 5 reps ≥150 N (peak 829.6 N), 0 clamped reps; max /act 3.4 s/rep. |

### B28 — step-3900 waypoint/FLUX vs scripted ScenePolicy

22:24 London, public-profile simulation, seeds 0–9 on both public tasks for each variant. Controller `arch/scene-cand@2aa5fd7`, reader weights `JobSeekers/rc-policy-weights@c5bf1347983bb2f64cca7b5d9370902bb5440f25`, FLUX LoRA step 3900 `JobSeekers/flux-droid-ur12e-lora@e37ce3574eb342dca99fe996390f2cc61a621c07`, eval code `36b49f2`. Both ScenePolicy readers loaded in both arms; no fallback. Camera-only, force enforcement, 60 s /act budget, 60 mm / 250 mm learned guards, 0.25 m/s planned flange limit for waypoint and learned motion, two denoising steps, at most 16 actions per reply.

| Public task | Variant | Complete | Points (sum) | Stops | Reps ≥150 N | Peak N | Learned actions | Waypoint actions | Max /act s | Worst-rep p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bolt_to_tray | Waypoint/FLUX | 10/10 | 978.515 | 0 | 0 | 83.852 | 60 | 364 | 0.827 | 484.6 |
| bolt_to_tray | Scripted | 10/10 | 1,005.277 | 0 | 0 | 83.761 | 0 | 0 | 0.242 | 112.6 |
| bolt_and_nut_to_fixture | Waypoint/FLUX | 7/10 | 579.688 | 0 | 0 | 28.937 | 148 | 327 | 3.964 | 148.4 |
| bolt_and_nut_to_fixture | Scripted | 7/10 | 580.472 | 0 | 0 | 31.721 | 0 | 0 | 3.034 | 114.5 |

Paired points are hybrid minus scripted. The overall two-sided Student-t 95% interval uses ten seed-blocked means (average the two task differences within each seed).

| Seed | Tray Δ | Fixture Δ | Tray learned | Fixture learned |
|---:|---:|---:|---:|---:|
| 0 | −3.351842 | −0.381926 | 7 | 7 |
| 1 | −2.630344 | −0.384854 | 7 | 7 |
| 2 | −2.326608 | +0.613607 | 4 | 7 |
| 3 | −3.379965 | 0 | 12 | 32 |
| 4 | −2.488205 | −0.325201 | 5 | 7 |
| 5 | −3.493343 | −1.716507 | 7 | 9 |
| 6 | −2.783012 | 0 | 0 | 32 |
| 7 | −2.758936 | +0.868812 | 7 | 9 |
| 8 | 0 | 0 | 0 | 32 |
| 9 | −3.549824 | +0.541737 | 11 | 6 |
| **Mean [95% CI]** | **−2.676 [−3.420, −1.933]** | **−0.078 [−0.596, +0.439]** | **60 total** | **148 total** |

**NO PROMOTION:** Both variants completed 17/20 with zero protective stops and zero reps at or above 150 N. Overall paired mean **−1.377 points/rep [−1.868, −0.887]**. This comparison measures the whole waypoint/FLUX change, not FLUX in isolation. The same three fixture seeds (3, 6, 8) failed to complete in either arm. FLUX loaded/warmed in 27.04/142.14 s; peaks were 110.99 GiB combined and 43.52 GiB GPU (one RTX PRO 6000); zero FLUX inference errors. Trajectories: `~/.local/rc-b28-continuation/contact-watcher/step-3900-at-4700-waypoint-trajectories.json.gz`.

| Modal app (matteo-marelli122) | Purpose | Posted USD at report |
|---|---|---:|
| ap-M0VzIXEA5t46n2pPhsBLzO | Train 4300→4500 | 0.95525 |
| ap-uqYWPpyTiT97oNEDIbaONZ | Publish 4500 | 0.00233 |
| ap-yFNO6viHau2RPqUPimUvbm | Holdout 4500 (0.05365211 mean) | 0.08519 |
| ap-Pa16dp7DyXxg1IS0vLNXvf | Detached train 4500→4700 | — |
| ap-RHZId6BB85f0vT1cm42wb1 | Publish 4700 | 0.00311 |
| ap-5S7KZuBAOCpXBceti7Bo4o | Holdout 4700 (0.05435716 mean) | 0.09124 |
| ap-oCBITICppUHZdppSrFOmoe | Waypoint launch rejected before GPU rollout | No posted charge shown |
| ap-89LQasQtxuPKTIaOt96eu6 | Detached train 4700→4900 | 0.89334 |
| ap-wHzAI6uefGf3Nm2pEfXiCx | Publish 4900 | 0.00311 |
| ap-MjC4ZlQVEFD5uzaOqoeNJP | Holdout 4900 | 0.06347 |
| ap-WLDRTyBw7kPgERddToarCp | Detached train 4900→5100, started | No posted charge shown |
| ap-oRArUqO7wofUlAKsjcICIs | Completed paired waypoint rollout | 0.48357 |

Phase exposure at report: **$25.02046 posted + $21.71643 reserved = $46.73689 / $90**, leaving $43.26311. The detached two-B200 watcher remains running; no further manual polling.

### B41 — scene-v3-bolt-9 versus official #186 (-7)

| When (London) | Code / weights | Suite | Completed | Mean Q | Median completed steps | Result |
|---|---|---|---|---|---|---|
| Sat 23:57 | `f37b174` / `JobSeekers/rc-policy-weights@c5bf134` | Arena v2 learned, pack a4979fcf, 2 public + 29 proxy tasks, both profiles, seeds 0–2 | 173/186 | 0.809 | 310 | **Gate PASS, no promotion:** ranked 88.80 vs 89.42, +0/−2 paired completions, paired Δ −0.82 (95% CI −1.91 to −0.08). Zero stops, clamps, ≥150 N reps (89.19 N max), or abnormal endings. Worst-episode /act p95 379.2 ms; max 10.427 s/rep. Judged max load 11.07 s across six starts, peak 4.247 GiB, /act p95 3.21 ms. |
| Sat 23:49 | Same pin | Two public tasks, public profile, v13-learned, pack a4979fcf, seeds 0–9 | 18/20 | 0.84 | 198 | 83.27 vs −7 at 83.30; tray 10/10 (101.79), assembly 8/10 (64.74). Zero stops, clamps, or ≥150 N reps (83.76 N max); one policy timeout (assembly seed 8); worst-episode /act p95 75.7 ms, max 9.1 s/rep. |

### B41 — Bolt-8 public check

| When (London) | Code / weights | Suite | Completed | Mean Q | Median completed steps | Result |
|---|---|---|---|---|---|---|
| Sun 00:25 | `b06b16d` / `JobSeekers/rc-policy-weights@c5bf134` | `bolt_to_tray`, `bolt_and_nut_to_fixture`; public profile, v13-learned, pack a4979fcf, seeds 0–9 | 18/20 | 0.84 | 198 | **83.31 vs −7's recorded 83.30.** Tray 10/10 (101.78), fixture 8/10 (64.83, misses 3 and 8); precision limited by nut M30 position ×5 and bolt M16 position ×3. Zero stops, clamps, abnormal endings or ≥150 N reps (83.76 N max); aggregate /act p95 55.1 ms, max 6.6 s/rep. Peak memory not measured in this check. |

### B28 — FLUX waypoint step 5,900

Public task pair, seeds 0–9, on `da204bf + c5bf134`: adapter `bd9467c` hybrid **78.09 (17/20)** vs scripted-only **83.32 (18/20)**, paired Δ −5.23 (95% CI −12.84 to +2.39). Net loss: fixture seed 6. Zero stops, ≥150 N reps (83.84/83.76 N max) or reported policy failures. Hybrid max per-rep /act p95 416.1 ms, load 28.86 s, warmup 142.85 s and sampled peak 110.94 GiB CPU+GPU. **Public sim gate FAIL.**

### B41 — PR #64 ordered-goal parser on Bolt-9

| When (London) | Code / weights | Suite | Completed | Mean Q | Median completed steps | Result |
|---|---|---|---|---|---|---|
| Sun 00:43 | `fcf35b0` / `JobSeekers/rc-policy-weights@c5bf134` | Arena v2 learned, pack a4979fcf, 2 public + 29 proxy tasks, both profiles, seeds 0–2 | 173/186 | 0.807 | 310 | **Gate PASS, no promotion:** ranked 88.78 vs −7 89.42 and −9 88.80, paired +0/−2 vs −7 and +0/−0 vs −9. Zero stops, clamps, policy failures or ≥150 N reps (89.19 N peak); max /act 7.9 s/rep. Judged max load 11.65 s, peak 4.289 GiB, /act p95 3.0 ms. |
| Sun 00:35 | Same pin | `bolt_to_tray`, `bolt_and_nut_to_fixture`; public profile, v13-learned, pack a4979fcf, seeds 0–9 | 18/20 | 0.84 | 198 | **83.27**, tray 10/10 (101.79), fixture 8/10 (64.75, misses 3 and 8), limited by bolt M16 position ×5 and nut M30 position ×3. Zero stops, clamps, policy failures or ≥150 N reps (83.76 N peak); /act p95 56.1 ms, max 8.4 s/rep. |
| Sun 00:53 | `d61642d` / `JobSeekers/rc-policy-weights@c5bf134` | Arena v2 learned, pack a4979fcf, 2 public + 29 proxy tasks, both profiles, seeds 0–2 | 173/186 | 0.809 | 310 | **Gate PASS, no promotion:** ranked 88.80, tied with -9 on every ranked rep. Top limits bolt M16/M30 position ×18 each. Zero stops, clamps, policy failures or ≥150 N reps (89.19 N peak); worst per-rep /act p95 366.4 ms, max 5.9 s/rep. Judged max load 13.05 s, peak 4.271 GiB, /act p95 3.74 ms. |
| Sun 00:50 | Same wording-fix pin | `bolt_to_tray`, `bolt_and_nut_to_fixture`; public profile, v13-learned, pack a4979fcf, seeds 0–9 | 18/20 | 0.84 | 198 | **83.27**, tied with -9. Tray 10/10 (101.79), fixture 8/10 (64.75, misses 3 and 8), limited by bolt M16 position ×5 and nut M30 position ×3. Zero stops, clamps, policy failures or ≥150 N reps (83.76 N peak); /act p95 56.2 ms, max 8.1 s/rep. Standalone public run did not measure memory. |

### PR #66 — isolated washer-tilt candidate on Bolt-9

| When (London) | Code / weights | Suite | Completed | Mean Q | Median completed steps | Result |
|---|---|---|---|---|---|---|
| Sun 01:26 | `c9d124e` / `JobSeekers/rc-policy-weights@c5bf134` | Arena v2, v13-learned, pack a4979fcf, 2 public + 29 proxy tasks, both profiles, seeds 0–2 | 173/186 | 0.807 | 310 | **Gate PASS, no promotion:** ranked 88.78 vs −9 88.80 and −7 89.42. Top limits bolt M16/M30 position ×18 each. Zero stops, clamps, policy failures or ≥150 N reps (89.19 N peak); worst per-rep /act p95 488.1 ms, max 7.68 s/rep. Judged max load 17.83 s, peak 4.314 GiB, /act p95 3.61 ms. |
| Sun 01:29 | Same pin | `bolt_to_tray`, `bolt_and_nut_to_fixture`; public profile, v13-learned, pack a4979fcf, seeds 0–9 | 18/20 | 0.84 | 198 | **83.27**, tied with −9 (83.27), below −7 (83.30). Tray 10/10 (101.79), fixture 8/10 (64.74, misses 3 and 8), limited by bolt M16 position ×5 and nut M30 position ×3. Zero stops, clamps, policy failures or ≥150 N reps (83.76 N peak); /act p95 52.4 ms, max 6.3 s/rep. Standalone public run did not measure memory. |

### PR #68 — contact loads and matched R4 table calibration

All rows use `JobSeekers/rc-policy-weights@c5bf134`, v13-learned, pack `a4979fcf`, the two public tasks with the public variation profile in `real_cell`, enforced stops, and the contact probe. No missing episodes, protective stops, clamps, policy failures or ≥150 N TCP reps. Peak memory was not recorded. Latencies are the maximum per-repetition /act p95.

| When (London) | Code | Suite | Completed | Mean Q | Median completed steps | Result |
|---|---|---|---|---|---|---|
| Sun 01:15 | `da204bf` | Nominal, seeds 0–49 | 89/100 | 0.754 | 202 | 82.77 points; contact **FAIL (13/100)**, pad/head 50.26 N, finger/table 75.47 N, penetration 0.79 mm. Top precision limits: M16 bolt and M30 nut position. /act 448.4 ms. |
| Sun 01:25 | `f37b174` | Nominal, seeds 0–49 | 90/100 | 0.767 | 203 | 83.65 points; contact **FAIL (12/100)**, pad/head 6.97 N, finger/table 75.47 N, penetration 0.79 mm. Same top precision limits. /act 434.1 ms. |
| Sun 01:40 | `da204bf` | R4 offsets −2/−1/+1/+2 mm, seeds 0–19 per offset | 136/160 | 0.707 | 200 | Offset mean scores 86.77/81.75/79.74/67.47 vs matched nominal 83.18. Contact **FAIL at every offset**; +2 mm loses 15.71 points. Top precision limits: M16 bolt and M30 nut position. /act 284.1 ms. |
| Sun 01:38 | `f37b174` | Same R4 offsets | 137/160 | 0.735 | 200 | Offset mean scores 87.39/82.16/79.92/69.36 vs matched nominal 83.49. Contact **FAIL at every offset**; +2 mm loses 14.13 points. Same top precision limits. /act 414.3 ms. |

### Lean30 — judged public seeds 0–9

Both: `JobSeekers/rc-policy-weights-lean30@8a17eaa`, pack `a4979fcf`, `v13-learned`, `bolt_to_tray` and `bolt_and_nut_to_fixture`, public profile on `cytsc0606`. No peak memory measurement. Latency p95 is the worst repetition p95.

| When (London) | Code | Completed | Mean Q | Median completed steps | Result |
|---|---|---|---|---|---|
| Sun 01:49 | `f37b174` | 19/20 | 0.826 | 200 | **86.66**; limits M16 bolt position ×6, M30 nut position ×3. 0 stops, clamps, policy failures or ≥150 N TCP reps; 83.76 N peak. /act p95 191.7 ms, max 2.524 s/rep. |
| Sun 01:49 | `da204bf` | 20/20 | 0.798 | 338 | **89.84**; limits M16 bolt position ×6, M30 nut position ×4. 0 stops, clamps, policy failures or ≥150 N TCP reps; 83.76 N peak. /act p95 271.0 ms, max 2.798 s/rep. |

### #213, lean30 and heldoff — matched judged public seeds 0–9

`bolt_to_tray` and `bolt_and_nut_to_fixture`, public profile, `v13-learned`, pack `a4979fcf`. All three recorded 0 protective stops, 0 clamped reps and 0 reps at or above 150 N TCP force. Peak TCP force was 83.76 N and peak memory was unmeasured.

| When (London) | Code | Weights | Completed | Mean Q | Median steps | Result |
|---|---|---|---|---|---|---|
| Sun 02:34 | `41e0f94` | `rc-policy-weights@c5bf134` | 20/20 | 0.82 | 338 | **89.94**. Fixture position limits: bolt ×5, nut ×5. /act p95 166.2 ms, max 3.2 s/rep. |
| Sun 02:34 | `41e0f94` | `rc-policy-weights-lean30@8a17eaa` | 19/20 | 0.83 | 200 | **86.64**. Fixture seed 6 scored 7.50. Fixture position limits among completions: bolt ×6, nut ×3. /act p95 71.4 ms, max 2.2 s/rep. |
| Sun 02:34 | `a4fbe52` | `rc-policy-weights-heldoff@69bc5b9` | 20/20 | 0.85 | 338 | **90.40**. Fixture position limits: bolt ×3, nut ×7. /act p95 157.7 ms, max 3.2 s/rep. |

### M16 jaw centring — matched look-ab comparison

Look-ab `2f5ecfc` → jaw centring `9c0de5b`; both `JobSeekers/rc-policy-weights-psettle@c662a31969a636f4b6c25005372ab9a9d9418720`, pack `a4979fcf`, learned v13 L40S/EGL, enforced stops and contact probe. Peak memory unmeasured. Full reports: `runs/1121-m16-jaw-public`, `runs/1109-m16-jaw-fixture-proxy`, `runs/1122-m16-jaw-arena-public`, and `runs/1123-m16-jaw-arena-eval`.

| Gate | Seeds | Completion | Mean points | Mean Q | Median steps | Candidate limits, clamps and /act p95 |
|---|---|---:|---:|---:|---:|---|
| Public fixture | 0–19 | 19/20 → 19/20 | 76.90 → 77.09 | .80 → .82 | 630 → 630 | M16 bolt position ×11, M30 nut position ×6; 0 clamps; 175.8 ms |
| Public tray | 0–19 | 20/20 → 20/20 | 103.83 → 103.83 | 1.00 → 1.00 | 168 → 168 | No precision limits or clamps; 164.1 ms |
| Single-bore M16 proxy, public | 0–19 | 20/20 → 20/20 | 83.92 → 84.19 | .75 → .77 | 608 → 604 | M16 bolt position ×13; 0 clamps; 237.2 ms |
| Arena public, 31 tasks | 0–2 | 88/93 → 90/93 | 89.13 → 90.60 | .91 → .90 | 284 → 286 | M24 bolt position ×8, M30 bolt position ×8; 0 clamps; 155.9 ms |
| Arena eval, 31 tasks | 0–2 | 88/93 → 91/93 | 88.07 → 90.46 | .86 → .85 | 286 → 293 | M30 bolt position ×11, M16 bolt position ×7; 0 clamps; 172.4 ms |
| Arena ranked, both profiles | 0–2 | 171/180 → 176/180 | 90.93 → 92.04 | .880 → .871 | 286 → 288 | Paired shape-balanced delta +1.107 [+0.218, +2.163]; 5 gained, 0 lost, 0 stops or clamps |

Neither public-fixture mean scorer XY error (0.974 → 0.986 mm) nor Arena median steps improved. The Arena points gain comes from completions. The A10/A10G contact run remained over limit on one of 100 reps: 136.797 N finger/table, 0.778 mm penetration at fixture seed 1; exact look-ab reproduced both peaks on A10. These results do not establish real-arm safety.

The paired L40S `real_cell` probe (fixture and tray, 0–49) recorded 100/100 measured and one over-limit repetition on each pin. Finger/table peak increased 57.30 → 136.80 N on fixture seed 1, peak pad/head fell 49.05 → 48.50 N, and peak penetration stayed 0.79 mm; zero stops, clamps or repetitions ≥150 N. Completion was 97/100 → 96/100, mean points 90.09 → 89.41, median steps 181 → 181, and /act p95 131.0 → 151.8 ms. The only completion loss was fixture seed 1 (1167 → 1200 steps). In the 0–19 subset of this fixed room, fixture fell 20/20, 80.69 → 19/20, 77.48, while tray stayed 20/20, 103.85. Full reports: `runs/1130-m16-lookab-contact-l40s`, `runs/1129-m16-jaw-contact-l40s`.


### Guarded first pickup, PR #87

Frozen `e94cc054cc5628d6bbf7ded80c5dd378cc223187` vs `ff3a75b`, both `JobSeekers/rc-policy-weights-psettle@c662a31969a636f4b6c25005372ab9a9d9418720`, public profile, two public tasks, L40S/EGL, v13-learned, pack `a4979fcf`. Stops enforced. The candidate recorded zero protective stops, clamped reps or reps with TCP force at or above 150 N on both runs. Peak memory unmeasured.

| When (London) | Suite | Completed, base → guard | Mean points, base → guard | Guard mean Q | Guard median steps | Guard /act p95 | Notes |
|---|---|---|---|---|---|---|---|
| Sun 11:19 | s0–19, default room | 39/40 → 39/40 | 90.44 → 90.38 | 0.90 | 183 | 140.3 ms | Fixture −0.13 points, tray unchanged. Fixture precision limits: M16 bolt position ×11, M30 nut position ×6. Peak TCP 30.30 N, max /act 4.6 s/rep. Apps `ap-ptFLVzjs3OnobWkeJj6wbO` and `ap-ffAYzMrtPwkn84aB1nTZnF`. |
| Sun 11:29 | s0–49, real_cell, probed | 96/100 → 96/100 | 89.34 → 89.44 | 0.89 | 181 | 158.4 ms | Fixture s42 gained and s6 lost. Fixture precision limits: M16 bolt position ×27, M30 nut position ×13. Peak TCP 30.32 N, max /act 7.4 s/rep. 1/100 over a probe limit (s6 pad/head 50.73 N), worst finger/table 30.30 N and penetration 0.79 mm. Apps `ap-aXnmIaZlydraRZUcIIhlkx` and `ap-ew5UQp97OGuuR3buPaolmq`. |

Arena v2 used the same pins, weights, pack and L40S learned-v13 image across 31 tasks with seeds 0–2 in each of the public and eval profiles. All 186 rows per pin were recovered from the run logs. The shape-balanced ranked score went from **92.151 to 92.258** (paired task bootstrap **+0.106 [0.028, 0.198]**). Both completed 171/180 ranked episodes with zero completion changes. Ranked Q estimated from rounded log scores went from 0.870 to 0.879. Both medians were 283 steps, with a mean paired change of −0.13 steps among joint completions. The wider profile completed 88/93 on each pin, with unweighted mean points 88.025 to 88.173. Public-profile extra tasks completed 83/87 on each, with unweighted mean points 89.467 to 89.636. Arena run logs did not provide /act, memory, clamp or force telemetry for this comparison.

Arena apps were base public `ap-kZ4YLiSbwcTihwN8x47PAQ`, base eval `ap-WpwQML5sw6r9z2Rquf0RF4`, guarded public `ap-OFXBvs7KQuo4IqxelhGmVK` and guarded eval `ap-W8qIFJuYHMhh6BISzy1a09`.

### Visual lying-bolt narrow-first retry (`9c59800`)

Exact `d5bc907dc4428d926f292466637a9954a4efe7b6` versus `9c598000d8ba7ec20872d0517cab55c2acea28b8`; both `JobSeekers/rc-policy-weights-pptilt@22766a79674023883e3a463ee521e66f30ae99b6`. Learned v13, pack `a4979fcf`, public variation/default room, s0–19 per task, sim only. Matteo apps `ap-wjSbjirIgc8ViVEKxKeyNo` / `ap-TCwXmRxorx9DuySFpHjDoc`; both requested A10G, EGL reported A10 for baseline and A10/A10G for candidate.

| Task | Completed | Mean points | Mean Q (completed) | Median steps (completed) | /act p95 |
|---|---:|---:|---:|---:|---:|
| Fixture | 19/20 → 20/20 | 77.208 → 80.254 | .850 → .802 | 627 → 665.5 | 160.8 → 160.4 ms |
| Tray | 20/20 → 20/20 | 103.834 → 103.834 | 1.000 → 1.000 | 168 → 168 | 147.5 → 155.0 ms |

Fixture s1 was the only completion change: 1,200/7.50 → 1,189/72.45. Steps were identical on all 39 jointly complete pairs; the fixture median moves because it includes s1. Joint fixture Q .850 → .819. Overall +1.523 points (paired episode bootstrap 95% CI [−0.237, +4.871]). Limiting measurements: M16 position ×11 → ×12, M30 nut position ×6 → ×6. No stops, clamps or infra errors; peak memory not measured. Data: `runs/1145-m16-s1-paired-public-{base,narrow}/episodes.json`. Exact-pin pytest 1092 passed, 8 skipped, 2 xfailed; learned v13 selftest 18 passed, ALL PASS. Hajuj repetitions and paired Arena public/eval pending.

### B-only look ablation

Policy `2f5ecfce22802f1bec97c6a2d0cd1c7e89e01bac`, `JobSeekers/rc-policy-weights-psettle@add750f9abac3b760fdcb211484997b75c248649`, pack `a4979fcf`, learned v13 on L40S. The opening survey shortcut stays enabled and the six-step post-look-return settle is restored. The historical control uses the same policy at `c662a31969a636f4b6c25005372ab9a9d9418720`. Delta Q uses the control's rounded Modal output. Q and median steps are over completed episodes. Peak memory was unmeasured.

| Gate | Tasks and seeds | B-only completed | Mean Q | Median steps | /act p95 ms | Main Q limit | Stops / clamps / ≥150 N | ΔQ / Δsteps on joint completions |
|---|---|---:|---:|---:|---:|---|---|---|
| Arena, measure | 31 tasks, public/eval, s0–2 | 177/186 | 0.877 | 292 | 154.3 | M30×100 bolt position | 0 / 0 / 0 | −0.0034 / +2.83 |
| Fresh, measure | 31 tasks, public/eval, s200–209 | 588/620 | 0.865 | 266 | 107.5 | M30×100 bolt position | 0 / 0 / 1 | +0.0024 / +2.45 |
| Public, enforce | Tray and fixture, public s0–19 | 39/40 | 0.918 | 183 | 175.8 | M16×50 bolt position | 0 / 0 / 0 | +0.0164 / +2.10 |
| Contact, enforce and probe | Tray and fixture, public s0–49, real_cell | 95/100 | 0.906 | 181 | 146.6 | M16×50 bolt position | 0 / 0 / 0 | −0.0041 / +1.34 |

Paired completion counts were 2 gains / 2 losses in both Arena and fresh, 0 / 0 in public s0–19, and 0 / 2 in contact. Contact measured 1/100 over the 50 N finger/table limit (fixture s1 at 57.33 N). The fresh M16-to-tray s201 rep completed at 159.60 N in measure mode. The board records the repeat outcomes.

### Slow guarded fastempty3 — `d61a744824ee5d18ef3a8fb7f8c6267b293c6dc0`

**Official EngineExchange #411 — 89.86, new best (+0.88 over #383/#396), rank #10 at scoring.** Submitted 29 November 2026 at approximately 12:52:40 London. Code `d61a744824ee5d18ef3a8fb7f8c6267b293c6dc0` and weights `JobSeekers/rc-policy-weights-pptilt-fastempty3@7c4f8c54019863861bde5cef5b7ea79043ab86cb`. Public 8/8: tray 103.82, fixture 82.49; hidden 80.47 / 96.70 / 100.50 / 77.38. /act p95 91.5 ms, peak memory 4.3 GiB.

Weights `JobSeekers/rc-policy-weights-pptilt-fastempty3@7c4f8c54019863861bde5cef5b7ea79043ab86cb`; learned v13, pack `a4979fcf`, NVIDIA L40S EGL, default room. Matched control `8e5d6e49` uses the same weights and settings. Public s0–19 is enforced; Arena has 31 tasks × s0–2 per profile, measure mode. Q and median steps are for successful reps; p95 pools calls from all reps. Peak memory was not measured.

| Gate | App ID (hajuj) | Complete | Points | Q | Median steps | /act p95 ms | Most common limits |
|---|---|---:|---:|---:|---:|---:|---|
| Public fixture | `ap-fJg4SrpJtDTZIsatWL5j3y` | 20/20 | 80.79 | .77 | 624 | 169.9 | M16×50 position ×16, M30 nut position ×3 |
| Public tray | same | 20/20 | 103.83 | 1.00 | 168 | 168.7 | – |
| Arena public | `ap-1dCROhtNkkSMYwQAtuLtAV` | 92/93 | 91.71 | .85 | 282 | 158.8 | M30×100 position ×10, M24×70 position ×9 |
| Arena eval | `ap-ZEV9eOEKYi76HNZTE5EdIG` | 91/93 | 90.51 | .85 | 284 | 158.9 | M24×70 position ×10, M30×100 position ×9 |

No clamps, protective stops, or infra errors in the candidate grids. The fast control's public means were 80.93 fixture and 103.83 tray, with all completions. Four fixture seeds took 23–40 extra steps, increasing the paired fixture mean by 6.2 steps; tray steps were identical. Arena shape-balanced ranked score was 93.844 vs 93.798 fast, both 177/180, paired task-bootstrap +0.047 [−0.086,+0.232] using rounded scores from control logs. No paired completion switched. The Arena-public `ex_bolt_and_nut_any_order` s0 miss (1,200 steps, 9.30) remained on both stacks; `6fd3219` with `pptilt@22766a7` completed it (397 steps, 90.96) and ranked 93.890, 178/180.

### Jaw on guarded tilt + nut-c2 — `1c16cd65569672e2fe939b89ab620e65ef8143c1`

Both candidate and `6fd3219` control use `JobSeekers/rc-policy-weights-pptilt@22766a79674023883e3a463ee521e66f30ae99b6`; learned v13, pack `a4979fcf`, NVIDIA L40S EGL, default room. Public s0–19 uses enforced safety stops; Arena uses measure mode, 31 tasks × s0–2 per profile. Q and median steps are for successful reps; p95 pools calls from all reps. Peak memory was not measured.

| Gate | Candidate app (hajuj) | Complete | Points | Q | Median steps | /act p95 ms | Most common limits |
|---|---|---:|---:|---:|---:|---:|---|
| Public fixture | `ap-siay3nAsGFXLZufj64LF5K` | 20/20 | 80.32 | .79 | 666 | 162.6 | M16×50 position ×12, M30 nut position ×6 |
| Public tray | same | 20/20 | 103.83 | 1.00 | 168 | 169.8 | – |
| Arena public | `ap-NCG69XoodIikzr34FLCDja` | 93/93 | 92.69 | .88 | 287 | 196.1 | M24×70 position ×10, M30×100 position ×8 |
| Arena eval | `ap-IwhOsoii7vPUtMbCdMepjn` | 91/93 | 90.35 | .84 | 290 | 174.7 | M30×100 position ×11, M24×70 position ×8 |

Matched control apps: `ap-vPvq0bMo6FByX77DtOzM82`, `ap-TSolVabv0tIA19Mo5jMec9`, `ap-m54M0o9GJTviBpIkmbXn0z`. No candidate clamps, stops or infra errors. Public steps, completions and scores to 0.01 matched per seed. Arena public control 93/93, 92.67; eval control 91/93, 90.39. Arena shape-balanced ranked 93.909 vs 93.890, both 178/180; paired task-bootstrap +0.018 [−0.032,+0.064] using rounded control scores. No completion switches across 226 paired reps. Candidate files: `rc-m16-eval/runs/1203-jaw-on-6fd-public`, `1204-jaw-on-6fd-arena-public` and `1204-jaw-on-6fd-arena-eval`.


### Camera-pose regrasp (`d7c9634`), dropped

Control `6fd321944dd99ae97d34b839b8a493cf775095e0` and candidate `d7c96346759a8c4b483919a5852018bee70df556` use `JobSeekers/rc-policy-weights-pptilt@22766a79674023883e3a463ee521e66f30ae99b6`, learned v13, hajuj L40S/EGL, pack `a4979fcf`. Paired results use the hajuj controls. Candidate telemetry below uses the runner report. Peak memory was unmeasured.

| Suite | Seeds | Completed, control → candidate | Mean points | Mean step delta on joint completions | Candidate Q | Median steps | Limits | /act p95 |
|---|---|---|---|---|---|---|---|---|
| Public fixture and tray, enforce | 0–19 | 40/40 → 40/40 | 92.075 → 92.155 | −5.98 | .900 | 308 | M16 bolt position ×10, M30 nut position ×7 | 206.5 ms |
| Arena public, 31 tasks, measure | 0–2 | 93/93 → 93/93 | 92.602 → 93.055 | −5.01 | .902 | 286 | M16 bolt position ×7, M24 bolt position ×7 | 171.9 ms |
| Arena eval, 31 tasks, measure | 0–2 | 91/93 → 89/93 | 90.445 → 88.933 | −7.90 | .849 | 285 | M30 bolt position ×11, M24 bolt position ×6 | 153.9 ms |

Ranked Arena shape-balanced score **93.889 → 93.494**, with **178/180 → 176/180** completions and paired task-bootstrap delta **−0.390 [−1.399, +0.342]**. Candidate timed out on eval `ex_longer_bolt_to_hole` s1 (control 670 steps) and `ex_two_bolts_any_order` s1 (control 1,186 steps). Both losses were reproduced against the same-workspace control. Candidate recorded zero stops, clamped reps and reps at or above 150 N, with 44.90 N peak TCP. Candidate apps `ap-noNFmnbD4OUOIZBrtZZzHU`, `ap-uP52IHy0b4aU2g3jNPvOm9`, `ap-m7c8YNZEyW3DsXLGRtPtse`. Control apps `ap-vPvq0bMo6FByX77DtOzM82`, `ap-TO1VHYSZtOVTxEyhdPKjFE`, `ap-UWfA311VmRRE1RmetkFc1F`.

### Staged nut release (`dd2f3b7`), full grids

Candidate `dd2f3b74a3e15468993ba8c5335c03d1bcada33d` + `JobSeekers/rc-policy-weights-pptilt@c07f49fbe007e46d8e5d32b01c8e8a08c124b81e` vs exact `6fd3219` + `pptilt@22766a7`. All gates: hajuj, L40S/EGL, learned v13, pack `a4979fcf`, default room. Public s0–19 enforced; Arena 31 tasks × s0–2 per profile, measure. Q and median steps use completed reps; p95 pools calls. Peak memory was not measured.

| Gate | Candidate app | Complete (both) | Points, control → candidate | Q, control → candidate | Median steps, control → candidate | Candidate /act p95 | Candidate top limits |
|---|---|---:|---:|---:|---:|---:|---|
| Public fixture | `ap-uUSqmk9CRXoZl0PArqnsmY` | 20/20 | 80.32 → 79.93 | .789 → .762 | 665.5 → 666.5 | 195.6 ms | M16 bolt ×11, M30 nut ×7 position |
| Public tray | same | 20/20 | 103.83 → 103.83 | 1.000 → 1.000 | 168 → 168 | 179.9 ms | — |
| Arena public | `ap-fLqlQnh8EQ3yKhzXdFbRqB` | 93/93 | 92.67 → 92.46 | .875 → .867 | 286 → 286 | 167.0 ms | M24 bolt ×9, M30 bolt ×7 position |
| Arena eval | `ap-SP3j1aG9paKLVNUgnIUURv` | 91/93 | 90.39 → 90.34 | .848 → .847 | 290 → 290 | 165.7 ms | M30 bolt ×9, M24 bolt ×6 position |

Ranked shape-balanced **93.890 → 93.864**, **178/180 both**, shape-stratified paired task-bootstrap **−0.023 [−0.227,+0.198]** (rounded control log scores). No completion switches across 226 pairs; no candidate infra errors, stops or clamped reps. Fixture s19 fell 83.30 → 75.50 (93% bolt-position limited → 38% nut-position limited; still completed). Arena eval's two misses were unchanged from the control, but M24-hole s1 reached 1,200 steps instead of /act timeout, with the same 1.61 points. Control app IDs: `ap-vPvq0bMo6FByX77DtOzM82`, `ap-TSolVabv0tIA19Mo5jMec9`, `ap-m54M0o9GJTviBpIkmbXn0z`. Candidate artifacts: `rc-m16-eval/runs/1210-release-fix-6fd-public`, `1213-release-fix-6fd-arena-public`, `1211-release-fix-6fd-arena-eval`.


### Staged nut release (`dd2f3b7`), Matteo quick pair

Exact candidate `dd2f3b74a3e15468993ba8c5335c03d1bcada33d` with `pptilt@c07f49fbe007e46d8e5d32b01c8e8a08c124b81e` versus `6fd3219+pptilt@22766a7`, Matteo L40S/EGL, learned v13, pack `a4979fcf`, enforced stops, public profile seeds 0–2. Candidate `ap-2W1FhZZnPKfgQTQtnZ8tHO`, control `ap-Eu5aCpIO6TNDJQcooTf0oq`.

| Suite | Completed | Mean points | Mean Q | Median steps | Limits | /act p95 (runner aggregate) |
|---|---|---|---|---|---|---|
| Fixture, ordered bolt/nut, ordered bolts, bolt through washer | 12/12 → 12/12 | 77.84 → 78.81 | .627 → .692 | 711 → 710.5 | M30 bolt position ×7 → ×5, M16 bolt position ×3 both | 202.4 → 169.7 ms |

Zero stops, clamps, or infrastructure errors in either arm. Peak TCP force 44.94 N each. Peak memory unmeasured. Ordered bolt/nut s0 contributed 11.70 points (621 → 610 steps). The full hajuj comparison is recorded under the full-grid owner.

### Jaw-centre + original guarded pickup (`abf4c23`), diagnostic only

Exact `abf4c2331f0a9683d2fbe60523b8ba16c800df9d` + `JobSeekers/rc-policy-weights-psettle@c662a31969a636f4b6c25005372ab9a9d9418720` on matteo-marelli122; exact `6fd3219+pptilt@22766a7` controls on hajuj. L40S/EGL, learned v13, pack `a4979fcf`, default room; public fixture+tray s0–19 enforced, Arena 31 tasks × s0–2 per profile in measure mode. Q and median steps are for completions; /act p95 pools calls. Peak memory unmeasured.

| Gate | Candidate app | Completed (both) | Points, control → candidate | Q, control → candidate | Median steps, control → candidate | Candidate /act p95 | Candidate top limits |
|---|---|---:|---:|---:|---:|---:|---|
| Public fixture | `ap-ehDHV99d3aC6Z4PTyFAlaD` | 20/20 | 80.32 → 80.35 | .789 → .796 | 665.5 → 669 | 180.5 ms | M16 bolt ×12, M30 nut ×6 position |
| Public tray | same | 20/20 | 103.83 → 103.83 | 1.000 → 1.000 | 168 → 168 | 181.9 ms | — |
| Arena public | `ap-zNCG6Kf8St9wRiXapA74PD` | 93/93 | 92.67 → 92.63 | .875 → .878 | 286 → 289 | 210.8 ms | M24 bolt ×9, M30 bolt ×9 position |
| Arena eval | `ap-Y50zD6VskpumMpjvlS4TP8` | 91/93 | 90.39 → 90.42 | .848 → .847 | 290 → 293 | 163.5 ms | M30 bolt ×11, M16 bolt ×8 position |

Ranked shape-balanced **93.890 → 93.942**, **178/180 each**, paired shape-stratified task-bootstrap **+0.052 [−0.122,+0.226]** (rounded control log points). No completion switches over 226 pairs; no candidate infra errors, protective stops, or clamped reps. Look-ab/psettle matched public 39/40, 90.37 vs 40/40, 92.09; the sole fixture s1 gain is already in #383. The available look-ab Arena controls enforce stops and were not used for a matched comparison. Candidate artifacts: `rc-m16-eval/runs/1224-abf4c23-exact-public`, `1229-abf4c23-exact-arena-public`, `1224-abf4c23-exact-arena-eval`. **HOLD** unchanged: the independently reproduced PR #87 guarded-pickup bypass is not cleared by these diagnostic results.

### Explicitly sized plural parser on staged release (`9087eae`)

Exact `9087eae8b6722cd0e085abea11a5fef8ff35a7dc` + `JobSeekers/rc-policy-weights-pptilt@c07f49fbe007e46d8e5d32b01c8e8a08c124b81e`. Controls: #383 (`6fd3219+pptilt@22766a7`) and #396 (`dd2f3b7`, same HF pin as candidate). L40S/EGL, learned v13, pack `a4979fcf`, default room, one policy/engine pair per shard. Candidate shards held one episode for width. Public s0–19 uses enforce; Arena 31 tasks × s0–2 per profile uses measure. Q and median steps are for completions; /act p95 pools candidate calls. Peak memory unmeasured.

| Gate | Completed (all three) | Mean points #383 / #396 / candidate | Mean Q #383 / #396 / candidate | Median steps #383 / #396 / candidate | Candidate /act p95 | Candidate top limits |
|---|---:|---:|---:|---:|---:|---|
| Public fixture | 20/20 | 80.32 / 79.93 / 79.98 | .789 / .762 / .765 | 665.5 / 666.5 / 666.5 | 176.0 ms | M16 bolt ×11, M30 nut ×7 position |
| Public tray | 20/20 | 103.83 / 103.83 / 103.83 | 1.000 / 1.000 / 1.000 | 168 / 168 / 168 | 168.0 ms | — |
| Public composite | 40/40 | 92.08 / 91.88 / 91.91 | .895 / .881 / .883 | 307.5 / 308 / 308 | 171.7 ms | M16 bolt ×11, M30 nut ×7 position |
| Arena public | 93/93 | 92.67 / 92.46 / 92.56 | .875 / .867 / .874 | 286 / 286 / 286 | 171.7 ms | M24 bolt ×9, M30 bolt ×7 position |
| Arena eval | 91/93 | 90.39 / 90.34 / 90.33 | .848 / .847 / .846 | 290 / 290 / 290 | 159.6 ms | M30 bolt ×9, M24 bolt ×7 position |

Shape-balanced ranked: **93.890 / 93.864 / 93.877** at **178/180 each**. Paired shape-stratified task-bootstrap (95% CI): **−0.011 [−0.204,+0.200]** vs #383 (rounded control log points), **+0.012 [−0.045,+0.074]** vs #396. No completion switches in either set of 226 pairs; no candidate protective stops, clamps, or infra errors. Ranked median is 287 steps on all three. Exact pack-backed pytest: 1100 passed, 8 skipped, 2 xfailed. Exact judged v13 prepare selftest: 18 passed, ALL PASS; wrapper exit 1 only for HEAD not on main.

Candidate artifacts: `rc-m16-eval/runs/1238-plural-9087eae-public` (Matteo `ap-toPVkohhJIkINhyrexavjI`), `1239-plural-9087eae-arena-public` (hajuj `ap-ra6pdmMCh79QcwuF9t5aTm`), `1237-plural-9087eae-arena-eval` (Matteo `ap-8iSS9oairekEj6EA5fypuD`).

### Jaw-centre + guarded pickup + sized plurals (`e18e377`)

Exact `e18e377971807495a3a406ba6e65d49f13a22ef7` + `JobSeekers/rc-policy-weights-psettle@c662a31969a636f4b6c25005372ab9a9d9418720` versus #383 (`6fd3219+pptilt@22766a7`). L40S/EGL, learned v13, pack `a4979fcf`, default room, one pair and episode per candidate shard. Public fixture+tray s0–19 enforce; Arena 31 tasks × s0–2 per profile measure. Q and median steps are for completions; /act p95 pools candidate calls. Peak memory unmeasured.

| Gate | Completed (both) | Points, #383 → candidate | Q, #383 → candidate | Median steps, #383 → candidate | Candidate /act p95 | Candidate top limits |
|---|---:|---:|---:|---:|---:|---|
| Public fixture | 20/20 | 80.32 → 80.40 | .789 → .802 | 665.5 → 669 | 181.9 ms | M16 bolt ×12, M30 nut ×6 position |
| Public tray | 20/20 | 103.83 → 103.83 | 1.000 → 1.000 | 168 → 168 | 178.2 ms | — |
| Public composite | 40/40 | 92.08 → 92.12 | .895 → .901 | 307.5 → 307.5 | 180.5 ms | M16 bolt ×12, M30 nut ×6 position |
| Arena public | 93/93 | 92.67 → 92.70 | .875 → .880 | 286 → 289 | 170.7 ms | M24 bolt ×8, M30 bolt ×8 position |
| Arena eval | 91/93 | 90.39 → 90.44 | .848 → .848 | 290 → 293 | 170.0 ms | M30 bolt ×11, M16 bolt ×7 position |

Ranked shape-balanced **93.890 → 93.987**, **178/180 each**; paired shape-stratified task-bootstrap **+0.098 [−0.042,+0.235]** (95% CI, rounded #383 control log points). Ranked median 287→290 steps. No completion switches over 226 pairs and no candidate infra errors, protective stops or clamped reps.

Artifacts: `rc-m16-eval/runs/1244-e18e377-exact-public` (Matteo `ap-VMkE9hb0pD3Vgzn2cbQ3Wz`), `1245-e18e377-exact-arena-public` (hajuj `ap-JF4CTaWMHhNwIjJdRu5OqC`), `1245-e18e377-exact-arena-eval` (Matteo `ap-frSETkz6r63VwM7RxyfnaH`).

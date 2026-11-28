# Results ledger (append only)

| time | dev commit | sub branch | HF rev | tasks / pack | seeds | completion | mean Q | median steps | act p95 ms | peak GiB | leaderboard | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sat 13:59 | 04e137d | main@04e137d | a67a2c5 | judged: 2 public + 4 hidden | judged | 0/24 | – | 1200 (public) | 3 | 3.4 | 0.00 | B01 starter example (pipeline check). Public bolt_and_nut rep 4 ended at step 397 "Policy error"; check warning: unguarded `import modal` (fixed) |
| Sat 15:34 | 14ac2bb | devin/b28-flux-bench | DROID `7305ef6`; base `d540a6a` | B28 real-frame microbenchmark, organiser v3.0 ep 0; budget from practice `a4979fcf` | N/A (no rollout) | – | – | – | 631 FP8r / 854 BF16 | 44.014 FP8r / 50.695 BF16 | – | RTX PRO 6000 compiled, 16-target model call (not HTTP); 47.56 s / 64.37 s projected with JPEG. [Full matrix, failures, and Modal billing](flux_lora_plan.md#measured-benchmark-matrix): $6.31 including staging. |

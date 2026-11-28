# Results ledger (append only)

| time | dev commit | sub branch | HF rev | tasks / pack | seeds | completion | mean Q | median steps | act p95 ms | peak GiB | leaderboard | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sat 13:59 | 04e137d | main@04e137d | a67a2c5 | judged: 2 public + 4 hidden | judged | 0/24 | – | 1200 (public) | 3 | 3.4 | 0.00 | B01 starter example (pipeline check). Public bolt_and_nut rep 4 ended at step 397 "Policy error"; check warning: unguarded `import modal` (fixed) |
| Sat 14:29 | 71c50e8 | devin/b13b-parts-classify | – | `bolt_to_tray`, `bolt_and_nut_to_fixture`; public profile on public pack `d2d6c871` and venue pack `f864e36a` | 0–49 per task per pack | – | – | – | – | – | – | B13b close-look CPU eval, 100 episodes and 300 parts per pack. Both packs: kind + size 299/300 (99.67%), start state 300/300, XY median/p95/max 0.209/1.030/1.712 mm (300/300 <3 mm). Per-call median/p95: public 174.881/220.373 ms, venue 174.549/214.677 ms (not /act latency). Limiting case: M16 nut classified as M12 washer on both packs. Both FK checks passed on the venue pack. |

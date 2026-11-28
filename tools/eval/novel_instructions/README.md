# tools/eval/novel_instructions (owner: Mohamad)

Instruction pools written independently of the parser's development phrasings (task pools, `tests/data/paraphrases.jsonl`),
keyed `task_id` or `task_id#variant`, in the format of a variation profile's `instructions` field. Mounted as the eval
profile's pools by `python -m tools.eval.taskspec_eval --instructions <file>`, the engine's own mechanism for unseen
phrasings (one of every task's 4 judged reps uses the organisers' eval profile).

- `set1.json`: 170 phrasings for the 2 public + 29 tasks_extra tasks. First scored Sat 15:10 at 83.4% of episodes
  (142/170 phrasings). **Now development data**: parser fixes may use it. A fresh set is written for each re-test.
- `set2.json`: 192 phrasings for all 44 tasks (public, tasks_extra and the held-out pack), written after set 1 by a
  different author prompt (spoken, work-instruction, end-state and indirect registers). First scored Sat 17:45,
  pack `a4979fcf`, seeds 20-39: parser 632/880 (71.8%), parser + goal reader v2 861/880 (97.8%). **Held out: do not
  use it to develop the parser or the reader.**

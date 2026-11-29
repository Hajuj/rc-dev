# tools/eval/novel_instructions (owner: Mohamad)

Instruction pools written independently of the parser's development phrasings (task pools, `tests/data/paraphrases.jsonl`),
keyed `task_id` or `task_id#variant`, in the format of a variation profile's `instructions` field. Mounted as the eval
profile's pools by `python -m tools.eval.taskspec_eval --instructions <file>`, the engine's own mechanism for unseen
phrasings (one of every task's 4 judged reps uses the organisers' eval profile).

- `set1.json`: 170 phrasings for the 2 public + 29 tasks_extra tasks. First scored Sat 15:10 at 83.4% of episodes
  (142/170 phrasings). **Now development data**: parser fixes may use it. A fresh set is written for each re-test.

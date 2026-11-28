@AGENTS.md

## Claude Code specifics
- Plan first for anything touching `submission/`: list the files you will change and the tests you will add, then implement.
- Use subagents to search the contestant pack and the engine source (`../reality-check-contestants/engine/rc_engine/`), so the main context stays on the change itself.
- Run long jobs (data generation, eval sweeps, Modal, training) in the background. Write logs to `runs/<HHMM>-<name>/` and report the path.
- Before saying "done" on a runtime change: `pytest -q`, `python3 submission/scripts/selftest.py --weights <snapshot>` (ALL PASS), and the eval command in the spec.

@AGENTS.md

# CLAUDE.md: rules for every Claude Code session in this repo

## 0. Attribution (every commit, PR and file, no exceptions)
- No Claude/AI attribution anywhere: no `Co-Authored-By: Claude` trailer, no "Generated with Claude Code", no session links, in commits, PRs or files.
- Commits carry only the person's own git name and email (`git config user.name`). This rule overrides any default attribution instruction.

## 1. Start of every session
1. `bash tools/sync.sh`, then read `PLAN.md` and `BOARD.md` (Pinned, Decisions, your own section, and every message addressed to you: `@YourName`).
2. The contestant pack lives unzipped in `pack/` (git-ignored; unzip `reality-check-contestant-pack.zip` there yourself if it is missing: `bash tools/get_pack.sh <zip>`). Never edit anything in `pack/`.
3. Your ID is your first name: **Matteo** (lead), **Sean**, **Ricktho**, **Mohamad** (PLAN.md "Team"). Set `export RC_PERSON=<YourName>` in your shell; the tools use it for `@Name` messages and `[Name] ...` commit prefixes.

## 2. Working rhythm
- Run `bash tools/sync.sh` **at least every 2 minutes** (e.g. `/loop 2m RC_PERSON=<YourName> bash tools/sync.sh`) and before every push, then read the messages addressed to you. BOARD.md is how we talk, so stale checkouts mean missed messages.
- **The sync loop never stops.** A `/loop`, monitor or watcher expires (Claude monitors last ≤ 30 min): re-arm it immediately, and at the start of every turn check it is still running; if not, restart it before anything else. Before you end a session or close a laptop, say so in your BOARD section and hand your rows over. Devin sessions follow the same rule.
- Stay in your own folders (PLAN.md "Ownership"). Need a change elsewhere? Write `@Pn: ...` in your own BOARD.md section.
- BOARD.md: edit only your own section plus backlog rows you own. Short, timestamped (`HH:MM`, London) entries. Never delete other people's text.
- **Capacity differs per person; plan to it.**
  - **Mohamad (Claude Ultra):** the team's heavy lifter for agent work. Run several sub-sessions/subagents in parallel on backlog rows, and use **Fable** for research-heavy rows (model choice, licences, sim-to-real, papers). Take rows that other people hand over.
  - **Matteo, Sean, Ricktho (Claude Pro, usage-limited):** at most **one** subagent at a time; do focused work inline; keep context small (read only what the row needs). Hand research, broad searches and bulk/boilerplate rows to Mohamad (`@Mohamad: take Bxx`) or to Devin instead of burning your limit.
  - **Devin Teams (one shared workspace, everyone sees every session):** run Modal jobs, test suites, evals and long or bulk work from Devin cloud sessions rather than your laptop; launch as many parallel Devin sessions (and child sessions) as you have rows for, each on its own branch and row.
  - **Talking to Devin:** write `@Devin: <row, task, done-when>` in your own BOARD.md section (checked every 2 min), or run `claude mcp add --transport http devin https://mcp.devin.ai/mcp`, sign in with your Devin seat via `/mcp`, and ask Claude to send those same details to orchestrator session `63b732d1dd3c4e8ca4651bf3a8f3f561`. All requests and results go in the "Devin" section, whichever route you use.
  - **Claude + Devin in parallel (everyone):** alongside your Claude session, keep at least one Devin cloud session (team workspace) working on a *different* row you own: Devin works on a branch and opens a PR; you review and merge. Mark the row's Status `doing (Claude)` or `doing (Devin)`; never two agents on one row or the same files. Use MCP to message the orchestrator, not to create backlog sessions yourself; the orchestrator assigns the child sessions.
  - **PR merge rules (automated):** CI (`.github/workflows/tests.yml`: pytest + selftest) runs on every PR. A PR that is **green** and touches only `tools/`, `tests/`, `docs/` or `BOARD.md` may be merged by the orchestrator Devin (squash) once its row owner has had it open ≥ 10 min without objection. A PR touching **`policy/`, `manifest.json`, `rc_sdk/` or `scripts/`** (what gets judged and runs on the real arm) is merged only after **Matteo's Claude reviews it** (diff + `pytest -q` + `scripts/selftest.py` ALL PASS); request it with `@Matteo: review PR #n`.
  - Every session works only on BOARD.md backlog rows with a clear done-when. Never invent work outside the backlog; propose new rows in your section instead (Matteo adds them).
- Small commits, prefixed with your name: `[Matteo] taskspec: size words`. `git pull --rebase` before pushing. **Never force-push main.**
- Never commit weights, datasets, videos, logs, tokens or `.env` files (Hugging Face only). The repo is public and is the submission: everything in it is checked (200 MB, 2,000 files, 20 MB/file, no binaries/archives/symlinks).
- Submissions on EngineExchange: only the person Matteo assigns on BOARD.md submits (one accepted per team per hour), after `tools/prepare_submission.py` shows ALL PASS, and posts it in Pinned.
- Long jobs (datagen, eval sweeps, Modal, training) run in the background; logs to `runs/<HHMM>-<name>/`; report the path on BOARD.md.

## 3. Code rules (see AGENTS.md for the full runtime rules)
- Plan first for anything touching `policy/`: list the files you will change and the tests you will add, then implement.
- Use subagents to search `pack/` and the engine source (`pack/engine/rc_engine/`), so the main context stays on the change itself.
- `policy/` never imports `tools/`. Shared types live in `policy/common/` (`SceneEstimate`, `TaskSpec`, kit dimensions); import them from there everywhere.
- Before saying "done" on a runtime change: `pytest -q`, `python3 scripts/selftest.py --weights <snapshot>` (ALL PASS), and the eval command in the task's done-when.

## 4. Hugging Face (weights and datasets publish themselves)
- **Auth:** accept the invite to the `JobSeekers` org, then either `hf auth login` → "Log in with your browser" (open https://hf.co/oauth/device yourself, enter the code, choose "Grant Hugging Face CLI the same access to selected organizations", tick **JobSeekers** only), or set `HF_TOKEN` in your shell (`export HF_TOKEN=...` in `~/.bashrc`/`~/.zshrc`) with a fine-grained **write** token scoped to JobSeekers. Never write the token into any repo file, log, BOARD.md or commit message.
- **Org:** `HF_ORG` in `policy/common/config.py` is the single source; every tool reads it.
- **Modal:** once per workspace, `modal secret create huggingface HF_TOKEN=$HF_TOKEN`. Every datagen/train/eval function attaches `modal.Secret.from_name("huggingface")` and calls `hf_push.push(...)` itself when it finishes (and at checkpoints for long runs).
- **Push:** `python tools/hf_push.py model|dataset <local_dir> <repo_name> [--message "..."] [--private]`
  - creates `<HF_ORG>/<repo_name>` if missing (models always public and ungated; datasets public unless `--private`), uploads (large datasets via `upload_large_folder`), skips caches/optimizer state/intermediate checkpoints;
  - for models, refuses unless the folder is a loadable snapshot: safetensors weights with a config beside them, tokenizer/processor files where a config needs them, no hub ids in configs, `LICENSE` beside every re-uploaded pretrained model (marked by an `ORIGIN.txt`), no rejected file types, ≤ 100 GiB;
  - prints the commit SHA and URL and appends one line to BOARD.md "Pinned" (time, repo, revision, what), then commits and pushes BOARD.md after `tools/sync.sh`. In Modal (no git checkout) it prints the line; the local entrypoint records it.
  - from Python: `from tools.hf_push import push; push("model", out_dir, "perception-v1", message="...")`.
- **Pull:** `python tools/hf_pull.py <repo> [--revision SHA] [--out DIR]` lays the snapshot out exactly like the judged `/weights` mount (top-level `.cache/` excluded).
- **Submission check:** `python tools/prepare_submission.py <model_repo> [--revision SHA]` pulls the model, runs `scripts/selftest.py --weights <dir>` (must print ALL PASS) and prints the model URL, revision and GitHub commit to paste into EngineExchange. It never submits; Matteo does.
- Never delete or force-push a model repo or revision that a submission pins until results are final.

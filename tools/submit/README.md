# Automated Hourly Submission (`tools/submit/`)

`auto_submit.py` automates the Reality Check hourly submission checks, cooldown guard, submission POST, polling, and result logging (`docs/results.md` + `BOARD.md` Pinned).

> **Safety default — dry-run only:** `auto_submit.py` runs in **dry-run mode by default** (it never calls `POST /api/submissions` and never edits `BOARD.md` or `docs/results.md`). Live submission requires passing `--live` explicitly. **Keep `--live` off until organisers confirm scripted submissions are allowed** — until then, Ricktho remains the human submitter and clicks Submit in the browser.

## Environment variables

Credentials are read **only** from environment variables, are never written to files or logs, and are masked (`[MASKED]`) in all output:

| Variable | Required | Description |
|---|---|---|
| `EE_BASE_URL` | yes | EngineExchange origin, e.g. `https://www.aiengine.exchange` |
| `EE_SESSION_COOKIE` | yes | `Cookie` header value from a logged-in EngineExchange browser session |
| `EE_SUBMIT_BODY_MAP` | no | JSON dict remapping the `POST /api/submissions` body keys (see below) |

**Never commit cookies or tokens to this repository, `BOARD.md`, PRs, or logs.**

## Grabbing `EE_SESSION_COOKIE` from a logged-in browser

1. Log into EngineExchange (`https://www.aiengine.exchange`) in Chrome or Firefox and open **Policy runs**.
2. Open DevTools (`F12` or `Cmd+Opt+I`) → **Network** tab → reload the page.
3. Click any request to `/api/submissions` or `/api/rank`.
4. Under **Request Headers**, copy the full `Cookie` header value (for example `session=...`).
   - Alternatively: DevTools → **Application** (Chrome) / **Storage** (Firefox) → **Cookies** → `https://www.aiengine.exchange` → copy `<name>=<value>`.
5. Export it only in your shell (or store it in Devin Secrets):
   ```bash
   export EE_BASE_URL="https://www.aiengine.exchange"
   export EE_SESSION_COOKIE="<paste cookie header here>"
   ```

## Usage

```bash
# Dry-run (default): resolves latest main commit + BOARD.md HF model, runs pytest -q
# and prepare_submission.py (requires ALL PASS), checks 60-min cooldown via GET /api/submissions,
# and prints the POST payload without submitting.
python3 tools/submit/auto_submit.py
python3 tools/submit/auto_submit.py --dry-run

# Read any submission's results + current leaderboard rank (safe, read-only):
python3 tools/submit/auto_submit.py status 42
python3 tools/submit/auto_submit.py status 42 --log   # also prints pre-hidden container logs

# Live submit (ONLY after organisers approve scripted submissions):
python3 tools/submit/auto_submit.py --live
```

## Scheduling hourly at `:45` London time

Judged runs start at `:50`, so schedule the check/submit at **`:45` Europe/London** every hour.

### Option A: `cron` (Linux / macOS)

Store `EE_BASE_URL` and `EE_SESSION_COOKIE` in a user-only file outside the repo (e.g. `chmod 700 ~/.config/rc-dev` and `chmod 600 ~/.config/rc-dev/ee.env`), then add to `crontab -e`:

```cron
CRON_TZ=Europe/London
45 * * * * umask 077 && . "$HOME/.config/rc-dev/ee.env" && cd /path/to/rc-dev && git pull --ff-only origin main && python3 tools/submit/auto_submit.py --dry-run >> "$HOME/.config/rc-dev/auto-submit.log" 2>&1
```

Once organisers approve scripted submissions, swap `--dry-run` for `--live --commit-results` so each completed run commits and pushes `BOARD.md` + `docs/results.md` and leaves a clean checkout for the next hour's `prepare_submission.py` gate.

### Option B: Devin Scheduled Automation

1. Add `EE_BASE_URL` and `EE_SESSION_COOKIE` as org/user secrets in Devin (never put them in the prompt or repo).
2. Create a scheduled automation with cron `45 * * * *` in timezone `Europe/London` targeting `Hajuj/rc-dev`.
3. Prompt the scheduled run to pull `origin/main` and run `python3 tools/submit/auto_submit.py` (dry-run by default; add `--live` only after organiser approval).

## Undocumented `POST /api/submissions` fields

`pack/docs/api.md` documents the `POST /api/submissions` status codes (`201`, refused model, `503` with `retryable: true`) and the `GET /api/submissions/{id}`, `/log`, `/api/rank`, and `/api/leaderboard` response fields, but does **not** document the exact JSON request body field names for `POST /api/submissions`.

By default `auto_submit.py` sends:

```json
{
  "repo_url": "https://github.com/Hajuj/rc-dev",
  "commit": "<40-char-sha>",
  "model_url": "https://huggingface.co/JobSeekers/rc-policy-weights",
  "model_revision": "<40-char-sha>"
}
```

Before the first `--live` run, inspect one real `POST /api/submissions` request in DevTools → Network → Payload. If the dashboard uses different key names, override them without editing code via `EE_SUBMIT_BODY_MAP` or `--body-field-map`:

```bash
export EE_SUBMIT_BODY_MAP='{"repo_url":"git_url","commit":"git_ref","model_url":"model_link","model_revision":"revision"}'
```

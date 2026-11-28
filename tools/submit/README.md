# Automated Hourly Submission (`tools/submit/`)

`auto_submit.py` automates the Reality Check hourly submission checks, cooldown guard, submission POST, polling, and result logging (`docs/results.md` + `BOARD.md` Pinned).

> **Safety default — dry-run only:** `auto_submit.py` runs in **dry-run mode by default** (it never calls `POST /api/submissions` and never edits `BOARD.md` or `docs/results.md`). Live submission requires passing `--live` explicitly. **Keep `--live` off until organisers confirm scripted submissions are allowed** — until then, Ricktho remains the human submitter and clicks Submit in the browser.

## Environment variables

Credentials are read **only** from environment variables, are never written to files or logs, and are masked (`[MASKED]`) in all output:

| Variable | Required | Description |
|---|---|---|
| `EE_BASE_URL` | yes | EngineExchange origin, e.g. `https://www.aiengine.exchange` |
| `EE_SESSION_ID` | yes on EngineExchange | Session ID in the Policy runs URL, `/sessions/<id>/policy` |
| `EE_SESSION_COOKIE` | unless using a cookie file | `Cookie` header value from a logged-in EngineExchange browser session |
| `EE_COOKIE_FILE` | optional | Private mode-600 file containing the Cookie header value; equivalent to `--cookie-file PATH` |
| `EE_SUBMIT_BODY_MAP` | no | JSON dict remapping the `POST /api/submissions` body keys (see below) |

**Never commit cookies or tokens to this repository, `BOARD.md`, PRs, or logs.**

## Grabbing `EE_SESSION_COOKIE` from a logged-in browser

Before contacting the submission endpoints, the bot checks `/api/auth/session` and prints only the session expiry. If Auth.js rotates the session token, the process uses the new token and atomically updates the private cookie file, if configured. A cookie file takes precedence over the environment cookie. If authentication expires, log in again and refresh the cookie through the secure credential store or a private file outside the repo.

1. Log into EngineExchange (`https://www.aiengine.exchange`) in Chrome or Firefox and open **Policy runs**.
2. Open DevTools (`F12` or `Cmd+Opt+I`) → **Network** tab → reload the page.
3. Click a Policy runs request, such as `/api/sessions/<id>/rc/submission-cooldown`.
4. Under **Request Headers**, copy the full `Cookie` header value (for example `session=...`).
   - Alternatively: DevTools → **Application** (Chrome) / **Storage** (Firefox) → **Cookies** → `https://www.aiengine.exchange` → copy `<name>=<value>`.
5. Export it only in your shell (or store it in Devin Secrets):
   ```bash
   export EE_BASE_URL="https://www.aiengine.exchange"
   export EE_SESSION_ID="<id from the Policy runs URL>"
   export EE_SESSION_COOKIE="<paste cookie header here>"
   ```

## Usage

```bash
# Dry-run (default): resolves latest main commit + BOARD.md HF model, runs pytest -q
# and prepare_submission.py (requires ALL PASS), checks the server's team cooldown,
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

Store `EE_BASE_URL`, `EE_SESSION_ID` and `EE_SESSION_COOKIE` in a user-only file outside the repo (e.g. `chmod 700 ~/.config/rc-dev` and `chmod 600 ~/.config/rc-dev/ee.env`), then add to `crontab -e`:

```cron
CRON_TZ=Europe/London
45 * * * * umask 077 && . "$HOME/.config/rc-dev/ee.env" && cd /path/to/rc-dev && git pull --ff-only origin main && python3 tools/submit/auto_submit.py --dry-run >> "$HOME/.config/rc-dev/auto-submit.log" 2>&1
```

Once organisers approve scripted submissions, swap `--dry-run` for `--live --commit-results` so each completed run commits and pushes `BOARD.md` + `docs/results.md` and leaves a clean checkout for the next hour's `prepare_submission.py` gate.

### Option B: Devin Scheduled Automation

1. Configure `EE_BASE_URL`, `EE_SESSION_ID` and `EE_SESSION_COOKIE` in Devin (enter the cookie only as a secret).
2. Create a scheduled automation with cron `45 * * * *` in timezone `Europe/London` targeting `Hajuj/rc-dev`.
3. Prompt the scheduled run to pull `origin/main` and run `python3 tools/submit/auto_submit.py` (dry-run by default; add `--live` only after organiser approval).

## Submission API fields

The EngineExchange Policy page routes requests through `/api/sessions/<id>/rc/`. The runner checks `GET …/submission-cooldown` before submitting and uses `GET …/rules` to verify the session accepts a weights revision.

By default `auto_submit.py` sends:

```json
{
  "repo_url": "https://github.com/Hajuj/rc-dev",
  "ref": "<40-char-sha>",
  "weights_repo": "https://huggingface.co/JobSeekers/rc-policy-weights",
  "weights_revision": "<40-char-sha>"
}
```

If the session does not accept revisions, dry-run previews the body without `weights_revision` and live mode refuses to submit unpinned weights. A server `429` still blocks submission if the cooldown changed after the pre-check. Use `EE_SUBMIT_BODY_MAP` or `--body-field-map` only if an alternate server uses different keys:

```bash
export EE_SUBMIT_BODY_MAP='{"repo_url":"git_url","commit":"git_ref","model_url":"model_link","model_revision":"revision"}'
```

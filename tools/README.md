# tools/ (dev only; never imported by `policy/`)

| Tool | What |
|---|---|
| `sync.sh` | fetch, show new commits + BOARD.md diff + your messages, `pull --rebase` (every ~5 min, before every push) |
| `get_pack.sh <zip>` | unzip the contestant pack into `pack/` (git-ignored) |
| `hf_push.py model\|dataset <dir> <name>` | check, create `<HF_ORG>/<name>`, upload, pin on BOARD.md |
| `hf_pull.py <repo> [--revision]` | download a snapshot laid out like `/weights` |
| `prepare_submission.py <model> [--revision]` | pull + selftest ALL PASS + print what to paste into EngineExchange |
| `modal_common.py` | Modal image (our code), `huggingface` secret, output volume |
| `expert/ tasks_extra/ datagen/ train/ eval/` | see each README |

Set `HF_TOKEN` (fine-grained write token, team org only) and `RC_PERSON=P<n>` in your shell. Details: CLAUDE.md "Hugging Face".

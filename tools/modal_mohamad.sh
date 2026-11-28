#!/usr/bin/env bash
# Run a command against Mohamad's Modal workspace (hajuj) from Devin. See docs/modal-mohamad.md.
#   bash tools/modal_mohamad.sh modal run -m tools.eval.modal_engine::bench
# Devin's secrets are stored with a _MOHAMAD suffix (MODAL_TOKEN_ID_MOHAMAD, ...) so they never shadow the team
# workspace's token. This maps every MODAL_*_MOHAMAD / RC_*_MOHAMAD variable to its plain name for this one command.
set -euo pipefail

while IFS='=' read -r name _; do
  case "$name" in
    MODAL_*_MOHAMAD|RC_*_MOHAMAD) export "${name%_MOHAMAD}=${!name}" ;;
  esac
done < <(env)

if [ -z "${MODAL_TOKEN_ID:-}" ] || [ -z "${MODAL_TOKEN_SECRET:-}" ]; then
  echo "modal_mohamad: MODAL_TOKEN_ID_MOHAMAD / MODAL_TOKEN_SECRET_MOHAMAD are not set in this session" >&2
  exit 2
fi
unset MODAL_PROFILE  # a profile must not pick another workspace; the token decides
export RC_MODAL_WORKSPACE="${RC_MODAL_WORKSPACE:-hajuj}"
export RC_MODAL_MAX_GPUS="${RC_MODAL_MAX_GPUS:-40}"
export RC_PERSON="${RC_PERSON:-Devin}"
exec "$@"

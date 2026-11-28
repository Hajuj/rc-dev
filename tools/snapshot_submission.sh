#!/usr/bin/env bash
# One-commit snapshot of submission/ in ../rc-snapshot, for practice and for the public submission repo.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"; cd "$ROOT"
[ -z "$(git status --porcelain -- submission)" ] || { echo "Commit submission/ first."; exit 1; }
bad="$(find submission -type f \( -name '*.so' -o -name '*.dylib' -o -name '*.safetensors' -o -name '*.pt' -o -name '*.pth' -o -name '*.bin' -o -name '*.ckpt' -o -name '*.zip' -o -name '*.tar*' -o -name '*.whl' -o -size +20M \) -print)"
[ -z "$bad" ] || { echo "Not allowed in the code repo:"; echo "$bad"; exit 1; }
[ -z "$(find submission -type l -print)" ] || { echo "Symlinks are rejected."; exit 1; }
BR="sub-$(date +%m%d-%H%M)-$(git rev-parse --short HEAD)"
OUT="$(cd .. && pwd)/rc-snapshot"
rm -rf "$OUT"; mkdir -p "$OUT"; cp -R submission/. "$OUT/"
cd "$OUT"; git init -q -b "$BR"; git add -A; git commit -q -m "$BR"
echo "Snapshot: $OUT"; echo "Branch:   $BR"; echo "Commit:   $(git rev-parse HEAD)"

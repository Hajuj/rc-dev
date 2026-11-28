#!/usr/bin/env bash
# Unzip the contestant pack into pack/ (git-ignored), unmodified. Usage: bash tools/get_pack.sh <zip>
set -euo pipefail
zip=${1:?usage: tools/get_pack.sh reality-check-contestant-pack.zip}
zip=$(cd "$(dirname "$zip")" && pwd)/$(basename "$zip")
cd "$(git rev-parse --show-toplevel)"
if [ -e pack ]; then echo "pack/ already exists; remove it first" >&2; exit 1; fi
tmp=$(mktemp -d)
unzip -q "$zip" -d "$tmp"
top=$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -1)
mkdir pack
cp -a "$top/." pack/
rm -rf "$tmp"
echo "pack/ ready, published from $(cat pack/PUBLISHED_FROM 2>/dev/null || echo unknown)"

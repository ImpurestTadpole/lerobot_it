#!/usr/bin/env bash
# Fetch batchplan's source at the tag pyproject.toml pins, for its test robots (assets/) and scripts
# (validate_lerobot.py, replay_mujoco.py). The library itself comes from the `batches` wheel.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
TAG="v$(grep -oP '"batches==\K[0-9.]+' "$HERE/pyproject.toml")"
DEST="$HERE/third_party/batchplan"
if [[ -f "$DEST/.tag" && "$(cat "$DEST/.tag")" == "$TAG" ]]; then
    echo "batchplan $TAG already in $DEST"
    exit 0
fi
rm -rf "$DEST" && mkdir -p "$DEST"
curl -sSL "https://github.com/natsuku-lab/batchplan/archive/refs/tags/$TAG.tar.gz" | tar xz -C "$DEST" --strip-components=1
echo "$TAG" > "$DEST/.tag"
echo "batchplan $TAG -> $DEST"

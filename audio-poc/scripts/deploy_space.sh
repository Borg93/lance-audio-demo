#!/usr/bin/env bash
# Build the wall against an archive export in a Hugging Face bucket and upload it to a static Space.
#   scripts/deploy_space.sh                      # defaults below
#   SPACE=user/space DATA_BASE=https://…/eg2/ scripts/deploy_space.sh
# The Space keeps whatever visibility it has; this only replaces its files.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
SPACE="${SPACE:-Riksarkivet/presskonferenser}"
DATA_BASE="${DATA_BASE:-https://huggingface.co/buckets/Riksarkivet/press-conference-videos/resolve/eg2/}"
cd "$here"
VITE_DATA_BASE="$DATA_BASE" bun run build
rm -rf build/dev                                    # the worker test page is for development only
cp scripts/space_readme.md build/README.md
# Browsers without WebGPU cannot draw the wall: app.html sends them to this plain card page (keyword search).
cp ../web/eg2/space/index.html build/simple.html
hf upload "$SPACE" build . --repo-type space --delete "*"

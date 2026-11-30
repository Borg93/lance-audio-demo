#!/usr/bin/env bash
# Fetch the demo data of the webml-community/embeddinggemma-2-webgpu Space into static/data:
# the three float16 indexes (N x 768), the audio clips and posters, the HDR environment map and the fonts,
# and the item manifests that the Space ships inside its worker bundle (written out as JSON).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git clone -q https://huggingface.co/spaces/webml-community/embeddinggemma-2-webgpu "$work/space"
(cd "$work/space" && git lfs pull)
out="$here/static/data"
mkdir -p "$out"
cp "$work/space/local/data/"*.f16 "$out/"
cp -r "$work/space/local/data/audio" "$work/space/local/data/video" "$out/"
cp "$work/space/studio.hdr" "$out/"
mkdir -p "$here/static/fonts" && cp "$work/space/fonts/"*.ttf "$here/static/fonts/"
bun "$here/scripts/extract_manifests.mjs" "$work/space/assets/"worker-*.js "$out"

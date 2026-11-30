#!/usr/bin/env bash
# Upload the card previews to the bucket as five parallel syncs over different groups of videos.
# One sync handles about 1,400 small files a minute; five in parallel finish the 285,000 files much sooner.
cd "$(dirname "$0")/../.." || exit 1
DEST=hf://buckets/Riksarkivet/press-conference-videos/eg2/clips
up() { n=$1; shift; args=(); for p in "$@"; do args+=(--include "${p}*"); done
  hf buckets sync input/eg2_previews "$DEST" "${args[@]}" > "logs/eg2_clips_upload_$n.log" 2>&1; echo "part $n done"; }
up A T00002 T00003 T00004 T00005 &
up B T00006 T00007 T00008 &
up C T00009 T00010 &
up D T00011 T00012 T00013 &
up E T00014 T00015 T00016 T00017 T00018 T00019 &
wait

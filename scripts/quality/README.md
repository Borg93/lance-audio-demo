# Noise pruning tools

Tools for finding junk in the press-conference videos (black screens, info slides, test cards,
dead air, filler transcripts) and deciding what to prune. **Nothing here modifies the videos or
the original Lance tables.** Flags and measurements go to new tables/files; decisions go to an
append-only log.

All Python commands use a throwaway environment (the project env needs `lance-graph`, which has
no ARM wheel):

```bash
PY="uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas --with pillow python"
```

## Pipeline

| Step | Command | Writes |
|---|---|---|
| 1. Flags per chunk (transcript, captions, frame similarity) | `$PY scripts/quality/chunk_signals.py` | `transcripts_v2.lance/chunk_signals.lance` |
| 2. Measure every video (brightness, motion, loudness every 0.5 s; resumable) | `python3 scripts/quality/measure_media.py --workers 8` | `input/quality_timeline/*.json` |
| 3. Export for the tool (points, thumbnails, similarity index) | `$PY scripts/quality/build_atlas_tool.py` | `input/atlas_tool/data/` |
| 4. Export the video-level data (no-transcript stretches, per-video summary, timelines) | `$PY scripts/quality/build_atlas_video.py` | `input/atlas_tool/data/video.json`, `timeline/` |
| 5. Run the tool | `bun scripts/quality/serve.ts` | serves `http://localhost:8765/atlas/` |

After more videos have been measured (step 2), refresh with
`$PY scripts/quality/build_atlas_tool.py --stats-only` and step 4. If the dataset itself changes,
delete `input/atlas_tool/data/` and rerun step 3.

On a remote machine, tunnel first: `ssh -L 8765:localhost:8765 <host>`.

## The tool (`/atlas/`)

- **Map**: every transcribed chunk as a point, laid out by its frame embedding (also captions,
  transcript text). Zoom in for thumbnails. Select with the lasso, a cluster, **Select by rule**
  (flags, measured black / still / silent share, words per second, alignment score, video title)
  or **Find similar frames** (the selection's look-alikes in every video).
- **No transcript**: stretches of 30 s or more that have no transcript and therefore no point on
  the map, grouped by what was measured there (dead air, silent with a moving picture, sound).
- **Videos**: one row per video, including the ones never transcribed, with a start-to-end strip
  and whole-video decisions.
- **Player**: a short clip cut on demand, plus the video's timeline (transcript, picture, sound).
  Click the timeline to play from there; drag on the lower strip to mark any range.

Decisions are `prune` (cut this time range), `picture` (keep audio and transcript, drop the
picture) and `keep`. They are appended to `input/atlas_tool/labels.jsonl` as
`{key, file, start, end, label, at, source}`; the latest line per key wins and `clear` removes a
decision. Keys are `doc_id:chunk_id` for chunks and `gap|range|video:<file>:<start>:<end>` for
time ranges. Applying the decisions (a filtered copy of the tables, or trimmed videos) is not
built yet.

## Thresholds

`build_atlas_tool.py` holds the three thresholds on the raw measurements (`BLACK_YMAX`,
`STILL_YDIF`, `SILENT_DB`) with the calibration they came from. "Still" only catches digitally
frozen pictures: a noisy analogue slide still measures as moving, so slides are found through
captions and frame similarity instead. "Silent" is a level (below −60 dB), not a speech detector:
some recordings are simply very quiet, and their chunks are real speech. Where there is no
transcript either, it is dead air.

## Older pieces

`build_review.py`, `cut_clips.py`, `build_cut_plan.py` and `review/index.html` are the first
review page and the phone cut-plan page. The atlas tool replaces them for day-to-day work.

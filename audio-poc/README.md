# audio-poc — Archive Wall

A prototype for searching archive films (press conferences and the like) by what is shown and said. Every item is a
small television on an endless wall; you search with words, a picture, a sound or a film, and the closest items
gather in the middle. Opening a set plays it with its transcript and its speakers.

It follows the Hugging Face Space
[webml-community/embeddinggemma-2-webgpu](https://huggingface.co/spaces/webml-community/embeddinggemma-2-webgpu),
rebuilt from its bundle: the same model, index, search and camera, a renderer ported from its WebGL2 shaders to
TypeGPU, equal 4:3 cards instead of justified rows, and a retro television look.

## Run

```sh
bun install
bun run data      # fetch the Space's demo index and media into static/data (not in git)
bun run dev       # http://localhost:5173
```

Needs a browser with WebGPU (recent Chrome or Edge). The model (`onnx-community/embeddinggemma-2-ONNX`, q4) downloads
from Hugging Face on first load and is cached by the browser.

`bun run check` (types), `bun run lint` (oxlint with the rsvelte and TypeGPU rules), `bun run fmt` (rsvelte-fmt and
oxfmt).

## How it works

| Part          | Where                             | What                                                                                                                                                                                                                                                                                                                                                                                                               |
| ------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Search worker | `src/lib/search/search.worker.ts` | EmbeddingGemma 2 on WebGPU embeds the query (text gets `task: search result \| query: `); a top-60 cosine search over the precomputed float16 index, audio scores shifted by 0.08, hits under 0.65 dropped. A port of the Space's worker.                                                                                                                                                                          |
| Index         | `static/data/*.f16` + `*.json`    | One 768-float row per item, computed ahead of time. Only the query is embedded in the browser.                                                                                                                                                                                                                                                                                                                     |
| Wall          | `src/lib/field/`                  | `layout.ts` (the repeating 4:3 grid, results in rings around the centre), `navigation.ts` (the Space's easing, inertia, parallax and zoom), `renderer.ts` (TypeGPU: one instanced draw; the Space's sphere wrap, bevel, chromatic refraction and HDR reflection, plus bezel, scanlines, barrel, phosphor tint, snow and a lamp), `media.ts` (pictures in a texture array, the nearest 8 films looping 3.5 s live). |
| Viewer        | `src/lib/viewer/`                 | Television player, transport, transcript synced word by word, speaker lanes. Ported from the workbench explorer (`frontend/app/src/lib/explore`, `#lib/media/time`), without Pixi.                                                                                                                                                                                                                                 |

### A film's transcript and speakers

Each film may name a sidecar JSON (`sidecar` in `video.json`), the output of an ASR + diarization pass:

```json
{
	"language": "sv",
	"speakers": { "SPEAKER_00": "Olof Palme" },
	"segments": [
		{
			"start": 0.0,
			"end": 4.2,
			"speaker": "SPEAKER_00",
			"text": "Mina damer och herrar …",
			"words": [{ "start": 0.0, "end": 0.4, "text": "Mina" }]
		}
	]
}
```

A card loops 3.5 s of its film from 40% in, live in the browser, for the 8 films nearest the middle of the view.

## Checks

Run `bash e2e/make-fixtures.sh` once (ffmpeg). `e2e/` drives a Chromium pinned to GPU 0 (never GPU 2) (`DRI_PRIME`, Mesa device-select) with WebGPU on Vulkan:

```sh
bun e2e/search-check.mjs                       # model loads, text queries return hits
bun e2e/page-shot.mjs / out.png wait:6000      # the wall, canvas read back into the screenshot
SIDECARS=1 bun e2e/page-shot.mjs / out.png wait:3000 "search:waves" "click:720,450" wait:6000
```

The sandbox these run in intercepts TLS to Unsplash, Pexels and Wikimedia, so the checks serve local stills and
test-pattern clips (`e2e/fixtures/`) in their place and a made-up transcript for the films; a normal browser loads the
real media.

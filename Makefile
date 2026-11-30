# ─── ratch dev helpers ────────────────────────────────────────────────
# All paths are relative to the project root. Override on the CLI:
#   make search Q='spring of hope'

DB       ?= ./transcripts_v2.lance
LOG_DIR  ?= ./logs
TABLE    ?= chunks
SAMPLE   ?= output/alignments/*.json   # produced by `make transcribe`

# ─── Corpus defaults (override on CLI: make pipeline LANGUAGE=en) ───────────
# `:=` instead of `?=` for LANGUAGE/AUDIO_DIR because GNU make's `?=` respects
# environment variables, and `LANGUAGE` is a Linux locale env var (e.g.
# "en_US:en") that bleeds in and corrupts our paths. `:=` lets command-line
# overrides still work but ignores the environment.
LANGUAGE        := sv
AUDIO_DIR       := ./input/$(LANGUAGE)
OUTPUT_ROOT     := ./output/$(LANGUAGE)
ALIGNMENTS      := $(OUTPUT_ROOT)/alignments
THUMBNAILS_DIR  ?= ./thumbnails
METADATA_CSV    ?= ./video_batcher.csv
HF_BUCKET       ?=                       # e.g. gborg/ratch-demo
GPU             ?= 2

.PHONY: help check-deps bootstrap install lock \
	transcribe detect-language thumbnail \
	ingest ingest-with-media ingest-full reindex-fts \
	pipeline pipeline-sharded pipeline-multimodal \
	embed-server rerank-server embed-server-docker rerank-server-docker vllm-stop kernels-prepare embed-chunks extract-chunk-frames embed-chunk-frames speaker-turns \
	embed-speaker-turns build-speakers cluster-speakers \
	caption-chunk-frames embed-captions captions topics \
	eg2-quality eg2-smoke eg2-embed eg2-export eg2-bm25 eg2-static \
	atlas atlas-visual atlas-caption atlas-all features-all stack-up stack-down \
	compact maintain e2e-smoke backend services-up services-down frontend frontend-build frontend-dev dev \
	seed-annotations annotate \
	hf-upload-db hf-upload-videos hf-upload-all hf-download-db hf-download-all \
	reingest search query shell clean clean-db clean-run reset download \
	shards caption-server pipeline-plan pipeline-run pipeline-index features-all-ray \
	hf-upload-alignments hf-upload-thumbnails seed-annotations

help:                 ## Show this help (default).
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z0-9_-]+:.*?## / {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# ─── Bootstrap / prereqs ────────────────────────────────────────────────────
check-deps:           ## Verify system prereqs (uv, ffmpeg) and print install hints.
	@echo "── Checking system dependencies ────────────────────────────────"
	@command -v uv >/dev/null 2>&1 && echo "  ✓ uv       ($$(uv --version | head -1))" \
		|| (echo "  ✗ uv        — install:  curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1)
	@command -v ffmpeg >/dev/null 2>&1 && echo "  ✓ ffmpeg   ($$(ffmpeg -version | head -1 | awk '{print $$1, $$2, $$3}'))" \
		|| echo "  ⚠  ffmpeg  — required for `make transcribe` and `make ingest-with-media`.\n              Install:  sudo apt install ffmpeg   (Linux)\n                        brew install ffmpeg         (macOS / linuxbrew)"
	@command -v hf >/dev/null 2>&1 && echo "  ✓ hf CLI   ($$(hf --version 2>/dev/null | head -1))" \
		|| echo "  ⚠  hf CLI  — only needed for pyannote VAD. `pip install huggingface_hub[cli]`\n              then `hf auth login`, or pass VAD=silero."
	@nvidia-smi >/dev/null 2>&1 && echo "  ✓ NVIDIA GPU ($$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))" \
		|| echo "  ⚠  no NVIDIA GPU detected — kb-whisper-large will be very slow on CPU.\n              Use smaller models (kb-whisper-base, whisper-base) or pass DEVICE=cpu."
	@echo "─────────────────────────────────────────────────────────────────"

bootstrap: check-deps install  ## One-shot: verify system + install all Python deps.
	@echo ""
	@echo "✓ Bootstrap complete."
	@echo ""
	@echo "Next steps:"
	@echo "  1. (optional) hf auth login                       # only if using pyannote VAD"
	@echo "  2. make transcribe AUDIO_DIR=/path/to/media        # produces output/alignments/*.json"
	@echo "  3. make reingest SAMPLE=output/alignments/*.json   # builds ./transcripts_v2.lance"
	@echo "  4. make search Q='your query'                      # sanity check"
	@echo ""

# ─── Environment ────────────────────────────────────────────────────────────
install:              ## Create a .venv and install all runtime deps via uv.
	uv sync

lock:                 ## Re-resolve dependencies and update uv.lock.
	uv lock

# ─── Transcribe (produces the JSON files that `ingest` consumes) ────────────
# Requires ffmpeg + a working HF token (for pyannote VAD).
# GPU strongly recommended for kb-whisper-large.
# Emits one JSON per audio file to $(OUTPUT_ROOT)/alignments/.
#   make transcribe LANGUAGE=en
#   make transcribe AUDIO_DIR=/path/to/sv-audio LANGUAGE=sv
LANGUAGE  ?= sv
MODEL     ?= KBLab/kb-whisper-large
VAD       ?= pyannote
DEVICE    ?= cuda
transcribe:           ## Run easytranscriber → writes output/alignments/*.json.
	uv run --extra models ratch transcribe \
		--audio-dir $(AUDIO_DIR) \
		--language  $(LANGUAGE) \
		--model     $(MODEL) \
		--vad       $(VAD) \
		--device    $(DEVICE)

detect-language:      ## Sort $(AUDIO_DIR)/*.{mp4,wav,…} into $(AUDIO_DIR)/<lang>/ subfolders.
	uv run --extra models ratch detect-language --audio-dir $(AUDIO_DIR) --device $(DEVICE)

# ─── Download from the Riksarkivet CSV (resumable, concurrent) ──────────────
download:             ## Bulk-download videos listed in $(METADATA_CSV) → $(AUDIO_DIR).
	uv run ratch download --csv $(METADATA_CSV) --output-dir $(AUDIO_DIR) --concurrency 6

# ─── Thumbnails (ffmpeg frame extraction) ───────────────────────────────────
thumbnail:            ## Render one JPEG per video under $(AUDIO_DIR) → $(THUMBNAILS_DIR).
	uv run ratch thumbnail --input-dir $(AUDIO_DIR) --output-dir $(THUMBNAILS_DIR)

# ─── Ingest ─────────────────────────────────────────────────────────────────
ingest:               ## Ingest $(SAMPLE) into $(DB) (append).
	uv run ratch --db $(DB) --table $(TABLE) ingest $(SAMPLE)

reingest: clean-db ingest  ## Nuke the DB first, then ingest — safe to re-run.

# Embed the raw source media (mp3/mp4/wav/…) as a Lance blob-v2 column.
# Adds a second `documents` table alongside `chunks` — one row per source
# file, bytes loaded lazily via `ds.take_blobs("media_blob", ...)`.
#   make ingest-with-media AUDIO_ROOT=./examples
ingest-with-media:    ## Ingest $(SAMPLE) AND embed source media in the `documents` table.
	@test -n "$(AUDIO_ROOT)" || (echo "Set AUDIO_ROOT=/path/to/media-dir"; exit 2)
	uv run ratch --db $(DB) --table $(TABLE) ingest --audio-root $(AUDIO_ROOT) $(SAMPLE)

# ─── Full-corpus ingest (metadata CSV + thumbnails + Swedish FTS) ───────────
# Every row's media_uri is set from --audio-root (→ file:///abs/path/...mp4)
# by default. Override with MEDIA_BASE_URI for remote storage:
#   make ingest-full MEDIA_BASE_URI=hf://buckets/you/ratch-videos/
#   make ingest-full MEDIA_BASE_URI=s3://bucket/videos/
MEDIA_BASE_URI ?=
ingest-full:          ## Ingest all $(ALIGNMENTS)/*.json with metadata + thumbnails + Swedish FTS.
	@test -d "$(ALIGNMENTS)" || (echo "$(ALIGNMENTS) does not exist — run `make transcribe` first."; exit 2)
	@test -f "$(METADATA_CSV)" || (echo "$(METADATA_CSV) not found"; exit 2)
	uv run ratch --db $(DB) --table $(TABLE) ingest \
		$(ALIGNMENTS)/*.json \
		--metadata-csv $(METADATA_CSV) \
		$(if $(wildcard $(THUMBNAILS_DIR)),--thumbnail-dir $(THUMBNAILS_DIR),) \
		$(if $(MEDIA_BASE_URI),--media-base-uri $(MEDIA_BASE_URI),--audio-root $(AUDIO_DIR)) \
		--fts-language Swedish

# ─── Rebuild only the FTS index (no re-ingest) ──────────────────────────────
FTS_LANGUAGE ?= Swedish
reindex-fts:          ## Rebuild the FTS index with a different language/config (fast).
	uv run ratch --db $(DB) --table $(TABLE) reindex-fts --language $(FTS_LANGUAGE)

# ─── Full pipeline on a single GPU ──────────────────────────────────────────
# Steps: transcribe → thumbnail → ingest-full. Assumes $(AUDIO_DIR) already
# populated (via `make download` or manual copies). Forces $(LANGUAGE) with
# silero VAD for reproducibility — override to use pyannote.
pipeline:             ## Transcribe + thumbnail + ingest for $(LANGUAGE) on GPU $(GPU).
	@echo "── 1/3 transcribe ──────────────────────────────────────────────"
	CUDA_VISIBLE_DEVICES=$(GPU) uv run --extra models ratch transcribe \
		--audio-dir $(AUDIO_DIR) --language $(LANGUAGE) --vad $(VAD) \
		--output-root $(OUTPUT_ROOT)
	@echo "── 2/3 thumbnails ──────────────────────────────────────────────"
	$(MAKE) thumbnail
	@echo "── 3/3 ingest ──────────────────────────────────────────────────"
	$(MAKE) ingest-full

# ─── Sharded pipeline across 3 GPUs ────────────────────────────────────────
# Pre-split $(AUDIO_DIR) into shard subdirs, then run transcribe on each in
# parallel. You still need to run thumbnail + ingest-full afterwards.
#   make pipeline-sharded                       (splits automatically)
#   make pipeline-sharded SHARDS=4              (4-way split, 4 GPUs)
SHARDS ?= 3
shards:               ## Split $(AUDIO_DIR)/*.mp4 round-robin into $(AUDIO_DIR)/shard{0..}.
	@for i in $$(seq 0 $$(($(SHARDS)-1))); do mkdir -p $(AUDIO_DIR)/shard$$i; done
	@cd $(AUDIO_DIR) && ls *.mp4 2>/dev/null | awk -v n=$(SHARDS) '{print ((NR-1)%n)"\t"$$0}' \
		| while IFS=$$'\t' read s f; do mv "$$f" "shard$$s/"; done
	@for i in $$(seq 0 $$(($(SHARDS)-1))); do \
		printf "  shard%s: %s files\n" "$$i" "$$(ls $(AUDIO_DIR)/shard$$i/*.mp4 2>/dev/null | wc -l)"; \
	done

pipeline-sharded: shards  ## Transcribe all $(SHARDS) shards in parallel (one GPU each).
	@echo "Launching $(SHARDS) transcribe processes (one per GPU)."
	@echo "Watch progress with: tail -f $(OUTPUT_ROOT)/shard{0..$$(($(SHARDS)-1))}.log"
	@for i in $$(seq 0 $$(($(SHARDS)-1))); do \
		CUDA_VISIBLE_DEVICES=$$i nohup uv run --extra models ratch transcribe \
			--audio-dir $(AUDIO_DIR)/shard$$i --language $(LANGUAGE) --vad $(VAD) \
			--output-root $(OUTPUT_ROOT) \
			> $(OUTPUT_ROOT)/shard$$i.log 2>&1 & \
		echo "  started GPU $$i (pid $$!) → $(OUTPUT_ROOT)/shard$$i.log"; \
	done
	@echo "All shards running in background. Run 'make thumbnail && make ingest-full' when done."

# ─── HuggingFace bucket sync ───────────────────────────────────────────────
# Requires `hf auth login` first. Buckets are the s3-like storage layer:
#   https://huggingface.co/docs/huggingface_hub/main/en/guides/buckets
# Set HF_BUCKET=your-namespace/your-bucket.
# ─── Viewer: Python backend + Bun frontend ──────────────────────────────────
BACKEND_HOST ?= 127.0.0.1
BACKEND_PORT ?= 8000
# `make frontend` builds + serves the app on this port via the Bun server
# (server.ts runs the svelte-adapter-bun build + proxies /api/* → the backend).
# Forward this port over SSH / your editor to reach it as localhost:5274.
# Prefer this over `frontend-dev` for remote use — no Vite recompile spinner.
FRONTEND_PORT ?= 5274

backend:              ## Run all three lance-media services (viewer/search/annotator).
	uv run ratch --db $(DB) serve --host $(BACKEND_HOST)

services-up:          ## Start viewer(:8101) + search(:8102) + annotator(:8103) detached.
	@for svc in viewer search annotator; do \
	  (MEDIA_DB=$(DB) nohup uv run python -c "from $$svc.main import run; run()" > /tmp/lance-$$svc.log 2>&1 &) ; done
	@sleep 6; for p in 8101 8102 8103; do curl -sf -o /dev/null http://127.0.0.1:$$p/livez && echo ":$$p up" || echo ":$$p DOWN"; done

# The lance-ns observability contract: the SDK activates ONLY under the
# opentelemetry-instrument launcher (this is how the pods run at merge).
# Requires a collector: set OTEL_EXPORTER_OTLP_ENDPOINT (+ OTEL_METRICS_EXPORTER=otlp
# — Python defaults metrics to none). Plain `services-up` stays launcher-free.
services-up-otel:     ## services-up under the OTel launcher (needs OTEL_EXPORTER_OTLP_ENDPOINT).
	@test -n "$(OTEL_EXPORTER_OTLP_ENDPOINT)" || (echo "Set OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector>:4317"; exit 2)
	@for svc in viewer search annotator; do \
	  (MEDIA_DB=$(DB) OTEL_SERVICE_NAME=lance-media-$$svc OTEL_METRICS_EXPORTER=otlp \
	   OTEL_PYTHON_FASTAPI_EXCLUDED_URLS=/livez,/readyz \
	   nohup uv run opentelemetry-instrument python -c "from $$svc.main import run; run()" > /tmp/lance-$$svc.log 2>&1 &) ; done
	@sleep 6; for p in 8101 8102 8103; do curl -sf -o /dev/null http://127.0.0.1:$$p/livez && echo ":$$p up" || echo ":$$p DOWN"; done

services-down:        ## Stop the three services by port.
	@for p in 8101 8102 8103; do kill $$(lsof -ti :$$p) 2>/dev/null || true; done; echo stopped

# Turborepo workspace: the app lives in apps/media, shared config in packages/config.
FRONTEND_DIR    ?= ./frontend
FRONTEND_APP    ?= $(FRONTEND_DIR)/apps/media
FRONTEND_BUILD  ?= $(FRONTEND_APP)/build

frontend-build:       ## Build the app via turbo (svelte-adapter-bun → apps/media/build).
	cd $(FRONTEND_DIR) && bun install --silent && bun run build

frontend-dev:         ## Run the dev server with HMR via turbo (vite).
	cd $(FRONTEND_DIR) && bun install --silent && bun run dev

frontend: frontend-build  ## Build then serve the app via the Bun proxy (server.ts).
	cd $(FRONTEND_APP) && bun run server.ts \
		--root ./build \
		--port $(FRONTEND_PORT)

# ─── Multimodal embeddings (Phase 1+2 of the multimodal plan) ───────────────
# Long-running vLLM HTTP servers serve Qwen3-VL-Embedding-2B + Reranker-2B.
# CLI commands and the FastAPI backend are clients of these servers.
# Online inference: model loads once, stays warm across all uses.
# Ports are parameterized (EMBED_PORT/RERANK_PORT) because :8001 is commonly
# squatted by other dev stacks (e.g. the lance-ns lineage-api container maps
# host 8001) — override with `make embed-server EMBED_PORT=8011` and the URLs
# follow automatically.
EMBED_BACKEND   ?= vllm
EMBED_PORT      ?= 8001
RERANK_PORT     ?= 8002
EMBED_URL       ?= http://127.0.0.1:$(EMBED_PORT)
RERANK_URL      ?= http://127.0.0.1:$(RERANK_PORT)
# Both vLLM servers run on the SAME GPU by default (override the card with
# `make embed-server VLLM_GPU=N`). Two 2B models co-locate fine at ~0.45
# mem-frac each (~88 GB on a 96 GB card).
# IMPORTANT: start them SEQUENTIALLY — bring the embed server fully up before
# launching the reranker. Launching both at once trips vLLM's memory-profiling
# race (one server freeing GPU memory mid-init aborts the other's profile_run).
VLLM_GPU        ?= 0
EMBED_GPU       ?= $(VLLM_GPU)
RERANK_GPU      ?= $(VLLM_GPU)
EMBED_MEM_FRAC  ?= 0.45
RERANK_MEM_FRAC ?= 0.45

# Caption model — a generative VLM (Gemma 4) you ALREADY run locally on :8003.
# ratch is only a CLIENT of it: `ratch feature caption` POSTs frames to this
# URL. We do NOT start the server (no Make target spins one up) — point these at
# wherever your Gemma serves. The client also honours MEDIA_CAPTION_URL/MODEL.
CAPTION_URL      ?= http://127.0.0.1:8003
CAPTION_MODEL    ?= google/gemma-4-31B-it
# Resume sidecar for captioning. A 145k-frame Gemma pass takes hours; this makes
# it crash-resumable (each caption persisted to {CAPTION_CKPT}.values.jsonl as it's
# produced), so a killed run picks up where it left off instead of recomputing.
CAPTION_CKPT     ?= $(DB).caption.ckpt

# vLLM version pin — set to 0.22.0 (one pinned build across both the uvx and
# Docker routes; see docs/INVESTIGATION.md on why a single build matters).
# Caveats to verify on your box (we can't test without the GPU):
#   * vLLM >= 0.20 requires NVIDIA driver >= 575 (CUDA 12.9). If the host driver
#     only supports CUDA 12.8, the native (uvx) server "driver too old"-crashes at
#     engine init — use the Docker variant (bundles its own CUDA) in that case.
#   * Re-check the Qwen3-VL deepstack image-embed path: 0.22.0 may fix or shift
#     the warmup-buffer overflow — confirm the image pixel-pin matches the
#     server's vision-token count (the 448-vs-392 mismatch in INVESTIGATION.md).
# The HF `kernels` package + FA3 cache (see `kernels-prepare`) remains the
# workaround for the Blackwell sm_120 FA2/PTX gap; keep that infrastructure.
VLLM_PIN ?= vllm==0.22.0
VLLM_ENV ?=
VLLM_INDEX ?=

# Docker variant — uses the official vllm/vllm-openai image which bundles
# its own CUDA toolkit + userspace, sidestepping host driver/toolkit
# mismatches. Recommended path on Blackwell with driver 12.8.
VLLM_IMAGE    ?= vllm/vllm-openai:v0.22.0
HF_CACHE      ?= $(HOME)/.cache/huggingface

# Docker 27+ resolves `--gpus all` through CDI for ALL vendors and aborts
# with "AMD CDI spec not found" on NVIDIA-only hosts. Pass the device by
# CDI name directly — only enumerates the requested vendor.

embed-server-docker:  ## Run vLLM embedding server in Docker (no driver pin).
	# Confirmed vLLM 0.20.0 bug: warmup ignores `mm_processor_kwargs` and
	# sizes the deepstack buffer for ITS OWN dummy image (~218 tokens here),
	# while runtime honours the kwargs. Setting min==max=200704 px gave 224
	# runtime tokens which still overflows the 218-token warmup buffer.
	# Workaround: pin the runtime image to a value comfortably *below* the
	# warmup ceiling. 14*28 = 392 px square → 14×14 = 196 vision tokens.
	# 22-token headroom under the typical 218-token warmup buffer.
	docker run --rm -it \
		--device=nvidia.com/gpu=$(EMBED_GPU) --ipc=host \
		-p 8001:8001 \
		-v $(HF_CACHE):/root/.cache/huggingface \
		--name ratch-embed \
		$(VLLM_IMAGE) \
		--model Qwen/Qwen3-VL-Embedding-2B \
		--runner pooling --port 8001 --enable-prefix-caching \
		--dtype bfloat16 --gpu-memory-utilization $(EMBED_MEM_FRAC) \
		--max-model-len 8192 \
		--limit-mm-per-prompt.image 1 \
		--limit-mm-per-prompt.video 0 \
		--mm-processor-kwargs '{"min_pixels": 153664, "max_pixels": 153664}'
		# NOTE (2B + vLLM 0.22.0): the 392px / 153664-px pin above + the client
		# _IMAGE_SIDE were derived for the 8B on 0.20.0 — re-verify the vision-token
		# count for the 2B tower before trusting the image-embed path (INVESTIGATION.md).

rerank-server-docker: ## Run vLLM reranker server in Docker (no driver pin).
	# Reranker is text-only in ratch (cross-encoder over query/doc strings),
	# so we disable image+video profiling — frees ~1 GB and skips the
	# multimodal warmup that would otherwise size a deepstack buffer for
	# inputs we never send.
	docker run --rm -it \
		--device=nvidia.com/gpu=$(RERANK_GPU) --ipc=host \
		-p 8002:8002 \
		-v $(HF_CACHE):/root/.cache/huggingface \
		-v $(PWD)/src/ratch/retrieval/qwen3_vl_reranker.jinja:/templates/qwen3_vl_reranker.jinja:ro \
		--name ratch-rerank \
		$(VLLM_IMAGE) \
		--model Qwen/Qwen3-VL-Reranker-2B \
		--runner pooling --port 8002 \
		--dtype bfloat16 --gpu-memory-utilization $(RERANK_MEM_FRAC) \
		--max-model-len 4096 \
		--limit-mm-per-prompt '{"image": 0, "video": 0}' \
		--hf_overrides '{"architectures":["Qwen3VLForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' \
		--chat-template /templates/qwen3_vl_reranker.jinja

vllm-stop:            ## Stop the Docker vLLM containers.
	-docker stop ratch-embed ratch-rerank 2>/dev/null

# vLLM runs in a `uvx`-managed ephemeral env so its torch/torchaudio pins
# don't fight our cu128 ones. First launch downloads vLLM into uv's tool
# cache; subsequent launches reuse it.
kernels-prepare:      ## Pre-download FA3 kernels from HF hub (one-time, ~200 MB).
	@echo "→ Fetching FlashAttention-3 prebuilt kernels for sm_120 …"
	uvx --python 3.12 --with "kernels" --with "torch" python -c \
		"from kernels import get_kernel; m = get_kernel('kernels-community/flash-attn3'); print('✓ FA3 cached:', m.__name__)" || \
		(echo "Hint: 'hf auth login' if the repo gates downloads."; exit 1)
	@echo "✓ Kernels cached under ~/.cache/huggingface/hub/. Now run: make embed-server"

embed-server:         ## Start vLLM Qwen3-VL-Embedding-2B (port 8001) on GPU $(EMBED_GPU).
	CUDA_VISIBLE_DEVICES=$(EMBED_GPU) $(VLLM_ENV) \
	uvx --python 3.12 $(VLLM_INDEX) --from "$(VLLM_PIN)" vllm serve Qwen/Qwen3-VL-Embedding-2B \
		--runner pooling --port $(EMBED_PORT) --enable-prefix-caching \
		--dtype bfloat16 --gpu-memory-utilization $(EMBED_MEM_FRAC) \
		--max-model-len 8192 \
		--limit-mm-per-prompt '{"image": 1}' \
		--mm-processor-kwargs '{"min_pixels": 153664, "max_pixels": 153664}'

# Reranker requires an explicit chat template + hf_overrides per the model
# card to wire up the no/yes classification head and /v1/rerank endpoint.
rerank-server:        ## Start vLLM Qwen3-VL-Reranker-2B (port 8002) on GPU $(RERANK_GPU).
	CUDA_VISIBLE_DEVICES=$(RERANK_GPU) $(VLLM_ENV) \
	uvx --python 3.12 $(VLLM_INDEX) --from "$(VLLM_PIN)" vllm serve Qwen/Qwen3-VL-Reranker-2B \
		--runner pooling --port $(RERANK_PORT) \
		--dtype bfloat16 --gpu-memory-utilization $(RERANK_MEM_FRAC) \
		--max-model-len 4096 \
		--limit-mm-per-prompt '{"image": 0, "video": 0}' \
		--hf_overrides '{"architectures":["Qwen3VLForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' \
		--chat-template ./src/ratch/retrieval/qwen3_vl_reranker.jinja

# Caption VLM — the live corpus was captioned by an external Gemma-4-31B on
# :8003 (never started by this repo; no local weights). For local/baseline runs
# serve a small Qwen3-VL instruct there instead and point the caption feature at
# it via MEDIA_CAPTION_MODEL=$(CAPTION_SERVE_MODEL). Parity (LANCE_MEDIA_MERGE
# P1.7) only needs the old and new pipeline runs to share the SAME captioner.
CAPTION_SERVE_MODEL ?= Qwen/Qwen3-VL-2B-Instruct
CAPTION_GPU         ?= 1
CAPTION_SERVE_MEM_FRAC ?= 0.45
caption-server:       ## Start a local caption VLM (port 8003) on GPU $(CAPTION_GPU).
	# VLLM_USE_FLASHINFER_SAMPLER=0: the generative sampler JIT-compiles via
	# flashinfer, which needs nvcc/CUDA_HOME — absent on this box. Torch-native
	# sampling is the supported fallback (pooling servers never hit this path).
	CUDA_VISIBLE_DEVICES=$(CAPTION_GPU) VLLM_USE_FLASHINFER_SAMPLER=0 $(VLLM_ENV) \
	uvx --python 3.12 $(VLLM_INDEX) --from "$(VLLM_PIN)" vllm serve $(CAPTION_SERVE_MODEL) \
		--port 8003 --enable-prefix-caching \
		--dtype bfloat16 --gpu-memory-utilization $(CAPTION_SERVE_MEM_FRAC) \
		--max-model-len 8192 \
		--limit-mm-per-prompt '{"image": 1}'

embed-chunks:         ## Embed chunks.text → text_embedding column + IVF_PQ index.
	uv run --extra multimodal ratch --db $(DB) feature text_embedding --url $(EMBED_URL)

extract-chunk-frames: ## One JPEG per chunk.start into chunk_frames (Ray actor pool).
	uv run ratch --db $(DB) extract-chunk-frames --audio-root $(AUDIO_DIR)

embed-chunk-frames:   ## Embed each chunk's frame → frame_embedding + IVF_PQ index.
	uv run --extra multimodal ratch --db $(DB) feature frame_embedding --url $(EMBED_URL)

speaker-turns:        ## Diarize each video → speaker_turns.lance (who-spoke-when; needs pyannote + cached HF token).
	uv run --extra models ratch --db $(DB) extract-speaker-turns --audio-root $(AUDIO_DIR) $(if $(LIMIT),--limit $(LIMIT),)

embed-speaker-turns:  ## Per-turn WeSpeaker 256-d voiceprints → speaker_embeddings.lance (GPU; shardable).
	uv run --extra models ratch --db $(DB) embed-speaker-turns --audio-root $(AUDIO_DIR) $(if $(LIMIT),--limit $(LIMIT),)

build-speakers:       ## Duration-weighted centroid per (doc, label) → speakers.lance.
	uv run --extra models ratch --db $(DB) build-speakers

cluster-speakers:     ## Seeded EVōC over speakers → speaker_cluster (cross-video identities; needs atlas extra).
	uv run --extra atlas ratch --db $(DB) cluster-speakers --seed 42 --validate

caption-chunk-frames: ## Caption EXISTING frames → chunk_frames.caption (resumable; uses your Gemma at $(CAPTION_URL)).
	uv run --extra multimodal ratch --db $(DB) feature caption \
		--url $(CAPTION_URL) --model $(CAPTION_MODEL) --checkpoint $(CAPTION_CKPT)

embed-captions:       ## Embed chunk_frames.caption → caption_embedding + IVF_PQ index (needs embed-server).
	uv run --extra multimodal ratch --db $(DB) feature caption_embedding --url $(EMBED_URL)

# Caption pipeline: write the Swedish captions, then embed them for scene search.
# Reuses existing frames — run `extract-chunk-frames` first if chunk_frames is empty.
captions: caption-chunk-frames embed-captions  ## Caption frames + embed captions (scene search).

# ─── Atlas 2-D projections (EVōC; CPU-only, needs the `atlas` extra) ──────────
# Build the atlas_*_x/y/cluster columns the Atlas view reads. Run each after its
# embedding exists: text ← embed-chunks, visual ← embed-chunk-frames,
# caption ← embed-captions. EVōC is CPU-only (no GPU/embed-server needed).
atlas:                ## Text EVōC map (atlas_x/y/cluster) from chunks.text_embedding.
	uv run --extra atlas ratch --db $(DB) feature atlas
atlas-visual:         ## Visual EVōC map (atlas_img_*) from frame_embedding.
	uv run --extra atlas ratch --db $(DB) feature atlas --space visual
atlas-caption:        ## Caption EVōC map (atlas_cap_*) from caption_embedding.
	uv run --extra atlas ratch --db $(DB) feature atlas --space caption
atlas-all: atlas atlas-visual atlas-caption  ## All three atlas projections.

# The LOCAL sealed-env convenience: run the topics worker in its own env
# (runners/topics/pyproject.toml — toponymy pins transformers<5), then derive
# the hierarchy tree in ratch. The cluster path is `ratch feature topics` with
# RATCH_RAY_ENABLED=1 (ratch.core.jobs submits the same worker as a Ray Job).
topics:               ## Build Swedish topic layers (Toponymy, sealed env; needs atlas map + Gemma :8003 + embed :8001).
	uv run --project runners/topics python -m runners.topics.worker --db $(DB)
	uv run ratch --db $(DB) feature topic_tree

# ─── Complete feature DAG (everything the serving DB carries) ─────────────────
# The full multimodal + atlas + topics chain in dependency order. Assumes
# `ingest-full` already ran and the embed server (:8001) + your Gemma (:8003) are
# up. Each stage is resumable (skips populated rows). Hours of GPU for 145k rows.
# This is what `pipeline-multimodal` was missing (captions, atlas, topics).
features-all: embed-chunks extract-chunk-frames embed-chunk-frames speaker-turns captions atlas-all topics compact  ## Build every derived column on $(DB).

# Full multimodal indexing chain. Existing `pipeline` runs first, then the
# three new stages add the multimodal columns + indexes. Resumable: each
# new stage skips already-populated rows via `WHERE … IS NULL`.
pipeline-multimodal: pipeline embed-chunks extract-chunk-frames embed-chunk-frames compact

# ─── EmbeddingGemma 2 static WebGPU demo (docs/EG2_STATIC.md) ────────────────
# Re-embed with EG2 (own env, separate eg2_{text,clip,audio} tables — Qwen columns untouched),
# then export plain files the browser searches with no backend.
EG2_OUT        ?= ./web/eg2/public/data
EG2_DIM        ?= 256
EG2_QUANT      ?= int8
EG2_MODALITIES ?= text,clip,audio
EG2_MEDIA_BASE ?=                         # URL prefix for mp4s in the demo
EG2_LIMIT_DOCS ?=
EG2_KEEP_ONLY  ?= 1                       # 1 = skip black/silent chunks (needs eg2-quality first)
EG2_KEEP_FLAG   = $(if $(filter 1,$(EG2_KEEP_ONLY)),--keep-only,)

eg2-quality:          ## ffmpeg black/silence per chunk → $(DB)/chunk_quality.lance (CPU only).
	uv run python scripts/eg2/detect_quality.py --db $(DB) --audio-root $(AUDIO_DIR) \
		$(if $(EG2_LIMIT_DOCS),--limit-docs $(EG2_LIMIT_DOCS) --verbose,)

eg2-smoke:            ## Load EG2 + Swedish relevance sanity check (no writes).
	uv run --project runners/eg2 --with-editable . python -m runners.eg2.embed --db $(DB) --smoke

eg2-embed:            ## EG2 text/clip/audio vectors → $(DB)/eg2_{text,clip,audio}.lance (resumable; EG2_LIMIT_DOCS=N to benchmark).
	uv run --project runners/eg2 --with-editable . python -m runners.eg2.embed --db $(DB) \
		--audio-root $(AUDIO_DIR) --modalities $(EG2_MODALITIES) $(EG2_KEEP_FLAG) $(if $(EG2_LIMIT_DOCS),--limit-docs $(EG2_LIMIT_DOCS),)

eg2-export:           ## chunks + eg2_* → static vectors/rows/text shards in $(EG2_OUT).
	uv run python scripts/eg2/export_static.py --db $(DB) --out $(EG2_OUT) --dim $(EG2_DIM) \
		--quant $(EG2_QUANT) --media-base "$(EG2_MEDIA_BASE)" $(EG2_KEEP_FLAG) $(if $(EG2_LIMIT_DOCS),--limit-docs $(EG2_LIMIT_DOCS),)

eg2-bm25:             ## Build the Swedish-stemmed MiniSearch index → $(EG2_OUT)/bm25.json.
	cd scripts/eg2 && npm i --silent && node build_bm25.mjs $(abspath $(EG2_OUT))

eg2-static: eg2-quality eg2-embed eg2-export eg2-bm25  ## Whole static build: embed → export → bm25.

# ─── Ray Data pipeline (the distributed driver — Phase 1 of LANCE_MEDIA_MERGE) ─
# `ratch pipeline` runs registry stages as `read_lance → map_batches(actor pool)
# → driver-side commit`, replacing the ThreadPoolExecutor/`_shard` mechanisms.
# `plan` prints the stage DAG (shape/table/gate/client/actor·GPU); `run` executes
# one stage distributed; `index` builds IVF_PQ + FTS/BTREE via lance-ray. In prod
# (rask) the same entrypoint is submitted to KubeRay — see docs/RASK_LANDING.md.
STAGE ?= text_embedding
pipeline-plan:        ## Print the Ray stage DAG (shape, table, gate, client, actors×GPU).
	uv run ratch --db $(DB) pipeline plan
pipeline-run:         ## Run ONE Ray stage distributed. Usage: make pipeline-run STAGE=frame_embedding
	uv run --extra multimodal ratch --db $(DB) pipeline run $(STAGE) \
		--embed-url $(EMBED_URL) --caption-url $(CAPTION_URL) --audio-root $(AUDIO_DIR)
pipeline-index:       ## Build the standard indexes (IVF_PQ cosine + FTS/BTREE) distributed via lance-ray.
	uv run ratch --db $(DB) pipeline index

# Ray-native equivalent of `features-all`: every per-row column stage through the
# actor-pool driver (dependency order), then distributed indexing, then the two
# global fits (EVōC atlas + Toponymy topics stay single-driver — they can't be
# row-parallel), then compaction. Needs embed :8001/$(EMBED_URL) + Gemma :8003.
features-all-ray:     ## features-all via the Ray Data pipeline (ratch pipeline run per stage).
	$(MAKE) pipeline-run STAGE=text_embedding
	$(MAKE) pipeline-run STAGE=extract_frames
	$(MAKE) pipeline-run STAGE=frame_embedding
	$(MAKE) pipeline-run STAGE=caption
	$(MAKE) pipeline-run STAGE=caption_embedding
	$(MAKE) pipeline-run STAGE=diarize
	$(MAKE) pipeline-index
	$(MAKE) atlas-all
	$(MAKE) topics
	$(MAKE) compact

compact:               ## Compact $(TABLE)'s fragments + rebuild its indexes (run after bulk writes; TABLE=chunk_frames for frames).
	uv run ratch --db $(DB) --table $(TABLE) compact
	@echo "── multimodal indexing complete ────────────────────────────────"

maintain:              ## Prune old annotations-table versions (tagged milestones + latest survive; RETENTION_DAYS=14).
	uv run ratch --db $(DB) --table annotations maintain --older-than-days $(or $(RETENTION_DAYS),14)

E2E_DOCS        ?= 2
E2E_FRAME_LIMIT ?= 24
e2e-smoke:            ## Full-pipeline e2e on a tiny real sample → throwaway DB (needs embed-server on :8001).
	uv run --extra multimodal python scripts/e2e_smoke.py --docs $(E2E_DOCS) --frame-limit $(E2E_FRAME_LIMIT)

dev:                  ## Run backend + frontend together (tmux or two terminals).
	@echo "Run these in two terminals:"
	@echo "  1) make services-up"
	@echo "  2) make frontend"
	@echo "Then open http://localhost:$(FRONTEND_PORT)"

seed-annotations:     ## Seed a demo annotations.lance (engine schema + active-learning cols) into $(DB).
	uv run python scripts/seed_annotations.py $(DB)

annotate: seed-annotations  ## Seed + print how to run the annotator (viewer + review-queue table).
	@echo ""
	@echo "Annotator is at /annotate. Start these in two terminals:"
	@echo "  1) make services-up                     # viewer:8101 search:8102 annotator:8103"
	@echo "  2) make frontend-dev                   # vite (auto-picks a free port if 5173 is taken — it PRINTS the port)"
	@echo "Then open   http://127.0.0.1:<printed-port>/annotate"
	@echo ""
	@echo "Remote (Zed/VS Code over SSH)? forward the printed port from your LOCAL machine:"
	@echo "  ssh -L <port>:127.0.0.1:<port> $$(whoami)@$$(hostname)"
	@echo "Headless e2e check:  cd frontend && E2E_BASE=http://127.0.0.1:<port> bun run test:e2e"

# ─── Whole-stack bring-up (4 services, detached + health-gated) ──────────────
# One command for embed:8001 → rerank:8002 → backend:8000 → frontend:5274.
# Sequential vLLM start + idempotent (skips healthy ports). See docs/REPRODUCE.md.
stack-up:             ## Start the full stack detached (DB=transcripts_v2.lance VLLM_GPU=0).
	DB=$(DB) VLLM_GPU=$(VLLM_GPU) bash scripts/serve-all.sh up
stack-down:           ## Stop the detached stack started by `make stack-up`.
	bash scripts/serve-all.sh down

hf-upload-db:         ## Sync $(DB)/ to hf://buckets/$(HF_BUCKET)/transcripts.lance/
	@test -n "$(HF_BUCKET)" || (echo "Set HF_BUCKET=namespace/bucket"; exit 2)
	hf buckets sync $(DB) hf://buckets/$(HF_BUCKET)/transcripts.lance --delete --verbose

hf-upload-videos:     ## Sync $(AUDIO_DIR)/ to hf://buckets/$(HF_BUCKET)/videos/ (split pattern).
	@test -n "$(HF_BUCKET)" || (echo "Set HF_BUCKET=namespace/bucket"; exit 2)
	hf buckets sync $(AUDIO_DIR) hf://buckets/$(HF_BUCKET)/videos --include "*.mp4" --verbose

hf-upload-alignments: ## Sync ./output/ to hf://buckets/$(HF_BUCKET)/output/ (viewer needs these).
	@test -n "$(HF_BUCKET)" || (echo "Set HF_BUCKET=namespace/bucket"; exit 2)
	hf buckets sync ./output hf://buckets/$(HF_BUCKET)/output --include "*.json" --verbose

hf-upload-thumbnails: ## Sync $(THUMBNAILS_DIR)/ to hf://buckets/$(HF_BUCKET)/thumbnails/
	@test -n "$(HF_BUCKET)" || (echo "Set HF_BUCKET=namespace/bucket"; exit 2)
	hf buckets sync $(THUMBNAILS_DIR) hf://buckets/$(HF_BUCKET)/thumbnails --verbose

hf-upload-all: hf-upload-db hf-upload-videos hf-upload-alignments hf-upload-thumbnails  ## Push everything a viewer needs.

hf-download-db:       ## Pull hf://buckets/$(HF_BUCKET)/transcripts.lance/ → $(DB)/
	@test -n "$(HF_BUCKET)" || (echo "Set HF_BUCKET=namespace/bucket"; exit 2)
	hf buckets sync hf://buckets/$(HF_BUCKET)/transcripts.lance $(DB) --verbose

hf-download-all:      ## Pull Lance + videos + alignments + thumbnails to local.
	@test -n "$(HF_BUCKET)" || (echo "Set HF_BUCKET=namespace/bucket"; exit 2)
	hf buckets sync hf://buckets/$(HF_BUCKET)/transcripts.lance $(DB) --verbose
	hf buckets sync hf://buckets/$(HF_BUCKET)/videos $(AUDIO_DIR) --verbose
	hf buckets sync hf://buckets/$(HF_BUCKET)/output ./output --verbose
	hf buckets sync hf://buckets/$(HF_BUCKET)/thumbnails $(THUMBNAILS_DIR) --verbose

# ─── Search ─────────────────────────────────────────────────────────────────
search:               ## FTS query. Usage: make search Q='best of times'
	@test -n "$(Q)" || (echo "Set Q=...  (e.g. make search Q='best of times')"; exit 2)
	uv run ratch --db $(DB) --table $(TABLE) search '$(Q)'

query: search         ## Alias for `make search`.

# ─── REPL ───────────────────────────────────────────────────────────────────
shell:                ## Drop into a Python REPL with ratch imported as `lm`.
	uv run python -ic "import ratch as lm; print('ratch loaded as `lm`')"

# ─── Cleanup ────────────────────────────────────────────────────────────────
clean-db:             ## Delete the Lance database only.
	rm -rf $(DB)

clean-run: clean-db   ## Delete the Lance DB + output/ so the next pipeline is fresh.
	rm -rf ./output ./thumbnails

clean: clean-run      ## clean-run + build artefacts.
	rm -rf build dist *.egg-info .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

reset: clean          ## clean + delete .venv.
	rm -rf .venv

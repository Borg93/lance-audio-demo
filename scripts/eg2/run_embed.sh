#!/bin/bash
# Run the EG2 embedding runner on this ARM/CUDA-13 machine. `make eg2-embed` cannot be used here: the
# project env needs lance-graph (no ARM wheel). Needs torch from the cu130 index, torchcodec + the Homebrew
# FFmpeg libraries (for audio/video decoding), and ratch importable from src/.
#   scripts/eg2/run_embed.sh --db transcripts_v2.lance --audio-root input/sv --modalities text,audio,frame
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=/home/linuxbrew/.linuxbrew/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
PYTHONPATH=src:. exec uv run -q --no-project --python 3.12 \
  --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
  --with "torch==2.14.1+cu130" --with torchvision --with torchcodec --with av \
  --with "sentence-transformers[image,audio,video]>=5.2" --with "transformers>=5.0" \
  --with "pylance>=4.0" --with "numpy<3" --with pillow --with soundfile --with tqdm \
  --with pydantic --with pyarrow --with lancedb --with pandas \
  python -m runners.eg2.embed "$@"

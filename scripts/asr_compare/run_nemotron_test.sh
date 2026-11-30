#!/bin/bash
# Run the Nemotron Transcribe test on this ARM/CUDA-13 machine (same torch build as scripts/eg2/run_embed.sh).
# With WAIT_FOR_EMBED=1 it first waits until the EG2 embedding run has left the GPU: the model needs ~70 GB.
#   WAIT_FOR_EMBED=1 scripts/asr_compare/run_nemotron_test.sh [--report-only]
cd "$(dirname "$0")/../.." || exit 1
if [ "${WAIT_FOR_EMBED:-0}" = 1 ]; then
  echo "$(date '+%F %T') waiting for the EG2 embedding run to finish"
  while pgrep -f "runners.eg2.embed" > /dev/null; do sleep 60; done
  echo "$(date '+%F %T') GPU is free"
fi
export LD_LIBRARY_PATH=/home/linuxbrew/.linuxbrew/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec uv run -q --no-project --python 3.12 \
  --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
  --with "torch==2.14.1+cu130" --with torchaudio --with "transformers @ git+https://github.com/huggingface/transformers" \
  --with accelerate --with scipy --with soundfile --with librosa --with "datasets>=3" --with "pylance>=4.0" --with pandas --with pyarrow \
  python scripts/asr_compare/nemotron_test.py "$@"

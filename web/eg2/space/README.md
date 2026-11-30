---
title: Presskonferenser
emoji: 📼
colorFrom: yellow
colorTo: blue
sdk: static
pinned: false
short_description: Search Swedish government press conferences in the browser
---

# Presskonferenser

Search 142,845 moments from 1,154 Swedish government press conferences. Everything runs in the browser:

- The query is embedded with EmbeddingGemma 2 (`onnx-community/embeddinggemma-2-ONNX`, WebGPU) and matched against
  stored text, frame and audio vectors (256-d, int8), fused with a Swedish keyword index.
- Without WebGPU the page falls back to keyword search only.
- Cards show a 4-second muted preview of the moment; clicking one opens the whole recording at that moment.
- Vectors, keyword index, previews and videos are served from the bucket `Riksarkivet/press-conference-videos`.

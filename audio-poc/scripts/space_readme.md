---
title: Presskonferenser
emoji: 📼
colorFrom: yellow
colorTo: blue
sdk: static
pinned: false
header: mini
short_description: Search Swedish government press conferences in the browser
---

# Presskonferenser — Archive Wall

A wall of televisions, one for each of 142,845 moments from 1,154 Swedish government press conferences.
Everything runs in the browser:

- **Meaning:** EmbeddingGemma 2 (`onnx-community/embeddinggemma-2-ONNX`, WebGPU) embeds the query and compares it
  with each moment's words, picture and sound (256-d int8 vectors).
- **Words:** keyword search (BM25, Swedish stemming) over the transcripts.
- **Both:** the two rankings merged.
- Drop a picture, a sound or a film to search with it.
- Click a television to play the whole recording from that moment, with transcript and speakers.

Vectors, word index, previews, transcripts and videos are served from the bucket `Riksarkivet/press-conference-videos`.
Needs a browser with WebGPU (recent Chrome or Edge) for search by meaning.

---
title: DoodleBook
emoji: 📚
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: "6.18.0"
app_file: app.py
pinned: false
license: apache-2.0
tags:
  - hackathon
  - build-small
  - adventure-in-thousand-token-wood
  - gradio
  - flux
  - minicpm
  - voxcpm
  - storybook
  - coloring-book
  - voice-cloning
  - children
models:
  - black-forest-labs/FLUX.2-klein-4B
  - openbmb/MiniCPM5-1B
  - openbmb/VoxCPM2
---
<p align="center"><img src="../docs/banner.svg" alt="DoodleBook" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio"> <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></p>

<p align="center">
<img src="../assets/sample_doodle.jpg" width="35%" alt="Sample input drawing" title="Sample input drawing">
<br><sub>Sample input drawing</sub></p>

## At a glance

```mermaid
flowchart LR
n0["Child's drawing"] --> n1["MiniCPM5-1B<br/>story"] --> n2["FLUX.2-klein<br/>pages"] --> n4["Storybook PDF"]
n1 --> n3["VoxCPM2<br/>narration"]
n2 --> n5["Colouring book PDF"]
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3,n4,n5 s
```

**A child draws a character and gets a narrated storybook plus a matching colouring book.**

## Try it

[Live demo](https://huggingface.co/spaces/build-small-hackathon/DoodleBook) · [How it was built](../docs/blog.md)

## Pipeline

`drawing → story (MiniCPM5-1B) → pages (FLUX.2-klein) → narration (VoxCPM2) → two PDFs`

---

The earlier, longer notes are kept in [docs/README_original.md](../docs/README_original.md).

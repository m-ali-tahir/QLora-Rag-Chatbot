---
title: ChatDoctor QLoRA + RAG
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: apache-2.0
models:
  - xluffyDmonkey/mistral-chatdoctor-qlora
  - unsloth/mistral-7b-instruct-v0.2
datasets:
  - lavita/ChatDoctor-HealthCareMagic-100k
short_description: Mistral-7B QLoRA medical Q&A — base vs fine-tuned vs RAG
---

# ChatDoctor QLoRA + RAG

Mistral-7B-Instruct-v0.2 fine-tuned with QLoRA on ChatDoctor conversations, with an optional
hybrid RAG layer (BM25 + dense → BGE reranker). The **Compare** tab runs base, fine-tuned and
fine-tuned + RAG on the same question side by side.

Code, training details and full evaluation: https://github.com/Shahzaib30/QLora-Rag-Chatbot

**Hardware:** ZeroGPU (recommended) or any GPU with ≥16 GB (T4 small works in 4-bit).
On free CPU hardware the UI loads but generation is disabled.

⚠️ Research demo, not medical advice.

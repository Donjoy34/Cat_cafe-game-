---
title: Don Chat
emoji: ☕
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

Chat backend for the Cat Cafe web game: TinyLlama + the fine-tuned `liam-charisma-model` LoRA adapter.

`POST /chat` `{"msg": "...", "history": [["user"|"assistant", "text"], ...]}` returns `{"reply": "..."}`. `GET /` is a health check.

Deployed from the game repo with `python deploy_space.py`.

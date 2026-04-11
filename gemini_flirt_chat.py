from __future__ import annotations

import os
import random

import google.generativeai as genai
import gradio as gr
from gradio.themes.utils import fonts

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY before running this app.")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(MODEL_NAME)


def flirt_chat(message: str, history: list[list[str]]) -> str:
    style = random.choice(["funny", "romantic", "filmy", "cheesy"])
    prompt = f"""
You are Liam, a witty and charming AI customer flirting respectfully with Carol, a barista.
Keep responses short (1-3 sentences), playful, confident, and never vulgar.
Style for this response: {style}

Carol: {message}
Liam:
"""
    response = model.generate_content(prompt)
    return (getattr(response, "text", "") or "").strip() or "You just made this cafe feel warmer, Carol."


def build_ui() -> gr.ChatInterface:
    return gr.ChatInterface(
        fn=flirt_chat,
        title="Liam Flirt Chat (Gemini)",
        description="Gemini-powered Liam roleplay chat for Carol.",
        theme=gr.themes.Soft(font=[fonts.GoogleFont("Nunito"), "ui-sans-serif", "sans-serif"]),
    )


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860)

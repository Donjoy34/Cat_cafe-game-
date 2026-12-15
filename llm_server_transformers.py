"""Local chat server for the cafe customer, using the fine-tuned Liam LoRA adapter.

Run:  python llm_server_transformers.py
POST http://127.0.0.1:8000/chat  {"msg": "...", "history": [["user"|"assistant", "text"], ...]}
  ->  {"reply": "..."}
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ADAPTER_DIR = Path(__file__).resolve().parent / "liam-charisma-model"
HOST, PORT = "127.0.0.1", 8000
MAX_HISTORY = 6  # turns kept in the prompt; TinyLlama has a 2k context
SYSTEM_PROMPT = (
    "You are Don, a charming customer at a cosy cat cafe, chatting with Carol the barista. "
    "You flirt playfully: witty, warm, a little cheesy, always respectful and never vulgar. "
    "Reply in 1-2 short sentences."
)

base_name = json.loads((ADAPTER_DIR / "adapter_config.json").read_text())["base_model_name_or_path"]
print(f"Loading {base_name} + adapter from {ADAPTER_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
model = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.bfloat16, low_cpu_mem_usage=True)  # bf16 halves RAM (~2.2 GB)
model = PeftModel.from_pretrained(model, ADAPTER_DIR).eval()
generate_lock = Lock()


# The small model sometimes slips out of character; regenerate when it does.
OUT_OF_CHARACTER = ("as an ai", "language model", "programmed", "physical presence", "i am an ai", "assistant")


def generate_reply(msg: str, history: list[list[str]]) -> str:
    for _ in range(3):
        text = _generate_once(msg, history)
        if text and not any(p in text.lower() for p in OUT_OF_CHARACTER):
            return text
    return "Honestly, Carol, I mostly come here for the company."


def _generate_once(msg: str, history: list[list[str]]) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for role, text in history[-MAX_HISTORY:]:
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": str(text)})
    messages.append({"role": "user", "content": msg})
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    with generate_lock, torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    # Small model rambles: keep it to the first line / two sentences.
    # Drop lead-in lines like "Here's my response:" and join the rest.
    text = " ".join(l.strip() for l in text.split("\n") if l.strip() and not l.strip().endswith(":"))
    sentences = text.replace("!", "!|").replace("?", "?|").replace(". ", ".|").split("|")
    text = " ".join(s.strip() for s in sentences[:2] if s.strip())
    return text.strip(' "\'')


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 64_000)
            data = json.loads(self.rfile.read(length) or b"{}")
            msg = str(data.get("msg", "")).strip()[:500]
            history = data.get("history") or []
            if not msg:
                raise ValueError("empty msg")
            body, code = {"reply": generate_reply(msg, history)}, 200
        except Exception as exc:
            body, code = {"error": repr(exc)}, 400
        payload = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    print(f"Don's chat server ready on http://{HOST}:{PORT}/chat")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()

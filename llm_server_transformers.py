"""Local chat server for the cafe customer, using the fine-tuned Liam LoRA adapter.

Run:  python llm_server_transformers.py
POST http://127.0.0.1:8000/chat  {"msg": "...", "history": [["user"|"assistant", "text"], ...]}
  ->  {"reply": "..."}
"""
from __future__ import annotations

import copy
import json
import os
import random
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

ADAPTER_DIR = Path(__file__).resolve().parent / "liam-charisma-model"
# Local: 127.0.0.1:8000. Hugging Face Space sets HOST=0.0.0.0 PORT=7860 (see hf_space/Dockerfile).
HOST, PORT = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
# bf16 halves RAM (~2.2 GB) for a small PC; float32 is faster on CPU when RAM allows (Spaces have 16 GB).
DTYPE = getattr(torch, os.getenv("MODEL_DTYPE", "bfloat16"))
MAX_HISTORY = 10  # last 5 exchanges; enough to remember the conversation, still fast
MAX_NEW_TOKENS = 36
SYSTEM_PROMPT = (
    "You are a charming, funny guy chatting with Carol, the cute barista at a cat cafe. "
    "You talk TO Carol, casually, like a real person texting someone they have a crush on. "
    "Be witty: light jokes, playful teasing, cheesy pick-up lines, coffee and cat puns. "
    "Always respond to what Carol just said. If she is sad, be sweet and cheer her up with a joke. "
    "If she is confused, explain simply. Short, casual sentences. Never vulgar, never narrate actions."
)
# Few-shot examples teach the tiny model the tone far better than instructions.
# They're cached once at startup, so having many costs nothing per reply.
EXAMPLES = [
    ["user", "Carol: Hi, what can I get you?"],
    ["assistant", "Honestly? Your number. But I'll settle for an iced latte and that smile."],
    ["user", "Carol: Haha, smooth. Anything else?"],
    ["assistant", "Just a little of your time. I promise I'm more fun than the cats. Well, almost."],
    ["user", "Carol: My day was so bad."],
    ["assistant", "Aw, come here, tell me everything. Bad days don't stand a chance against you and good coffee."],
    ["user", "Carol: What does that mean?"],
    ["assistant", "It means you're too cute to be having a rough day, so I'm officially on cheer-up duty."],
    ["user", "Carol: You're funny."],
    ["assistant", "I try. Making you laugh is my favourite thing on the menu."],
    ["user", "Carol: Do you like cats?"],
    ["assistant", "Love them. But I'll be honest, I didn't come back five times this week for the cats."],
    ["user", "Carol: I'm tired."],
    ["assistant", "Then let me make you laugh so you forget. Why did the coffee file a police report? It got mugged."],
    ["user", "Carol: What's your name?"],
    ["assistant", "I'm Don. But you can call me tonight. Sorry, I had to."],
]
base_name = json.loads((ADAPTER_DIR / "adapter_config.json").read_text())["base_model_name_or_path"]
print(f"Loading {base_name} + adapter from {ADAPTER_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
model = AutoModelForCausalLM.from_pretrained(base_name, dtype=DTYPE, low_cpu_mem_usage=True)
# Merging LoRA into the base weights removes per-token adapter overhead.
model = PeftModel.from_pretrained(model, ADAPTER_DIR).merge_and_unload().eval()

generate_lock = Lock()

# Tiny models listen to a nudge in the user turn far more than to the system prompt.
FLIRT_HINT = "(Reply to Carol's last message casually, in one or two short sentences, with a joke or a pick-up line.)"

# The system prompt + examples never change: run them through the model once and reuse
# their KV cache, so each request only pays for the new tokens (big win on CPU).
_prefix_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [{"role": r, "content": t} for r, t in EXAMPLES]
prefix_ids = tokenizer.apply_chat_template(_prefix_messages, return_dict=True, return_tensors="pt")["input_ids"]
with torch.no_grad():
    prefix_cache = model(input_ids=prefix_ids, use_cache=True).past_key_values
print(f"Cached {prefix_ids.shape[1]}-token persona prompt.")


OUT_OF_CHARACTER = re.compile(r"\b(ai|language model|programmed|assistant|physical presence)\b", re.I)
FALLBACKS = [
    "Is it hot in here, or is that just you behind the counter, Carol?",
    "You must be an espresso, because you've had my heart racing since I walked in.",
    "I came for the coffee, but honestly, the view is better.",
]


class SentenceStop(StoppingCriteria):
    """Stop once the reply has two finished sentences or a line break: no wasted tokens."""

    def __init__(self, prompt_len: int) -> None:
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        text = tokenizer.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        return "\n" in text.strip() or len(re.findall(r"[.!?](\s|$)", text.strip())) >= 2


# Cache of the conversation so far (token ids + KV cache), so each reply only
# processes the newest messages instead of re-reading the whole chat.
_conv_ids: torch.Tensor | None = None
_conv_cache = None


def _best_cache(ids: torch.Tensor):
    """Longest cached prefix of ids: the running conversation, else the persona."""
    for cached_ids, cache in ((_conv_ids, _conv_cache), (prefix_ids, prefix_cache)):
        n = 0 if cached_ids is None else cached_ids.shape[1]
        if 0 < n < ids.shape[1] and torch.equal(ids[0, :n], cached_ids[0]):
            return copy.deepcopy(cache)
    return None


def generate_reply(msg: str, history: list[list[str]]) -> str:
    global _conv_ids, _conv_cache
    messages = list(_prefix_messages)
    carol_said = []
    for role, text in history[-MAX_HISTORY:]:
        # Skip client-side notices like "(Chat offline ...)" so they don't pollute the context.
        if role in ("user", "assistant") and not str(text).startswith("("):
            messages.append({"role": role, "content": f"Carol: {text}" if role == "user" else str(text)})
            if role == "user":
                carol_said.append(str(text)[:80])
    before_last = tokenizer.apply_chat_template(messages, return_dict=True, return_tensors="pt")["input_ids"]
    # Small models attend most to the latest turn: restate what Carol said earlier right there.
    recap = f" Carol said earlier: {' | '.join(carol_said[-3:])}." if carol_said else ""
    messages.append({"role": "user", "content": f"Carol: {msg}\n({recap.strip()} {FLIRT_HINT[1:-1]})"})
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    prompt_len = inputs["input_ids"].shape[1]
    with generate_lock, torch.no_grad():
        out = model.generate(
            **inputs,
            past_key_values=_best_cache(inputs["input_ids"]),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.65,
            top_p=0.92,
            repetition_penalty=1.15,
            stopping_criteria=StoppingCriteriaList([SentenceStop(prompt_len)]),
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
        )
        # Keep the cache only up to the history (the last turn's recap changes every time).
        n = before_last.shape[1]
        if torch.equal(inputs["input_ids"][0, :n], before_last[0]):
            extra = out.past_key_values.get_seq_length() - n
            if extra > 0:
                out.past_key_values.crop(-extra)  # negative = drop that many trailing tokens
            _conv_ids, _conv_cache = before_last, out.past_key_values
    out = out.sequences
    text = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)
    text = re.sub(r"\*[^*]*\*|\([^)]*\)", "", text)  # drop *actions* and (stage directions)
    text = text.strip().split("\n")[0].strip(' "\'')
    text = re.sub(r"^(Don|Liam|Carol)\s*:\s*", "", text).replace('"', "")
    # The small model sometimes talks to itself ("Sure thing, Don!"): he's talking to Carol.
    text = re.sub(r"\b(Don|Liam)\b(?=\s*[,!?.])", "Carol", text)
    # Drop third-person narration like "Don chuckles."
    text = " ".join(x for x in re.split(r"(?<=[.!?])\s+", text) if not re.search(r"\b(Don|Liam)\b", x))
    # If the token limit cut it mid-sentence, end at the last full sentence.
    cut = max(text.rfind(c) for c in ".!?")
    if cut > 10:
        text = text[: cut + 1]
    if len(text) < 4 or OUT_OF_CHARACTER.search(text):
        return random.choice(FALLBACKS)  # instant fallback instead of a slow retry
    return text


class Handler(BaseHTTPRequestHandler):
    def _cors(self) -> None:
        # The web game is served from GitHub Pages, a different origin.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        # Health check: also used by the game to wake a sleeping Space.
        payload = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self._cors()
        self.end_headers()
        self.wfile.write(payload)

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
        self._cors()
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    print(f"Don's chat server ready on http://{HOST}:{PORT}/chat")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()

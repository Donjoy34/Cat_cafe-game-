"""Upload the chat model server to a free Hugging Face Space and point the web game at it.

One-time:  hf auth login          (paste a token with "write" access from huggingface.co/settings/tokens)
Deploy:    python deploy_space.py
"""
from __future__ import annotations

import re
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
SPACE_NAME = "don-chat"
GAME_FILE = ROOT / "pygame_coffee_game.py"

api = HfApi()
user = api.whoami()["name"]
repo_id = f"{user}/{SPACE_NAME}"
api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

# Space files (Dockerfile, README, requirements) + the server + the adapter (not training checkpoints).
api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=ROOT / "hf_space")
api.upload_file(repo_id=repo_id, repo_type="space", path_or_fileobj=ROOT / "llm_server_transformers.py",
                path_in_repo="llm_server_transformers.py")
api.upload_folder(
    repo_id=repo_id,
    repo_type="space",
    folder_path=ROOT / "liam-charisma-model",
    path_in_repo="liam-charisma-model",
    allow_patterns=["adapter_config.json", "adapter_model.safetensors", "tokenizer*.json", "chat_template.jinja"],
)

# Space hostnames are lowercase, with "_" and "." turned into "-".
host = re.sub(r"[^a-z0-9-]", "-", f"{user}-{SPACE_NAME}".lower())
url = f"https://{host}.hf.space/chat"
game = GAME_FILE.read_text(encoding="utf-8")
game = re.sub(r'WEB_CHAT_API_URL = ".*?"', f'WEB_CHAT_API_URL = "{url}"', game, count=1)
GAME_FILE.write_text(game, encoding="utf-8")

print(f"Space: https://huggingface.co/spaces/{repo_id}  (first build takes ~5-10 min)")
print(f"Game now points at: {url}  -> commit & push to redeploy the web game.")

"""Build the browser version of the game with pygbag.

python build_web.py          -> build/web_src/build/web  (static site for GitHub Pages)
python build_web.py --serve  -> also serves it at http://localhost:8000 for testing
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "build" / "web_src"

# Only what the game needs: no model, logs or training files in the web bundle.
shutil.rmtree(SRC, ignore_errors=True)
SRC.mkdir(parents=True, exist_ok=True)  # rmtree can leave it if a file is locked
game = (ROOT / "pygame_coffee_game.py").read_text(encoding="utf-8")
if os.getenv("CHAT_API_URL"):  # e.g. test the web build against a local chat server
    game = re.sub(r'WEB_CHAT_API_URL = ".*?"', f'WEB_CHAT_API_URL = "{os.environ["CHAT_API_URL"]}"', game, count=1)
(SRC / "main.py").write_text(game, encoding="utf-8")  # pygbag's entry point must be main.py
for folder in ("cat_cafe2_layers", "Group 1_5"):
    shutil.copytree(ROOT / folder, SRC / folder, dirs_exist_ok=True)
for sound in ROOT.glob("*.ogg"):
    shutil.copy(sound, SRC / sound.name)

args = [sys.executable, "-m", "pygbag", "--title", "Cat Cafe"]
args += [] if "--serve" in sys.argv else ["--build"]
subprocess.run(args + [str(SRC)], check=True)

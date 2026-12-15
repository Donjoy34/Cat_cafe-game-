from __future__ import annotations
import asyncio
import os
import sys
import json
import random
import re
import threading
from queue import Empty, Queue
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pygame

# Running in the browser (pygbag / WebAssembly)?
IS_WEB = sys.platform == "emscripten"
# Chat backend: the fine-tuned model served by llm_server_transformers.py.
# Web build talks to the hosted Hugging Face Space; desktop uses the local server unless overridden.
WEB_CHAT_API_URL = "https://YOUR-HF-USERNAME-don-chat.hf.space/chat"
CHAT_API_URL = os.getenv("CHAT_API_URL", WEB_CHAT_API_URL if IS_WEB else "http://127.0.0.1:8000/chat")

# Tune these to reposition Don's speech bubble.
DON_BUBBLE_X_OFFSET = 20
DON_BUBBLE_Y_OFFSET = -52
CAT_ANIM_FPS = 5.0
CAT_HOVER_PADDING_X = 80
CAT_HOVER_PADDING_Y = 60
CAT_HOVER_ANIM_DURATION = 4.0


@dataclass
class LayerEntry:
    layer_name: str
    png_path: str
    x: int
    y: int
    width: int
    height: int


@dataclass
class DraggableItem:
    key: str
    image: pygame.Surface
    rect: pygame.Rect
    home: pygame.Vector2


def normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_layer_entries(metadata_path: Path) -> tuple[dict, list[LayerEntry]]:
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    layers: list[LayerEntry] = []
    for item in payload["layers"]:
        box = item["trim_canvas_bbox"]
        layers.append(
            LayerEntry(
                layer_name=item["layer_name"],
                png_path=item["png_path"],
                x=int(box["x"]),
                y=int(box["y"]),
                width=int(box["width"]),
                height=int(box["height"]),
            )
        )
    return payload, layers


def find_layer_by_stem(layers: list[LayerEntry], *candidates: str) -> LayerEntry:
    wanted = {normalize_name(name) for name in candidates}
    for layer in layers:
        if normalize_name(Path(layer.png_path).stem) in wanted:
            return layer
    raise KeyError(f"Could not find layer for: {', '.join(candidates)}")


def load_image(path: Path) -> pygame.Surface:
    return pygame.image.load(str(path)).convert_alpha()


INK = (52, 38, 30)
CREAM = (255, 250, 240)
ACCENT = (196, 110, 60)
GOOD = (76, 150, 90)
BAD = (200, 70, 60)
MUTED = (150, 135, 120)


def in_folder(layer: LayerEntry, folder: str) -> bool:
    return folder in Path(layer.png_path.replace("\\", "/")).parts[:-1]


def draw_panel(
    screen: pygame.Surface,
    rect: pygame.Rect,
    color: tuple[int, int, int] = CREAM,
    alpha: int = 238,
    radius: int = 12,
) -> None:
    shadow = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pygame.draw.rect(shadow, (0, 0, 0, 70), shadow.get_rect(), border_radius=radius)
    screen.blit(shadow, (rect.x + 3, rect.y + 4))
    body = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pygame.draw.rect(body, (*color, alpha), body.get_rect(), border_radius=radius)
    screen.blit(body, rect.topleft)
    pygame.draw.rect(screen, INK, rect, width=2, border_radius=radius)


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and font.size(lines[-1] + " " + word)[0] <= max_width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines or [""]


def draw_text_box(
    screen: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    font: pygame.font.Font,
    bg: tuple[int, int, int] = CREAM,
    fg: tuple[int, int, int] = INK,
    max_width: int = 10_000,
) -> pygame.Rect:
    surfs = [font.render(line, True, fg) for line in wrap_text(text, font, max_width)]
    pad_x, pad_y = 14, 8
    line_h = font.get_linesize()
    box = pygame.Rect(pos[0], pos[1], max(s.get_width() for s in surfs) + pad_x * 2, line_h * len(surfs) + pad_y * 2)
    draw_panel(screen, box, bg, radius=10)
    for i, surf in enumerate(surfs):
        screen.blit(surf, (box.x + pad_x, box.y + pad_y + i * line_h))
    return box


def draw_speech_bubble(
    screen: pygame.Surface,
    text: str,
    anchor_rect: pygame.Rect,
    font: pygame.font.Font,
    bg: tuple[int, int, int],
    x_offset: int = 8,
    y_offset: int = -52,
    max_width: int = 360,
) -> None:
    # Grow upward for wrapped text so the tail stays at the same spot.
    lines = len(wrap_text(text, font, max_width))
    y = max(16, anchor_rect.y + y_offset - (lines - 1) * font.get_linesize())
    box = draw_text_box(screen, text, (anchor_rect.x + x_offset, y), font, bg, max_width=max_width)
    tail = [(box.left + 36, box.bottom - 2), (box.left + 52, box.bottom - 2), (box.left + 42, box.bottom + 12)]
    pygame.draw.polygon(screen, bg, tail)
    pygame.draw.lines(screen, INK, False, tail[1:] + [tail[0]], 2)


def draw_check(screen: pygame.Surface, center: tuple[int, int], state: str) -> None:
    # state: done | current | todo
    x, y = center
    if state == "done":
        pygame.draw.circle(screen, GOOD, center, 8)
        pygame.draw.lines(screen, (255, 255, 255), False, [(x - 4, y), (x - 1, y + 3), (x + 4, y - 3)], 2)
    elif state == "current":
        pygame.draw.circle(screen, ACCENT, center, 8)
        pygame.draw.circle(screen, (255, 255, 255), center, 3)
    else:
        pygame.draw.circle(screen, MUTED, center, 7, 2)


def draw_progress_bar(screen: pygame.Surface, rect: pygame.Rect, fraction: float) -> None:
    pygame.draw.rect(screen, CREAM, rect, border_radius=5)
    fill = rect.copy()
    fill.width = int(rect.width * max(0.0, min(1.0, fraction)))
    if fill.width > 0:
        pygame.draw.rect(screen, ACCENT, fill, border_radius=5)
    pygame.draw.rect(screen, INK, rect, width=2, border_radius=5)


def request_chat_reply(message: str, history: list[list[str]], out_queue: Queue[str]) -> None:
    payload = json.dumps({"msg": message, "history": history}).encode("utf-8")
    req = Request(CHAT_API_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=120) as resp:
            out_queue.put(json.loads(resp.read().decode("utf-8")).get("reply", "..."))
    except HTTPError as exc:
        out_queue.put(f"(Chat server error {exc.code})")
    except URLError:
        out_queue.put("(Chat offline - run: python llm_server_transformers.py)")
    except Exception as exc:
        out_queue.put(f"(Chat error: {exc})")


# Browsers have no threads or urllib: use JS fetch, which drops the reply into window.donReply.
_JS_CHAT = """
window.donReply = "";
window.donChat = function (url, body) {
  fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: body})
    .then(r => r.json())
    .then(d => { window.donReply = d.reply || "(Chat error)"; })
    .catch(e => { window.donReply = "(Chat offline - the server may be waking up, try again in a minute)"; });
};// Free Spaces sleep when idle: ping on load so the model is warm by the time Don arrives.
window.donWake = function (url) { fetch(url.replace(/\/chat$/, "/")).catch(() => {}); };
"""


def start_chat_request(message: str, history: list[list[str]], out_queue: Queue[str]) -> None:
    if IS_WEB:
        import platform  # pygbag's JS bridge

        platform.window.donChat(CHAT_API_URL, json.dumps({"msg": message, "history": history}))
    else:
        threading.Thread(target=request_chat_reply, args=(message, history, out_queue), daemon=True).start()


def poll_web_chat(out_queue: Queue[str]) -> None:
    if IS_WEB:
        import platform

        reply = platform.window.donReply
        if reply:
            platform.window.donReply = ""
            out_queue.put(str(reply))


async def main() -> None:
    root = Path(__file__).resolve().parent
    layer_root = root / "cat_cafe2_layers"
    metadata_path = layer_root / "layers_metadata.json"
    donor_root = root / "Group 1_5"
    bell_path = root / "Shop Door Bell.ogg"
    cat_purr_path = root / "Cats purring sound.ogg"
    cat_meow_path = root / "cat_meow.ogg"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")

    payload, layers = load_layer_entries(metadata_path)
    canvas_w = int(payload["canvas"]["width"])
    canvas_h = int(payload["canvas"]["height"])

    if IS_WEB:
        import platform

        platform.window.eval(_JS_CHAT)
        platform.window.donWake(CHAT_API_URL)
    pygame.init()
    pygame.display.set_caption("Cat Cafe")
    pygame.mixer.init()

    screen = pygame.display.set_mode((canvas_w, canvas_h))
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("arial", 24)
    small_font = pygame.font.SysFont("arial", 18)

    static_exclude = {
        "milkbottle",
        "milkjug",
        "straw",
        "emptyglass",
        "glasswithice",
        "glasswithicemilk",
        "glasswithicechocoloate",
        "glasswithicechocoloatestraw",
        "steambase",
        "steambutton",
        "coffeedispenserbase",
        "coffeebutton",
        "icedispenserbase",
        "icebutton",
        "coffemakingglasebase",
        "carol",
    }

    static_layers: list[tuple[pygame.Surface, tuple[int, int]]] = []
    for layer in layers:
        stem_key = normalize_name(Path(layer.png_path).stem)
        if stem_key in static_exclude:
            continue
        if in_folder(layer, "don") or in_folder(layer, "cat"):
            continue
        img_path = layer_root / layer.png_path
        if img_path.exists():
            static_layers.append((load_image(img_path), (layer.x, layer.y)))

    carol_entry = find_layer_by_stem(layers, "carol")
    carol_img = load_image(layer_root / carol_entry.png_path)
    carol_rect = carol_img.get_rect(topleft=(carol_entry.x, carol_entry.y))

    steam_base_entry = find_layer_by_stem(layers, "steam_base")
    steam_button_entry = find_layer_by_stem(layers, "steam_button")
    coffee_base_entry = find_layer_by_stem(layers, "coffee_dispenser_base")
    coffee_button_entry = find_layer_by_stem(layers, "coffee_button")
    ice_base_entry = find_layer_by_stem(layers, "ice_dispenser_base")
    ice_button_entry = find_layer_by_stem(layers, "ice_button")
    coffee_glass_base_entry = find_layer_by_stem(layers, "coffe_making_glase_base")

    steam_base_img = load_image(layer_root / steam_base_entry.png_path)
    steam_button_img = load_image(layer_root / steam_button_entry.png_path)
    coffee_base_img = load_image(layer_root / coffee_base_entry.png_path)
    coffee_button_img = load_image(layer_root / coffee_button_entry.png_path)
    ice_base_img = load_image(layer_root / ice_base_entry.png_path)
    ice_button_img = load_image(layer_root / ice_button_entry.png_path)

    steam_base_rect = steam_base_img.get_rect(topleft=(steam_base_entry.x, steam_base_entry.y))
    steam_button_rect = steam_button_img.get_rect(topleft=(steam_button_entry.x, steam_button_entry.y))
    coffee_base_rect = coffee_base_img.get_rect(topleft=(coffee_base_entry.x, coffee_base_entry.y))
    coffee_button_rect = coffee_button_img.get_rect(topleft=(coffee_button_entry.x, coffee_button_entry.y))
    ice_base_rect = ice_base_img.get_rect(topleft=(ice_base_entry.x, ice_base_entry.y))
    ice_button_rect = ice_button_img.get_rect(topleft=(ice_button_entry.x, ice_button_entry.y))
    coffee_glass_base_rect = pygame.Rect(
        coffee_glass_base_entry.x,
        coffee_glass_base_entry.y,
        coffee_glass_base_entry.width,
        coffee_glass_base_entry.height,
    )

    milk_bottle_entry = find_layer_by_stem(layers, "milk_bottle")
    milk_jug_entry = find_layer_by_stem(layers, "milk_jug")
    straw_entry = find_layer_by_stem(layers, "straw")
    empty_glass_entry = find_layer_by_stem(layers, "empty_glass")

    milk_bottle = DraggableItem(
        "milk_bottle",
        load_image(layer_root / milk_bottle_entry.png_path),
        load_image(layer_root / milk_bottle_entry.png_path).get_rect(
            topleft=(milk_bottle_entry.x, milk_bottle_entry.y)
        ),
        pygame.Vector2(milk_bottle_entry.x, milk_bottle_entry.y),
    )
    milk_jug = DraggableItem(
        "milk_jug",
        load_image(layer_root / milk_jug_entry.png_path),
        load_image(layer_root / milk_jug_entry.png_path).get_rect(topleft=(milk_jug_entry.x, milk_jug_entry.y)),
        pygame.Vector2(milk_jug_entry.x, milk_jug_entry.y),
    )
    straw = DraggableItem(
        "straw",
        load_image(layer_root / straw_entry.png_path),
        load_image(layer_root / straw_entry.png_path).get_rect(topleft=(straw_entry.x, straw_entry.y)),
        pygame.Vector2(straw_entry.x, straw_entry.y),
    )

    glass_dir = donor_root / "glass"
    empty_glass_img = load_image(glass_dir / "EMPTY_GLASS.png")
    glass_with_ice_img = load_image(glass_dir / "GLASS_WITH_ICE.png")
    glass_with_ice_chocolate_img = load_image(glass_dir / "GLASS_WITH_ICE_CHOCOLOATE.png")
    glass_with_ice_chocolate_straw_img = load_image(glass_dir / "GLASS_WITH_ICE_CHOCOLOATE_STRAW.png")

    glass = DraggableItem(
        "glass",
        empty_glass_img,
        empty_glass_img.get_rect(topleft=(empty_glass_entry.x, empty_glass_entry.y)),
        pygame.Vector2(empty_glass_entry.x, empty_glass_entry.y),
    )

    items = {
        "milk_bottle": milk_bottle,
        "milk_jug": milk_jug,
        "straw": straw,
        "glass": glass,
    }

    don_entries = [
        layer for layer in layers if "/don/" in layer.png_path.replace("\\", "/").lower()
    ]
    don_entries.sort(key=lambda e: int(re.search(r"(\d+)", e.layer_name).group(1)))

    don_frames: list[tuple[pygame.Surface, pygame.Rect]] = []
    for entry in don_entries:
        frame_name = Path(entry.png_path).name
        source = donor_root / "don" / frame_name
        if not source.exists():
            source = layer_root / entry.png_path
        frame = load_image(source)
        rect = frame.get_rect(topleft=(entry.x, entry.y))
        don_frames.append((frame, rect))

    glass_with_ice_milk_img = load_image(glass_dir / "GLASS_WITH_ICE_MILK.png")
    glass_home_bottom = glass.rect.midbottom

    # Cat frames keep their own PSD offsets so the sprite doesn't jitter between frames.
    cat_frames: list[tuple[pygame.Surface, tuple[int, int]]] = []
    for stem in ("layer16", "layer17", "layer18"):
        for layer in layers:
            if in_folder(layer, "cat") and normalize_name(Path(layer.png_path).stem) == stem:
                cat_frames.append((load_image(layer_root / layer.png_path), (layer.x, layer.y)))
                break
    cat_rect = pygame.Rect(0, 0, 0, 0)
    if cat_frames:
        cat_rect = cat_frames[0][0].get_rect(topleft=cat_frames[0][1]).unionall(
            [img.get_rect(topleft=pos) for img, pos in cat_frames]
        )
    cat_hover_rect = cat_rect.inflate(CAT_HOVER_PADDING_X, CAT_HOVER_PADDING_Y)
    cat_frame_index = 0
    cat_frame_timer = 0.0
    cat_anim_left = 0.0
    cat_was_hovered = False

    # ---- Menu ----
    step_labels = {
        "bottle": "Hold milk bottle over jug (1s)",
        "steam_place": "Put jug under steam wand",
        "steam_press": "Press steam button",
        "coffee_place": "Put jug under coffee spout",
        "coffee_press": "Press coffee button",
        "ice_place": "Put glass under ice dispenser",
        "ice_press": "Press ice button",
        "glass_return": "Return glass to its tray",
        "pour": "Hold jug over glass (2s)",
        "straw": "Drop straw into glass",
        "serve": "Hand the drink to Don",
    }
    recipes = [
        ("Iced Latte", 15, "Espresso, steamed milk, ice",
         ["bottle", "steam_place", "steam_press", "coffee_place", "coffee_press",
          "ice_place", "ice_press", "glass_return", "pour", "straw", "serve"]),
        ("Iced Americano", 10, "Espresso over ice",
         ["coffee_place", "coffee_press", "ice_place", "ice_press", "glass_return", "pour", "straw", "serve"]),
        ("Iced Milk", 8, "Cold milk over ice",
         ["bottle", "ice_place", "ice_press", "glass_return", "pour", "serve"]),
    ]

    recipe_index = 0
    step_index = 0
    order_valid = True
    order_done = False
    earned = 0
    served = 0
    drink_state = "empty"  # empty | ice | poured | straw
    status_text = "Welcome to the Cat Cafe!"
    status_color = INK

    def set_glass(state: str) -> None:
        nonlocal drink_state
        drink_state = state
        pour_img = glass_with_ice_milk_img if recipes[recipe_index][0] == "Iced Milk" else glass_with_ice_chocolate_img
        glass.image = {
            "empty": empty_glass_img,
            "ice": glass_with_ice_img,
            "poured": pour_img,
            "straw": glass_with_ice_chocolate_straw_img,
        }[state]
        # Anchor at the base so the glass doesn't jump when its sprite height changes.
        glass.rect = glass.image.get_rect(midbottom=glass.rect.midbottom)

    def send_home(item: DraggableItem) -> None:
        item.rect.topleft = (int(item.home.x), int(item.home.y))

    def new_order() -> None:
        nonlocal recipe_index, step_index, order_valid, order_done, status_text, status_color
        recipe_index = random.randrange(len(recipes))
        step_index = 0
        order_valid = True
        order_done = False
        for item in items.values():
            send_home(item)
        glass.rect.midbottom = glass_home_bottom
        set_glass("empty")
        status_text = f"New order: {recipes[recipe_index][0]}"
        status_color = INK

    def register_action(action: str) -> bool:
        nonlocal step_index, order_valid, order_done, earned, served, status_text, status_color
        if order_done:
            return False
        name, price, _, steps = recipes[recipe_index]

        if action == "serve":
            order_done = True
            served += 1
            if order_valid and step_index == len(steps) - 1:
                earned += price
                status_text, status_color = f"Perfect {name}! +£{price}", GOOD
            else:
                status_text, status_color = "Served, but the recipe was off. +£0", BAD
            return True

        if action not in steps:
            order_valid = False
            status_text, status_color = f"Not in this recipe: {step_labels[action]}", BAD
            return False
        idx = steps.index(action)
        if idx < step_index:
            return False
        if idx > step_index:
            order_valid = False
            status_text, status_color = f"Out of order: {step_labels[action]}", BAD
            return False

        step_index += 1
        status_text, status_color = f"Done: {step_labels[action]}", GOOD
        if action == "bottle":
            send_home(milk_bottle)
        elif action == "ice_press":
            set_glass("ice")
        elif action == "pour":
            set_glass("poured")
            send_home(milk_jug)
        elif action == "straw":
            set_glass("straw")
            send_home(straw)
        return True

    new_order()

    drag_item: DraggableItem | None = None
    drag_offset = pygame.Vector2(0, 0)
    hold_bottle = 0.0
    hold_pour = 0.0

    # Phases: help -> intro -> bell -> order -> game -> thanks -> leave -> bell ...
    phase = "help"
    phase_timer = 0.0
    show_help = True
    first_customer = True
    don_visible = False
    don_text = ""
    don_frame_index = 0
    don_frame_timer = 0.0
    don_rect = don_frames[0][1] if don_frames else pygame.Rect(0, 0, 1, 1)

    # Chat with the customer (replies come from the fine-tuned local model).
    chat_open = False
    skip_text_input = False
    chat_input = ""
    chat_history: list[list[str]] = []
    chat_queue: Queue[str] = Queue()
    chat_waiting = False
    chat_reply_timer = 0.0
    chat_button = pygame.Rect(16, canvas_h - 52, 190, 36)

    def send_chat() -> None:
        nonlocal chat_input, chat_waiting, don_text, chat_reply_timer
        msg = chat_input.strip()
        if not msg or chat_waiting:
            return
        start_chat_request(msg, list(chat_history), chat_queue)
        chat_history.append(["user", msg])
        chat_input = ""
        chat_waiting = True
        if phase == "game":
            don_text, chat_reply_timer = "...", 0.0

    def draw_chat() -> None:
        panel = pygame.Rect(16, canvas_h - 300, 430, 240)
        draw_panel(screen, panel)
        screen.blit(head_font.render("Chat with Don", True, INK), (panel.x + 14, panel.y + 8))
        lines: list[tuple[str, tuple[int, int, int]]] = []
        for role, text in chat_history:
            who, color = ("You", ACCENT) if role == "user" else ("Don", INK)
            for line in wrap_text(f"{who}: {text}", body_font, panel.width - 28):
                lines.append((line, color))
        if chat_waiting:
            lines.append(("Don is typing...", MUTED))
        line_h = body_font.get_linesize()
        visible = lines[-((panel.height - 100) // line_h):]
        for i, (line, color) in enumerate(visible):
            screen.blit(body_font.render(line, True, color), (panel.x + 14, panel.y + 42 + i * line_h))
        box = pygame.Rect(panel.x + 12, panel.bottom - 60, panel.width - 24, 30)
        pygame.draw.rect(screen, (255, 255, 255), box, border_radius=6)
        pygame.draw.rect(screen, ACCENT, box, width=2, border_radius=6)
        cursor = "|" if pygame.time.get_ticks() // 500 % 2 else ""
        typed = body_font.render(chat_input + cursor, True, INK) if chat_input or cursor else None
        if not chat_input:
            screen.blit(body_font.render("Say something to Don...", True, MUTED), (box.x + 8, box.y + 4))
        elif typed:
            # Keep the end of long input visible.
            screen.blit(typed, (box.x + 8, box.y + 4), area=pygame.Rect(max(0, typed.get_width() - box.width + 16), 0, box.width - 16, box.height))
        screen.blit(tiny_font.render("Enter  send   ·   Esc  close", True, MUTED), (panel.x + 14, panel.bottom - 26))

    def load_sound(path: Path, volume: float = 1.0) -> pygame.mixer.Sound | None:
        if not path.exists():
            return None
        sound = pygame.mixer.Sound(str(path))
        sound.set_volume(volume)
        return sound

    bell_sound = load_sound(bell_path)
    cat_purr_sound = load_sound(cat_purr_path, 0.35)
    cat_meow_sound = load_sound(cat_meow_path, 0.35)
    bell_duration = max(1.2, bell_sound.get_length()) if bell_sound else 1.2
    cat_purr_playing = False

    try:
        # Browsers have no Segoe UI; pygame's fallback font is wider, so size it down a bit.
        k = 1.0 if pygame.font.match_font("segoeui") else 0.85
        title_font = pygame.font.SysFont("georgia", 40, bold=True)
        head_font = pygame.font.SysFont("segoeui", int(22 * k), bold=True)
        body_font = pygame.font.SysFont("segoeui", int(16 * k))
        tiny_font = pygame.font.SysFont("segoeui", int(14 * k))
    except Exception:
        title_font, head_font, body_font, tiny_font = font, font, small_font, small_font

    def draw_help() -> None:
        overlay = pygame.Surface((canvas_w, canvas_h), pygame.SRCALPHA)
        overlay.fill((20, 12, 8, 170))
        screen.blit(overlay, (0, 0))
        card = pygame.Rect(0, 0, 760, 600)
        card.center = (canvas_w // 2, canvas_h // 2)
        draw_panel(screen, card, alpha=250, radius=18)
        title = title_font.render("Cat Cafe", True, INK)
        screen.blit(title, title.get_rect(midtop=(card.centerx, card.y + 18)))
        sub = body_font.render("Make each customer's drink by following its recipe in order.", True, MUTED)
        screen.blit(sub, sub.get_rect(midtop=(card.centerx, card.y + 70)))

        col_w, gap = 226, 14
        x0 = card.x + (card.width - (3 * col_w + 2 * gap)) // 2
        for i, (name, price, desc, steps) in enumerate(recipes):
            col = pygame.Rect(x0 + i * (col_w + gap), card.y + 104, col_w, 300)
            pygame.draw.rect(screen, (246, 236, 222), col, border_radius=10)
            pygame.draw.rect(screen, ACCENT, col, width=2, border_radius=10)
            screen.blit(head_font.render(name, True, INK), (col.x + 12, col.y + 8))
            price_s = head_font.render(f"£{price}", True, ACCENT)
            screen.blit(price_s, price_s.get_rect(topright=(col.right - 12, col.y + 30)))
            screen.blit(tiny_font.render(desc, True, MUTED), (col.x + 12, col.y + 38))
            for n, step in enumerate(steps):
                line = tiny_font.render(f"{n + 1}. {step_labels[step]}", True, INK)
                screen.blit(line, (col.x + 12, col.y + 64 + n * 21))

        how = [
            "Drag items with the mouse. Click the machine buttons to use them.",
            "Hold the bottle / jug over its target until the bar fills to pour.",
            "Wrong order still lets you serve, but you won't get paid.",
            "Hover the cat for a stretch, click it for a meow.",
        ]
        y = card.y + 420
        screen.blit(head_font.render("How to play", True, INK), (card.x + 36, y))
        for n, line in enumerate(how):
            screen.blit(body_font.render("•  " + line, True, INK), (card.x + 40, y + 34 + n * 24))
        hint = body_font.render("Press SPACE or click to start   ·   H toggles this menu", True, ACCENT)
        screen.blit(hint, hint.get_rect(midbottom=(card.centerx, card.bottom - 12)))

    def draw_order_card() -> None:
        name, price, _, steps = recipes[recipe_index]
        card = pygame.Rect(canvas_w - 290, 14, 276, 78 + len(steps) * 22 + 34)
        draw_panel(screen, card)
        screen.blit(tiny_font.render("CURRENT ORDER", True, MUTED), (card.x + 14, card.y + 10))
        screen.blit(head_font.render(name, True, INK), (card.x + 14, card.y + 28))
        price_s = head_font.render(f"£{price}", True, ACCENT)
        screen.blit(price_s, price_s.get_rect(topright=(card.right - 14, card.y + 28)))
        pygame.draw.line(screen, (225, 210, 195), (card.x + 12, card.y + 66), (card.right - 12, card.y + 66), 1)
        for n, step in enumerate(steps):
            y = card.y + 74 + n * 22
            if not game_active:
                state = "todo"
            elif n < step_index or order_done:
                state = "done"
            else:
                state = "current" if n == step_index else "todo"
            draw_check(screen, (card.x + 22, y + 10), state)
            color = INK if state == "current" else MUTED
            screen.blit(tiny_font.render(step_labels[step], True, color), (card.x + 38, y + 1))
        footer_y = card.bottom - 28
        pygame.draw.line(screen, (225, 210, 195), (card.x + 12, footer_y - 6), (card.right - 12, footer_y - 6), 1)
        flag = "On recipe" if order_valid else "Off recipe"
        screen.blit(tiny_font.render(f"Earned £{earned}  ·  Served {served}", True, INK), (card.x + 14, footer_y))
        flag_s = tiny_font.render(flag, True, GOOD if order_valid else BAD)
        screen.blit(flag_s, flag_s.get_rect(topright=(card.right - 14, footer_y)))

    running = True
    while running:
        await asyncio.sleep(0)  # yield to the browser each frame (required by pygbag)
        dt = clock.tick(60) / 1000.0
        poll_web_chat(chat_queue)
        game_active = phase == "game"

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue

            if chat_open and not show_help:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        chat_open = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        send_chat()
                    elif event.key == pygame.K_BACKSPACE:
                        chat_input = chat_input[:-1]
                    continue
                if event.type == pygame.TEXTINPUT:
                    if skip_text_input:  # the "t" that opened the chat
                        skip_text_input = False
                        continue
                    chat_input = (chat_input + event.text)[:200]
                    continue
            elif (
                not show_help
                and don_visible
                and (
                    (event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_t))
                    or (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and chat_button.collidepoint(event.pos))
                )
            ):
                chat_open = True
                skip_text_input = event.type == pygame.KEYDOWN and event.key == pygame.K_t
                continue

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_h:
                    show_help = not show_help
                elif event.key == pygame.K_SPACE and show_help:
                    show_help = False

            if show_help:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    show_help = False
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if cat_frames and cat_meow_sound and cat_hover_rect.collidepoint(event.pos):
                    cat_meow_sound.play()

                if game_active:
                    if steam_button_rect.inflate(10, 10).collidepoint(event.pos) and milk_jug.rect.colliderect(steam_base_rect):
                        register_action("steam_press")
                    if coffee_button_rect.inflate(10, 10).collidepoint(event.pos) and milk_jug.rect.colliderect(coffee_base_rect):
                        register_action("coffee_press")
                    if ice_button_rect.inflate(10, 10).collidepoint(event.pos) and glass.rect.colliderect(ice_base_rect) and drink_state == "empty":
                        register_action("ice_press")

                for key in ["glass", "straw", "milk_jug", "milk_bottle"]:
                    item = items[key]
                    if item.rect.collidepoint(event.pos):
                        drag_item = item
                        drag_offset = pygame.Vector2(event.pos[0] - item.rect.x, event.pos[1] - item.rect.y)
                        break

            if event.type == pygame.MOUSEMOTION and drag_item is not None:
                drag_item.rect.x = int(event.pos[0] - drag_offset.x)
                drag_item.rect.y = int(event.pos[1] - drag_offset.y)
                drag_item.rect.clamp_ip(screen.get_rect())

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and drag_item is not None:
                item = drag_item
                drag_item = None
                if not game_active:
                    continue
                if item is milk_jug and item.rect.colliderect(steam_base_rect):
                    register_action("steam_place")
                if item is milk_jug and item.rect.colliderect(coffee_base_rect):
                    register_action("coffee_place")
                if item is glass and item.rect.colliderect(ice_base_rect) and drink_state == "empty":
                    register_action("ice_place")
                if item is glass and item.rect.colliderect(coffee_glass_base_rect) and drink_state == "ice":
                    register_action("glass_return")
                if item is straw and item.rect.colliderect(glass.rect) and drink_state == "poured":
                    register_action("straw")
                if item is glass and don_visible and drink_state in ("poured", "straw"):
                    if item.rect.colliderect(don_rect.inflate(120, 100)) and register_action("serve"):
                        don_text = "Thank you!"
                        phase, phase_timer = "thanks", 0.0

        # ---- Customer flow ----
        if not show_help:
            phase_timer += dt
            if phase == "help":
                phase, phase_timer = "intro", 0.0
            elif phase == "intro" and phase_timer >= 2.5:
                phase, phase_timer = "bell", 0.0
                if bell_sound:
                    bell_sound.play()
            elif phase == "bell" and phase_timer >= bell_duration:
                phase, phase_timer = "order", 0.0
                if not first_customer:
                    new_order()
                first_customer = False
                don_visible = True
                don_text = f"One {recipes[recipe_index][0].lower()}, please!"
            elif phase == "order" and phase_timer >= 3.0:
                phase, phase_timer = "game", 0.0
                don_text = ""
                status_text, status_color = "Order started. Follow the recipe card.", INK
            elif phase == "thanks" and phase_timer >= 2.5:
                phase, phase_timer = "leave", 0.0
                don_visible = False
                don_text = ""
                glass.rect.midbottom = glass_home_bottom
            elif phase == "leave" and phase_timer >= 1.5:
                phase, phase_timer = "bell", 0.0
                if bell_sound:
                    bell_sound.play()

        try:
            reply = chat_queue.get_nowait()
            chat_history.append(["assistant", reply])
            chat_waiting = False
            if don_visible and phase in ("game", "order"):
                don_text, chat_reply_timer = reply, 6.0
        except Empty:
            pass
        if chat_reply_timer > 0:
            chat_reply_timer -= dt
            if chat_reply_timer <= 0 and phase == "game":
                don_text = ""
        if not don_visible:
            chat_open = False

        # Don only moves his mouth while talking; otherwise he rests on frame 0.
        don_speaking = don_visible and bool(don_text)
        if don_speaking and don_frames:
            don_frame_timer += dt
            if don_frame_timer >= 0.12:
                don_frame_timer = 0.0
                don_frame_index = (don_frame_index + 1) % len(don_frames)
        else:
            don_frame_index = 0
            don_frame_timer = 0.0

        # Hold-to-pour interactions.
        hold_target = None
        if game_active and drag_item is milk_bottle and milk_bottle.rect.colliderect(milk_jug.rect):
            hold_bottle += dt
            hold_target = (milk_bottle.rect, hold_bottle / 1.0)
            if hold_bottle >= 1.0:
                register_action("bottle")
                drag_item = None
                hold_bottle = 0.0
        else:
            hold_bottle = 0.0
        if game_active and drag_item is milk_jug and drink_state == "ice" and milk_jug.rect.colliderect(glass.rect):
            hold_pour += dt
            hold_target = (milk_jug.rect, hold_pour / 2.0)
            if hold_pour >= 2.0:
                register_action("pour")
                drag_item = None
                hold_pour = 0.0
        else:
            hold_pour = 0.0

        # Cat: hovering starts a short stretch animation, then it settles on frame 0.
        mouse_pos = pygame.mouse.get_pos()
        cat_hovered = bool(cat_frames) and not show_help and cat_hover_rect.collidepoint(mouse_pos)
        if cat_hovered and not cat_was_hovered:
            cat_anim_left = CAT_HOVER_ANIM_DURATION
        cat_was_hovered = cat_hovered
        if cat_anim_left > 0 and cat_frames:
            cat_anim_left -= dt
            cat_frame_timer += dt
            while cat_frame_timer >= 1.0 / CAT_ANIM_FPS:
                cat_frame_timer -= 1.0 / CAT_ANIM_FPS
                cat_frame_index = (cat_frame_index + 1) % len(cat_frames)
            if cat_anim_left <= 0:
                cat_frame_index = 0
                cat_frame_timer = 0.0

        if cat_purr_sound:
            if cat_hovered and not cat_purr_playing:
                cat_purr_sound.play(loops=-1)
                cat_purr_playing = True
            elif not cat_hovered and cat_purr_playing:
                cat_purr_sound.stop()
                cat_purr_playing = False

        # ---- Draw ----
        screen.fill((15, 15, 20))
        for image, pos in static_layers:
            screen.blit(image, pos)

        # Don behind Carol and the counter.
        if don_visible and don_frames:
            don_image, don_rect = don_frames[don_frame_index]
            screen.blit(don_image, don_rect)

        screen.blit(carol_img, carol_rect)
        for img, rect in (
            (steam_base_img, steam_base_rect),
            (coffee_base_img, coffee_base_rect),
            (ice_base_img, ice_base_rect),
            (steam_button_img, steam_button_rect),
            (coffee_button_img, coffee_button_rect),
            (ice_button_img, ice_button_rect),
        ):
            screen.blit(img, rect)

        if game_active and not show_help:
            for rect in (steam_button_rect, coffee_button_rect, ice_button_rect):
                if rect.inflate(10, 10).collidepoint(mouse_pos):
                    pygame.draw.circle(screen, ACCENT, rect.center, max(rect.width, rect.height) // 2 + 6, 2)

        for key in ["milk_bottle", "milk_jug", "straw", "glass"]:
            item = items[key]
            if item is drag_item and key != "glass":
                tilted = pygame.transform.rotozoom(item.image, 12, 1.0)
                screen.blit(tilted, tilted.get_rect(center=item.rect.center))
            else:
                screen.blit(item.image, item.rect)

        if cat_frames:
            cat_img, cat_pos = cat_frames[cat_frame_index]
            screen.blit(cat_img, cat_pos)

        if hold_target is not None:
            rect, fraction = hold_target
            draw_progress_bar(screen, pygame.Rect(rect.centerx - 40, rect.y - 22, 80, 12), fraction)

        if don_visible and don_text:
            draw_speech_bubble(screen, don_text, don_rect, body_font, (248, 245, 225),
                               x_offset=DON_BUBBLE_X_OFFSET, y_offset=DON_BUBBLE_Y_OFFSET)
        if phase == "intro":
            draw_speech_bubble(screen, "Hi! How can I help you?", carol_rect, body_font, (226, 242, 252))

        draw_text_box(screen, status_text, (16, 14), body_font, fg=status_color)
        draw_order_card()
        if chat_open:
            draw_chat()
        elif don_visible:
            hovered = chat_button.collidepoint(mouse_pos)
            draw_panel(screen, chat_button, ACCENT if hovered else CREAM, radius=10)
            label = body_font.render("Chat with Don  (T)", True, CREAM if hovered else INK)
            screen.blit(label, label.get_rect(center=chat_button.center))
        hint = tiny_font.render("H  Menu & instructions   ·   Esc  Quit", True, CREAM)
        screen.blit(hint, hint.get_rect(bottomright=(canvas_w - 12, canvas_h - 8)))

        if show_help:
            draw_help()

        pygame.display.flip()

    if cat_purr_sound:
        cat_purr_sound.stop()
    pygame.quit()


if __name__ == "__main__":
    asyncio.run(main())

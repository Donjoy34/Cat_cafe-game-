from __future__ import annotations
import os
import json
import random
import re
import threading
from queue import Empty, Queue
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pygame

try:
    import google.generativeai as genai
except Exception:
    genai = None

_GEMINI_MODEL = None

# Tune these to reposition Don's speech bubble.
DON_BUBBLE_X_OFFSET = 20
DON_BUBBLE_Y_OFFSET = -52
CAT_ANIM_FPS = 5.0
CAT_HOVER_PADDING_X = 80
CAT_HOVER_PADDING_Y = 60
CAT_SCALE = 1.0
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


@dataclass
class CatNPC:
    x: float
    y: float
    frame_index: int = 0
    frame_timer: float = 0.0
    animating: bool = False
    anim_elapsed: float = 0.0
    was_hovered: bool = False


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


def draw_text_box(
    screen: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    font: pygame.font.Font,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = (20, 20, 20),
) -> pygame.Rect:
    surf = font.render(text, True, fg)
    pad_x, pad_y = 10, 7
    rect = surf.get_rect(topleft=(pos[0] + pad_x, pos[1] + pad_y))
    box = pygame.Rect(pos[0], pos[1], rect.width + pad_x * 2, rect.height + pad_y * 2)
    pygame.draw.rect(screen, bg, box, border_radius=8)
    pygame.draw.rect(screen, (30, 30, 30), box, width=2, border_radius=8)
    screen.blit(surf, rect)
    return box


def draw_speech_bubble(
    screen: pygame.Surface,
    text: str,
    anchor_rect: pygame.Rect,
    font: pygame.font.Font,
    bg: tuple[int, int, int],
    x_offset: int = 8,
    y_offset: int = -52,
) -> None:
    box = draw_text_box(
        screen,
        text,
        (anchor_rect.x + x_offset, max(16, anchor_rect.y + y_offset)),
        font,
        bg,
    )
    tail = [
        (box.left + 36, box.bottom),
        (box.left + 50, box.bottom),
        (box.left + 43, box.bottom + 10),
    ]
    pygame.draw.polygon(screen, bg, tail)
    pygame.draw.polygon(screen, (30, 30, 30), tail, width=2)


def cat_hit_rect(cat: CatNPC, frames: list[pygame.Surface]) -> pygame.Rect:
    if not frames:
        return pygame.Rect(int(cat.x), int(cat.y), 1, 1)
    max_w = max(frame.get_width() for frame in frames)
    max_h = max(frame.get_height() for frame in frames)
    return pygame.Rect(int(cat.x), int(cat.y), max_w, max_h)


def update_cat_hover_animation(cat: CatNPC, dt: float, frame_count: int, hovered: bool) -> None:
    # Trigger a 4s animation burst when mouse first hovers the cat.
    if hovered and not cat.was_hovered:
        cat.animating = True
        cat.anim_elapsed = 0.0
        cat.frame_timer = 0.0

    if cat.animating:
        cat.anim_elapsed += dt
        cat.frame_timer += dt
        frame_step = 1.0 / max(1.0, CAT_ANIM_FPS)
        while frame_count > 0 and cat.frame_timer >= frame_step:
            cat.frame_timer -= frame_step
            cat.frame_index = (cat.frame_index + 1) % frame_count

        if cat.anim_elapsed >= CAT_HOVER_ANIM_DURATION:
            cat.animating = False
            cat.anim_elapsed = 0.0
            cat.frame_timer = 0.0
            cat.frame_index = 0

    cat.was_hovered = hovered


def draw_cat_sprite(screen: pygame.Surface, cat: CatNPC, frames: list[pygame.Surface]) -> None:
    if not frames:
        return
    frame_index = cat.frame_index % len(frames)
    image = frames[frame_index]
    screen.blit(image, (int(cat.x), int(cat.y)))


def request_chat_reply(message: str, api_url: str, out_queue: Queue[str]) -> None:
    global _GEMINI_MODEL
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Prefer Gemini when key and package are available.
    if genai is not None and gemini_api_key:
        try:
            if _GEMINI_MODEL is None:
                genai.configure(api_key=gemini_api_key)
                _GEMINI_MODEL = genai.GenerativeModel(gemini_model_name)

            style = random.choice(["funny", "romantic", "filmy", "cheesy"])
            prompt = (
                "You are Liam, a charming cafe customer chatting with Carol the barista. "
                "Be flirty, witty, respectful, and keep replies short (1-3 sentences). "
                f"Style hint: {style}.\n"
                f"Carol: {message}\n"
                "Liam:"
            )
            response = _GEMINI_MODEL.generate_content(prompt)
            text = getattr(response, "text", "") or ""
            out_queue.put(text.strip() or "You just made this cafe brighter, Carol.")
            return
        except Exception:
            # Fall back to local chat server if Gemini call fails.
            pass

    payload = json.dumps({"msg": message}).encode("utf-8")
    req = Request(api_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out_queue.put(data.get("reply", "..."))
    except URLError:
        out_queue.put("Server offline. Start local LLM API on :8000.")
    except Exception as exc:
        out_queue.put(f"Chat error: {exc}")


def main() -> None:
    root = Path(__file__).resolve().parent
    layer_root = root / "cat_cafe2_layers"
    metadata_path = layer_root / "layers_metadata.json"
    donor_root = root / "Group 1_5"
    bell_path = root / "Shop Door Bell.mp3"
    cat_purr_path = root / "Cats purring sound.mp3"
    cat_meow_path = root / "cat_meow.mp3"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")

    payload, layers = load_layer_entries(metadata_path)
    canvas_w = int(payload["canvas"]["width"])
    canvas_h = int(payload["canvas"]["height"])

    pygame.init()
    pygame.display.set_caption("Cat Cafe - Iced Latte")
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
        if "/don/" in layer.png_path.replace("\\", "/").lower():
            continue
        if "/cat/" in layer.png_path.replace("\\", "/").lower():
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

    cat_entries = [
        layer for layer in layers if "/cat/" in layer.png_path.replace("\\", "/").lower()
    ]
    cat_entries.sort(
        key=lambda e: int(re.search(r"(\d+)", e.layer_name).group(1)) if re.search(r"(\d+)", e.layer_name) else 0
    )
    cat_entry_by_stem = {normalize_name(Path(entry.png_path).stem): entry for entry in cat_entries}

    cat_dir = layer_root / "cat"
    cat_frame_paths = sorted(
        cat_dir.glob("Layer_*.png"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0,
    )
    # Fallback if naming changed and Layer_*.png is unavailable.
    if not cat_frame_paths:
        cat_frame_paths = sorted(cat_dir.glob("*.png"))

    cat_frames: list[pygame.Surface] = []
    selected_frame_paths = cat_frame_paths[:3]
    for frame_path in selected_frame_paths:
        frame = load_image(frame_path)
        scaled = pygame.transform.smoothscale(
            frame,
            (max(1, int(frame.get_width() * CAT_SCALE)), max(1, int(frame.get_height() * CAT_SCALE))),
        )
        cat_frames.append(scaled)

    cat_actor: CatNPC | None = None
    if cat_frames:
        first_stem = normalize_name(selected_frame_paths[0].stem)
        first_entry = cat_entry_by_stem.get(first_stem)
        max_w = max(frame.get_width() for frame in cat_frames)
        max_h = max(frame.get_height() for frame in cat_frames)
        if first_entry is not None:
            # Keep original PSD placement, even if partially off-canvas.
            # spawn_x = first_entry.x
            # spawn_y = first_entry.y
            spawn_x= 50
            spawn_y= 50
        else:
            spawn_x = max(20, min(40, canvas_w - max_w - 20))
            spawn_y = max(20, min(canvas_h - max_h - 20, canvas_h - max_h - 120))
        cat_actor = CatNPC(float(-5), float(415))

    drink_state = "empty"

    def update_glass_image() -> None:
        old_topleft = glass.rect.topleft
        if drink_state == "empty":
            glass.image = empty_glass_img
        elif drink_state == "ice":
            glass.image = glass_with_ice_img
        elif drink_state == "chocolate":
            glass.image = glass_with_ice_chocolate_img
        else:
            glass.image = glass_with_ice_chocolate_straw_img
        glass.rect = glass.image.get_rect(topleft=old_topleft)

    step_order = [
        "step1",
        "step2_place",
        "step2_press",
        "step3_place",
        "step3_press",
        "step4_place",
        "step4_press",
        "step4_return",
        "step5",
        "step6",
        "step7",
    ]

    step_labels = {
        "step1": "milk_bottle hover on milk_jug (1s)",
        "step2_place": "milk_jug on steam_base",
        "step2_press": "click steam_button",
        "step3_place": "milk_jug on coffee_dispenser_base",
        "step3_press": "click coffee_button",
        "step4_place": "EMPTY_GLASS on ice_dispenser_base",
        "step4_press": "click ice_button",
        "step4_return": "GLASS_WITH_ICE back to coffe_making_glass_base",
        "step5": "milk_jug hover on GLASS_WITH_ICE (2s)",
        "step6": "straw on GLASS_WITH_ICE_CHOCOLOATE",
        "step7": "serve drink near Don",
    }

    step_index = 0
    order_valid = True
    order_completed = False
    reward_gbp = 0
    status_text = "Free mode: move any item. Reward needs exact order."

    def expected_step() -> str | None:
        if step_index >= len(step_order):
            return None
        return step_order[step_index]

    def register_action(action: str) -> bool:
        nonlocal step_index, order_valid, order_completed, reward_gbp, status_text, drink_state
        if action not in step_order or order_completed:
            return False

        idx = step_order.index(action)

        if idx < step_index:
            return False

        if idx > step_index:
            order_valid = False
            status_text = f"Out of order: {step_labels[action]}. Continue, but reward is lost."
            return False

        step_index += 1
        status_text = f"Good: {step_labels[action]}"

        if action == "step4_press":
            drink_state = "ice"
            update_glass_image()
        elif action == "step5":
            drink_state = "chocolate"
            update_glass_image()
        elif action == "step6":
            drink_state = "straw"
            update_glass_image()
            straw.rect.topleft = (int(straw.home.x), int(straw.home.y))
        elif action == "step7":
            order_completed = True
            if order_valid:
                reward_gbp += 15
                status_text = "Perfect procedure. Reward +15 GBP"
            else:
                status_text = "Drink served, but order was wrong. Reward +0 GBP"

        return True

    drag_item: DraggableItem | None = None
    drag_offset = pygame.Vector2(0, 0)

    hover_step1 = 0.0
    hover_step5 = 0.0

    dialogue_phase = "carol_hi"
    dialogue_timer = 0.0
    don_visible = False
    don_speaking_text = ""
    don_speaking = False
    don_frame_index = 0
    don_frame_timer = 0.0

    bell_duration = 1.2
    if bell_path.exists():
        bell_sound = pygame.mixer.Sound(str(bell_path))
    else:
        bell_sound = None

    if cat_purr_path.exists():
        cat_purr_sound = pygame.mixer.Sound(str(cat_purr_path))
        cat_purr_sound.set_volume(0.35)
    else:
        cat_purr_sound = None

    if cat_meow_path.exists():
        cat_meow_sound = pygame.mixer.Sound(str(cat_meow_path))
        cat_meow_sound.set_volume(0.35)
    else:
        cat_meow_sound = None
    cat_purr_playing = False

    game_started = False

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse = pygame.Vector2(event.pos)

                if cat_actor is not None and cat_frames and cat_meow_sound is not None:
                    cat_click_rect = cat_hit_rect(cat_actor, cat_frames).inflate(CAT_HOVER_PADDING_X, CAT_HOVER_PADDING_Y)
                    if cat_click_rect.collidepoint(event.pos):
                        cat_meow_sound.play()

                if game_started:
                    if steam_button_rect.collidepoint(event.pos) and milk_jug.rect.colliderect(steam_base_rect):
                        register_action("step2_press")
                    if coffee_button_rect.collidepoint(event.pos) and milk_jug.rect.colliderect(coffee_base_rect):
                        register_action("step3_press")
                    if ice_button_rect.collidepoint(event.pos) and glass.rect.colliderect(ice_base_rect):
                        register_action("step4_press")

                for key in ["glass", "straw", "milk_jug", "milk_bottle"]:
                    item = items[key]
                    if item.rect.collidepoint(event.pos):
                        drag_item = item
                        drag_offset = pygame.Vector2(mouse.x - item.rect.x, mouse.y - item.rect.y)
                        break

            if event.type == pygame.MOUSEMOTION and drag_item is not None:
                drag_item.rect.x = int(event.pos[0] - drag_offset.x)
                drag_item.rect.y = int(event.pos[1] - drag_offset.y)

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and drag_item is not None:
                item = drag_item
                drag_item = None

                if not game_started:
                    continue

                if item.key == "milk_jug" and item.rect.colliderect(steam_base_rect):
                    register_action("step2_place")
                if item.key == "milk_jug" and item.rect.colliderect(coffee_base_rect):
                    register_action("step3_place")
                if item.key == "glass" and item.rect.colliderect(ice_base_rect) and drink_state == "empty":
                    register_action("step4_place")
                if item.key == "glass" and item.rect.colliderect(coffee_glass_base_rect) and drink_state == "ice":
                    register_action("step4_return")
                if item.key == "straw" and item.rect.colliderect(glass.rect) and drink_state == "chocolate":
                    register_action("step6")
                if item.key == "glass" and don_visible and drink_state == "straw":
                    don_rect = don_frames[don_frame_index][1]
                    if item.rect.colliderect(don_rect.inflate(120, 100)):
                        if register_action("step7"):
                            don_speaking = True
                            don_speaking_text = "Don: Thank u!"
                            dialogue_timer = 0.0

        if dialogue_phase == "carol_hi":
            dialogue_timer += dt
            if dialogue_timer >= 2.5:
                dialogue_phase = "bell"
                dialogue_timer = 0.0
                if bell_sound is not None:
                    bell_sound.play()
                    bell_duration = max(1.2, bell_sound.get_length())

        elif dialogue_phase == "bell":
            dialogue_timer += dt
            if dialogue_timer >= bell_duration:
                dialogue_phase = "don_order"
                dialogue_timer = 0.0
                don_visible = True
                don_speaking = True
                don_speaking_text = " One iced latte, please"

        elif dialogue_phase == "don_order":
            dialogue_timer += dt
            if dialogue_timer >= 3.0:
                dialogue_phase = "game"
                dialogue_timer = 0.0
                don_speaking = False
                game_started = True
                status_text = "Order started."

        elif dialogue_phase == "game" and don_speaking and don_speaking_text.startswith("Don: Thanks"):
            dialogue_timer += dt
            if dialogue_timer >= 2.2:
                don_speaking = False

        if don_visible and don_frames and don_speaking:
            don_frame_timer += dt
            if don_frame_timer >= 0.12:
                don_frame_timer = 0.0
                don_frame_index = (don_frame_index + 1) % len(don_frames)

        if game_started and not order_completed:
            if drag_item is milk_bottle and milk_bottle.rect.colliderect(milk_jug.rect):
                hover_step1 += dt
                if hover_step1 >= 1.0:
                    register_action("step1")
                    hover_step1 = 0.0
                    milk_bottle.rect.topleft = (int(milk_bottle.home.x), int(milk_bottle.home.y))
            else:
                hover_step1 = 0.0

            if drag_item is milk_jug and drink_state == "ice" and milk_jug.rect.colliderect(glass.rect):
                hover_step5 += dt
                if hover_step5 >= 2.0:
                    register_action("step5")
                    hover_step5 = 0.0
                    milk_jug.rect.topleft = (int(milk_jug.home.x), int(milk_jug.home.y))
            else:
                hover_step5 = 0.0

        cat_hovered = False
        mouse_pos = pygame.mouse.get_pos()
        if cat_actor is not None and cat_frames:
            hover_rect = cat_hit_rect(cat_actor, cat_frames).inflate(CAT_HOVER_PADDING_X, CAT_HOVER_PADDING_Y)
            cat_hovered = hover_rect.collidepoint(mouse_pos)
            update_cat_hover_animation(cat_actor, dt, len(cat_frames), cat_hovered)

        if cat_purr_sound is not None:
            if cat_hovered and not cat_purr_playing:
                cat_purr_sound.play(loops=-1)
                cat_purr_playing = True
            elif not cat_hovered and cat_purr_playing:
                cat_purr_sound.stop()
                cat_purr_playing = False

        screen.fill((15, 15, 20))

        for image, pos in static_layers:
            screen.blit(image, pos)

        # Draw Don first so Carol and coffee station layers appear in front.
        if don_visible and don_frames:
            if don_speaking:
                don_image, don_rect = don_frames[don_frame_index]
            else:
                don_image, don_rect = don_frames[0]
            screen.blit(don_image, don_rect)

        screen.blit(carol_img, carol_rect)
        screen.blit(steam_base_img, steam_base_rect)
        screen.blit(coffee_base_img, coffee_base_rect)
        screen.blit(ice_base_img, ice_base_rect)
        screen.blit(steam_button_img, steam_button_rect)
        screen.blit(coffee_button_img, coffee_button_rect)
        screen.blit(ice_button_img, ice_button_rect)

        for key in ["milk_bottle", "milk_jug", "straw", "glass"]:
            item = items[key]
            if item is drag_item and key in {"milk_bottle", "milk_jug", "straw"}:
                tilted = pygame.transform.rotozoom(item.image, 12, 1.0)
                tilted_rect = tilted.get_rect(center=item.rect.center)
                screen.blit(tilted, tilted_rect)
            else:
                screen.blit(item.image, item.rect)

        # Draw cat late so hover animation is clearly visible.
        if cat_actor is not None and cat_frames:
            draw_cat_sprite(screen, cat_actor, cat_frames)

        if don_visible and don_frames:
            if don_speaking_text:
                draw_speech_bubble(
                    screen,
                    don_speaking_text,
                    don_rect,
                    small_font,
                    (248, 245, 211),
                    x_offset=DON_BUBBLE_X_OFFSET,
                    y_offset=DON_BUBBLE_Y_OFFSET,
                )

        if dialogue_phase == "carol_hi":
            draw_speech_bubble(screen, "Carol: Hi, how can I help u?", carol_rect, small_font, (226, 242, 252))

        if game_started and not order_completed and drag_item is milk_bottle and milk_bottle.rect.colliderect(milk_jug.rect):
            status_text = f"Step1 progress: {hover_step1:.1f}/1.0 sec"
        if game_started and not order_completed and drag_item is milk_jug and drink_state == "ice" and milk_jug.rect.colliderect(glass.rect):
            status_text = f"Step5 progress: {hover_step5:.1f}/2.0 sec"

        expected = expected_step()
        if game_started and expected is not None:
            next_step_text = f"Next expected: {step_labels[expected]}"
        elif order_completed:
            next_step_text = "Order finished"
        else:
            next_step_text = "Waiting for customer order"

        draw_text_box(screen, status_text, (20, 18), font, (226, 242, 252))
        draw_text_box(screen, next_step_text, (850, 108), small_font, (239, 236, 255))

        progress_text = f"Steps: {step_index}/{len(step_order)}"
        reward_text = f"Reward: GBP {reward_gbp}"
        order_text = "In-order: YES" if order_valid else "In-order: NO"

        tracker_w = 260
        tracker_h = 98
        tracker_x = canvas_w - tracker_w - 16
        tracker_y = 16
        tracker_rect = pygame.Rect(tracker_x, tracker_y, tracker_w, tracker_h)
        pygame.draw.rect(screen, (248, 245, 225), tracker_rect, border_radius=8)
        pygame.draw.rect(screen, (35, 35, 35), tracker_rect, width=2, border_radius=8)
        screen.blit(small_font.render(progress_text, True, (20, 20, 20)), (tracker_x + 12, tracker_y + 10))
        screen.blit(small_font.render(order_text, True, (20, 20, 20)), (tracker_x + 12, tracker_y + 38))
        screen.blit(font.render(reward_text, True, (20, 20, 20)), (tracker_x + 12, tracker_y + 60))

        pygame.display.flip()

    if cat_purr_sound is not None:
        cat_purr_sound.stop()
    pygame.quit()


if __name__ == "__main__":
    main()

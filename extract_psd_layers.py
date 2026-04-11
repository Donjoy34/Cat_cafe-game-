from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image
from psd_tools import PSDImage


def sanitize_name(name: str) -> str:
	text = (name or "layer").strip()
	text = re.sub(r"[\\/:*?\"<>|]", "_", text)
	text = re.sub(r"\s+", "_", text)
	return text or "layer"


def iter_descendants(layer):
	for child in layer:
		yield child
		if child.is_group():
			yield from iter_descendants(child)


def layer_folder(layer) -> str:
	parents = []
	current = layer.parent
	while current is not None and not isinstance(current, PSDImage):
		if current.name:
			parents.append(sanitize_name(current.name))
		current = current.parent
	parents.reverse()
	return "/".join(parents)


def export_psd(psd_path: Path, output_dir: Path) -> None:
	psd = PSDImage.open(psd_path)
	output_dir.mkdir(parents=True, exist_ok=True)

	layers_meta = []
	used_names: dict[str, int] = {}

	for layer in iter_descendants(psd):
		if layer.is_group() or not layer.is_visible():
			continue

		composed = layer.topil()
		if composed is None:
			continue

		alpha = composed.getchannel("A") if "A" in composed.getbands() else None
		trim_box = alpha.getbbox() if alpha is not None else composed.getbbox()
		if trim_box is None:
			continue

		trimmed = composed.crop(trim_box)

		base = sanitize_name(layer.name)
		folder = layer_folder(layer)
		key = f"{folder}/{base}" if folder else base
		used_names[key] = used_names.get(key, 0) + 1
		suffix = f"_{used_names[key]}" if used_names[key] > 1 else ""

		file_name = f"{base}{suffix}.png"
		rel_path = Path(folder) / file_name if folder else Path(file_name)
		out_path = output_dir / rel_path
		out_path.parent.mkdir(parents=True, exist_ok=True)
		trimmed.save(out_path)

		x1, y1, x2, y2 = layer.bbox
		tx1, ty1, tx2, ty2 = trim_box
		layers_meta.append(
			{
				"layer_name": layer.name or base,
				"png_path": rel_path.as_posix(),
				"canvas_bbox": {
					"x": int(x1),
					"y": int(y1),
					"width": int(x2 - x1),
					"height": int(y2 - y1),
				},
				"trim_local_bbox": {
					"x": int(tx1),
					"y": int(ty1),
					"width": int(tx2 - tx1),
					"height": int(ty2 - ty1),
				},
				"trim_canvas_bbox": {
					"x": int(x1 + tx1),
					"y": int(y1 + ty1),
					"width": int(tx2 - tx1),
					"height": int(ty2 - ty1),
				},
			}
		)

	metadata = {
		"psd_path": str(psd_path),
		"canvas": {"width": int(psd.width), "height": int(psd.height)},
		"layers": layers_meta,
	}
	(output_dir / "layers_metadata.json").write_text(
		json.dumps(metadata, indent=2), encoding="utf-8"
	)

	print(f"Exported {len(layers_meta)} layers to: {output_dir}")
	print(f"Metadata: {output_dir / 'layers_metadata.json'}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Export PSD layers as trimmed PNGs + metadata")
	parser.add_argument("psd", type=Path, help="Path to source PSD file")
	parser.add_argument(
		"-o",
		"--output",
		type=Path,
		default=None,
		help="Output directory (default: <psd_stem>_layers in current folder)",
	)
	args = parser.parse_args()

	psd_path = args.psd.resolve()
	if not psd_path.exists():
		raise FileNotFoundError(f"PSD not found: {psd_path}")

	output_dir = args.output.resolve() if args.output else (Path.cwd() / f"{psd_path.stem}_layers")
	export_psd(psd_path, output_dir)


if __name__ == "__main__":
	main()

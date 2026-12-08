#!/usr/bin/env python3
"""Generate procedural 2D textures matching the real Elfin5 tabletop workspace."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


TEX_DIR = Path(__file__).resolve().parent / "textures"


def make_ifixit_mat_texture(path: Path, width: int = 1024, height: int = 768) -> None:
    """Create a blue iFixit-style magnetic project mat texture with white grid and footer."""
    rng = np.random.default_rng(42)
    # Rich cobalt blue silicone mat base with subtle grain
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :, 0] = 16.0
    base[:, :, 1] = 118.0
    base[:, :, 2] = 218.0
    noise = rng.normal(0.0, 2.2, size=(height, width, 1))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Outer dark-blue border margin
    margin_x = int(width * 0.025)
    margin_y = int(height * 0.03)
    footer_h = int(height * 0.13)
    grid_top = margin_y
    grid_bottom = height - margin_y - footer_h
    grid_left = margin_x
    grid_right = width - margin_x

    # Crisp white border around grid
    line_col = (210, 232, 250)
    thin_col = (135, 195, 242)
    draw.rectangle([grid_left, grid_top, grid_right, grid_bottom], outline=line_col, width=3)

    # 1 cm-style grid lines (approx 28 x 18 cells)
    nx, ny = 28, 18
    for i in range(1, nx):
        x = int(round(grid_left + i * (grid_right - grid_left) / nx))
        w = 2 if i % 4 == 0 else 1
        col = line_col if i % 4 == 0 else thin_col
        draw.line([(x, grid_top), (x, grid_bottom)], fill=col, width=w)
    for j in range(1, ny):
        y = int(round(grid_top + j * (grid_bottom - grid_top) / ny))
        w = 2 if j % 4 == 0 else 1
        col = line_col if j % 4 == 0 else thin_col
        draw.line([(grid_left, y), (grid_right, y)], fill=col, width=w)

    # Bottom legend / iFixit info strip
    strip_top = grid_bottom + 8
    strip_bottom = height - margin_y
    draw.rectangle([grid_left, strip_top, grid_right, strip_bottom], outline=line_col, width=2)
    # Divider cells mimicking the mat info boxes
    for frac in (0.30, 0.56, 0.80):
        x = int(grid_left + frac * (grid_right - grid_left))
        draw.line([(x, strip_top), (x, strip_bottom)], fill=line_col, width=2)
    # Horizontal lines inside info cells
    mid_y = (strip_top + strip_bottom) // 2
    draw.line([(grid_left, mid_y), (int(grid_left + 0.80 * (grid_right - grid_left)), mid_y)], fill=thin_col, width=1)
    # Stylized badge circle on bottom-right cell
    cx = int(grid_left + 0.90 * (grid_right - grid_left))
    cy = (strip_top + strip_bottom) // 2
    r = max(12, (strip_bottom - strip_top) // 3)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=line_col, width=3)

    img.save(path)


def make_rhodia_paper_texture(path: Path, width: int = 512, height: int = 512) -> None:
    """Create a white notepad sheet with an orange Rhodia-style binding strip along one edge."""
    rng = np.random.default_rng(7)
    arr = np.full((height, width, 3), 246.0, dtype=np.float32)
    arr += rng.normal(0.0, 1.5, size=(height, width, 1))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Orange header strip on the left/top edge matching the real Rhodia pad
    strip_w = int(width * 0.09)
    draw.rectangle([0, 0, strip_w, height], fill=(242, 178, 86))
    draw.line([(strip_w, 0), (strip_w, height)], fill=(195, 140, 70), width=2)
    # Small dark logo mark on the orange strip
    cy = height // 2
    draw.rectangle([strip_w // 3, cy - 26, strip_w // 3 + 8, cy + 26], fill=(55, 50, 48))

    img.save(path)


def make_desk_texture(path: Path, width: int = 512, height: int = 512) -> None:
    """Create a matte dark-charcoal worktable surface texture."""
    rng = np.random.default_rng(101)
    base = np.full((height, width, 3), [30.0, 31.0, 34.0], dtype=np.float32)
    grain = rng.normal(0.0, 3.0, size=(height, width, 1))
    arr = np.clip(base + grain, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def make_office_floor_texture(path: Path, width: int = 512, height: int = 512) -> None:
    """Create light cream office floor tiles matching the lab background."""
    rng = np.random.default_rng(202)
    base = np.full((height, width, 3), [226.0, 224.0, 212.0], dtype=np.float32)
    grain = rng.normal(0.0, 3.5, size=(height, width, 1))
    arr = np.clip(base + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for k in (0, 256):
        draw.line([(k, 0), (k, height)], fill=(190, 188, 176), width=3)
        draw.line([(0, k), (width, k)], fill=(190, 188, 176), width=3)
    img.save(path)


def generate_all(tex_dir: Path = TEX_DIR) -> dict[str, Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "ifixit_mat": tex_dir / "ifixit_mat.png",
        "rhodia_paper": tex_dir / "rhodia_paper.png",
        "desk": tex_dir / "desk_black.png",
        "floor": tex_dir / "office_floor.png",
    }
    make_ifixit_mat_texture(outputs["ifixit_mat"])
    make_rhodia_paper_texture(outputs["rhodia_paper"])
    make_desk_texture(outputs["desk"])
    make_office_floor_texture(outputs["floor"])
    return outputs


if __name__ == "__main__":
    out = generate_all()
    for k, p in out.items():
        print(f"Generated {k}: {p}")

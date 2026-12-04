"""Modular suit, shirt, and tie PNG generator with 10 curated themes."""

from pathlib import Path
import numpy as np


JACKET_COLORS = {
    "navy": (22, 34, 62),
    "charcoal": (42, 45, 52),
    "jet_black": (20, 21, 25),
    "midnight_blue": (18, 26, 48),
    "slate_gray": (76, 84, 96),
    "espresso": (58, 40, 32),
    "forest_green": (24, 52, 40),
    "burgundy": (78, 24, 36),
    "camel": (158, 126, 92),
    "ivory": (226, 222, 212),
}

SHIRT_COLORS = {
    "crisp_white": (245, 247, 251),
    "sky_blue": (204, 226, 248),
    "pale_pink": (246, 222, 228),
    "ivory": (244, 238, 224),
    "lavender": (226, 218, 244),
    "light_gray": (212, 216, 222),
    "charcoal": (58, 62, 70),
    "black": (28, 30, 35),
}

TIE_COLORS = {
    "burgundy": (146, 24, 44),
    "navy": (24, 44, 86),
    "royal_blue": (32, 78, 152),
    "crimson": (178, 28, 36),
    "emerald": (24, 98, 68),
    "champagne_gold": (184, 152, 86),
    "black": (24, 25, 30),
    "silver": (136, 144, 156),
    "burnt_orange": (176, 78, 32),
    "none": None,
}

THEMES = {
    "executive_navy": ("navy", "crisp_white", "burgundy"),
    "wall_street_charcoal": ("charcoal", "crisp_white", "royal_blue"),
    "classic_black": ("jet_black", "crisp_white", "black"),
    "boardroom_midnight": ("midnight_blue", "sky_blue", "silver"),
    "modern_monochrome": ("jet_black", "black", "silver"),
    "savile_row_slate": ("slate_gray", "crisp_white", "crimson"),
    "silicon_valley_smart": ("navy", "sky_blue", "none"),
    "warm_espresso": ("espresso", "ivory", "burnt_orange"),
    "british_racing_green": ("forest_green", "crisp_white", "champagne_gold"),
    "summer_riviera": ("camel", "crisp_white", "navy"),
}


def _scale_rgb(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int, int]:
    return (
        min(255, max(0, int(rgb[0] * factor))),
        min(255, max(0, int(rgb[1] * factor))),
        min(255, max(0, int(rgb[2] * factor))),
        255,
    )


def build_suit_rgba(
    jacket: str = "navy",
    shirt: str = "crisp_white",
    tie: str = "burgundy",
    width: int = 1000,
    height: int = 860,
) -> np.ndarray:
    """Render a shaded suit, shirt, and tie as an OpenCV BGRA numpy array."""
    from PIL import Image, ImageDraw, ImageFilter
    j_rgb = JACKET_COLORS[jacket]
    s_rgb = SHIRT_COLORS[shirt]
    t_rgb = TIE_COLORS[tie]

    lapel_factor = 0.92 if jacket in ("ivory", "camel") else 1.28
    jacket_rgba = (*j_rgb, 255)
    lapel_rgba = _scale_rgb(j_rgb, lapel_factor)
    edge_rgba = _scale_rgb(j_rgb, 0.72)
    shirt_rgba = (*s_rgb, 255)
    placket_rgba = _scale_rgb(s_rgb, 0.92)
    button_rgba = _scale_rgb(s_rgb, 0.84)

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = width // 2
    neck_y = 75

    # 1. Shirt V-neck + placket
    draw.polygon(
        [(cx - 145, neck_y), (cx + 145, neck_y), (cx + 180, height), (cx - 180, height)],
        fill=shirt_rgba,
    )
    draw.rectangle([cx - 12, neck_y + 65, cx + 12, height], fill=placket_rgba)

    if t_rgb is None:
        draw.ellipse([cx - 6, neck_y + 125, cx + 6, neck_y + 137], fill=button_rgba)
        draw.ellipse([cx - 6, neck_y + 215, cx + 6, neck_y + 227], fill=button_rgba)
    else:
        # 2. Tie shadow + tie + knot
        shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        s_draw = ImageDraw.Draw(shadow_layer)
        s_draw.polygon(
            [(cx - 32, neck_y + 28), (cx + 36, neck_y + 28), (cx + 50, height), (cx - 42, height)],
            fill=(0, 0, 0, 55),
        )
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=8))
        img = Image.alpha_composite(img, shadow_layer)
        draw = ImageDraw.Draw(img)

        draw.polygon(
            [
                (cx - 18, neck_y + 72),
                (cx + 18, neck_y + 72),
                (cx + 44, height - 30),
                (cx, height),
                (cx - 44, height - 30),
            ],
            fill=(*t_rgb, 255),
        )
        draw.polygon(
            [
                (cx - 7, neck_y + 84),
                (cx + 9, neck_y + 84),
                (cx + 20, height - 48),
                (cx - 10, height - 48),
            ],
            fill=_scale_rgb(t_rgb, 1.18),
        )
        draw.polygon(
            [
                (cx - 30, neck_y + 22),
                (cx + 30, neck_y + 22),
                (cx + 20, neck_y + 74),
                (cx - 20, neck_y + 74),
            ],
            fill=_scale_rgb(t_rgb, 0.82),
        )

    # 3. Shirt collar flaps + soft shadow
    collar_spread = 32 if t_rgb is None else 20
    collar_shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cs_draw = ImageDraw.Draw(collar_shadow)
    cs_draw.polygon(
        [
            (cx - 126, neck_y),
            (cx - collar_spread, neck_y + 28),
            (cx - (collar_spread + 26), neck_y + 108),
            (cx - 134, neck_y + 52),
        ],
        fill=(0, 0, 0, 65),
    )
    cs_draw.polygon(
        [
            (cx + 126, neck_y),
            (cx + collar_spread, neck_y + 28),
            (cx + (collar_spread + 26), neck_y + 108),
            (cx + 134, neck_y + 52),
        ],
        fill=(0, 0, 0, 65),
    )
    collar_shadow = collar_shadow.filter(ImageFilter.GaussianBlur(radius=6))
    img = Image.alpha_composite(img, collar_shadow)
    draw = ImageDraw.Draw(img)

    draw.polygon(
        [
            (cx - 126, neck_y - 6),
            (cx - collar_spread, neck_y + 24),
            (cx - (collar_spread + 26), neck_y + 102),
            (cx - 132, neck_y + 46),
        ],
        fill=shirt_rgba,
        outline=button_rgba,
    )
    draw.polygon(
        [
            (cx + 126, neck_y - 6),
            (cx + collar_spread, neck_y + 24),
            (cx + (collar_spread + 26), neck_y + 102),
            (cx + 132, neck_y + 46),
        ],
        fill=shirt_rgba,
        outline=button_rgba,
    )

    # 4. Jacket halves
    draw.polygon(
        [
            (cx - 118, neck_y + 6),
            (cx - 275, neck_y + 46),
            (cx - 445, neck_y + 120),
            (cx - 498, neck_y + 265),
            (cx - 498, height),
            (cx - 12, height),
            (cx - 12, neck_y + 365),
        ],
        fill=jacket_rgba,
    )
    draw.polygon(
        [
            (cx + 118, neck_y + 6),
            (cx + 275, neck_y + 46),
            (cx + 445, neck_y + 120),
            (cx + 498, neck_y + 265),
            (cx + 498, height),
            (cx + 12, height),
            (cx + 12, neck_y + 365),
        ],
        fill=jacket_rgba,
    )
    draw.polygon(
        [(cx - 14, neck_y + 365), (cx + 14, neck_y + 365), (cx + 16, height), (cx - 16, height)],
        fill=jacket_rgba,
    )
    draw.ellipse([cx - 13, neck_y + 420, cx + 13, neck_y + 446], fill=edge_rgba)

    # 5. Lapels
    draw.polygon(
        [
            (cx - 118, neck_y + 6),
            (cx - 196, neck_y + 150),
            (cx - 162, neck_y + 162),
            (cx - 192, neck_y + 185),
            (cx - 14, neck_y + 365),
            (cx - 68, neck_y + 145),
        ],
        fill=lapel_rgba,
        outline=edge_rgba,
    )
    draw.polygon(
        [
            (cx + 118, neck_y + 6),
            (cx + 196, neck_y + 150),
            (cx + 162, neck_y + 162),
            (cx + 192, neck_y + 185),
            (cx + 14, neck_y + 365),
            (cx + 68, neck_y + 145),
        ],
        fill=lapel_rgba,
        outline=edge_rgba,
    )

    # 6. Pocket square
    draw.polygon(
        [
            (cx + 195, neck_y + 310),
            (cx + 228, neck_y + 282),
            (cx + 258, neck_y + 305),
            (cx + 288, neck_y + 286),
            (cx + 305, neck_y + 318),
        ],
        fill=shirt_rgba,
    )
    draw.rectangle([cx + 190, neck_y + 312, cx + 310, neck_y + 326], fill=edge_rgba)

    rgba = np.array(img, dtype=np.uint8)
    # Convert RGBA -> BGRA for OpenCV
    return rgba[:, :, [2, 1, 0, 3]]


def generate_suit_png(
    output_path: Path,
    jacket: str = "navy",
    shirt: str = "crisp_white",
    tie: str = "burgundy",
) -> None:
    from PIL import Image

    bgra = build_suit_rgba(jacket=jacket, shirt=shirt, tie=tie)
    rgba = bgra[:, :, [2, 1, 0, 3]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(output_path, "PNG")


if __name__ == "__main__":
    assets_dir = Path(__file__).parent
    for theme_name, (j, s, t) in THEMES.items():
        out = assets_dir / f"suit_{theme_name}.png"
        generate_suit_png(out, jacket=j, shirt=s, tie=t)
        print(f"Generated {out}")

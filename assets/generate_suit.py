"""Generate high-resolution transparent suit-and-tie PNG assets with shading."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter


SUIT_PRESETS = {
    "navy": {
        "jacket": (22, 33, 58, 255),
        "lapel": (32, 46, 78, 255),
        "lapel_edge": (16, 24, 44, 255),
        "tie": (148, 24, 44, 255),
        "tie_knot": (122, 18, 36, 255),
        "tie_highlight": (175, 42, 62, 180),
        "pocket_square": (240, 242, 248, 255),
    },
    "charcoal": {
        "jacket": (38, 40, 46, 255),
        "lapel": (52, 55, 62, 255),
        "lapel_edge": (26, 28, 34, 255),
        "tie": (28, 66, 122, 255),
        "tie_knot": (20, 50, 96, 255),
        "tie_highlight": (48, 92, 155, 180),
        "pocket_square": (235, 238, 245, 255),
    },
}


def generate_suit_png(
    output_path: Path,
    preset: str = "navy",
    width: int = 1000,
    height: int = 860,
) -> None:
    """Render a shaded suit jacket, crisp shirt collar, tie, and pocket square."""
    palette = SUIT_PRESETS[preset]
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = width // 2
    neck_y = 75

    # 1. White dress shirt V-neck + subtle vertical chest shading
    shirt_pts = [
        (cx - 140, neck_y),
        (cx + 140, neck_y),
        (cx + 175, height),
        (cx - 175, height),
    ]
    draw.polygon(shirt_pts, fill=(244, 246, 250, 255))

    # Shirt button placket subtle shadow
    draw.rectangle(
        [cx - 12, neck_y + 70, cx + 12, height],
        fill=(232, 235, 242, 255),
    )

    # 2. Tie shadow on shirt
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    s_draw.polygon(
        [
            (cx - 32, neck_y + 28),
            (cx + 36, neck_y + 28),
            (cx + 50, height),
            (cx - 42, height),
        ],
        fill=(0, 0, 0, 55),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=8))
    img = Image.alpha_composite(img, shadow_layer)
    draw = ImageDraw.Draw(img)

    # 3. Tie body & knot
    tie_body = [
        (cx - 18, neck_y + 72),
        (cx + 18, neck_y + 72),
        (cx + 44, height - 30),
        (cx, height),
        (cx - 44, height - 30),
    ]
    draw.polygon(tie_body, fill=palette["tie"])

    # Subtle diagonal highlight on tie
    draw.polygon(
        [
            (cx - 8, neck_y + 82),
            (cx + 10, neck_y + 82),
            (cx + 22, height - 45),
            (cx - 12, height - 45),
        ],
        fill=palette["tie_highlight"],
    )

    tie_knot = [
        (cx - 30, neck_y + 22),
        (cx + 30, neck_y + 22),
        (cx + 20, neck_y + 74),
        (cx - 20, neck_y + 74),
    ]
    draw.polygon(tie_knot, fill=palette["tie_knot"])

    # 4. Shirt collar flaps + soft under-collar shadow
    collar_shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cs_draw = ImageDraw.Draw(collar_shadow)
    cs_draw.polygon(
        [
            (cx - 128, neck_y),
            (cx - 20, neck_y + 28),
            (cx - 46, neck_y + 108),
            (cx - 134, neck_y + 52),
        ],
        fill=(0, 0, 0, 65),
    )
    cs_draw.polygon(
        [
            (cx + 128, neck_y),
            (cx + 20, neck_y + 28),
            (cx + 46, neck_y + 108),
            (cx + 134, neck_y + 52),
        ],
        fill=(0, 0, 0, 65),
    )
    collar_shadow = collar_shadow.filter(ImageFilter.GaussianBlur(radius=6))
    img = Image.alpha_composite(img, collar_shadow)
    draw = ImageDraw.Draw(img)

    left_collar = [
        (cx - 126, neck_y - 6),
        (cx - 20, neck_y + 24),
        (cx - 44, neck_y + 100),
        (cx - 132, neck_y + 44),
    ]
    right_collar = [
        (cx + 126, neck_y - 6),
        (cx + 20, neck_y + 24),
        (cx + 44, neck_y + 100),
        (cx + 132, neck_y + 44),
    ]
    draw.polygon(left_collar, fill=(255, 255, 255, 255), outline=(215, 220, 230, 255))
    draw.polygon(right_collar, fill=(255, 255, 255, 255), outline=(215, 220, 230, 255))

    # 5. Jacket shoulders & torso (curved shoulder silhouette)
    left_jacket = [
        (cx - 118, neck_y + 6),
        (cx - 260, neck_y + 48),
        (cx - 415, neck_y + 122),
        (cx - 485, neck_y + 260),
        (cx - 495, height),
        (cx - 12, height),
        (cx - 12, neck_y + 365),
    ]
    right_jacket = [
        (cx + 118, neck_y + 6),
        (cx + 260, neck_y + 48),
        (cx + 415, neck_y + 122),
        (cx + 485, neck_y + 260),
        (cx + 495, height),
        (cx + 12, height),
        (cx + 12, neck_y + 365),
    ]
    draw.polygon(left_jacket, fill=palette["jacket"])
    draw.polygon(right_jacket, fill=palette["jacket"])

    # Jacket center overlap + button
    draw.polygon(
        [
            (cx - 14, neck_y + 365),
            (cx + 14, neck_y + 365),
            (cx + 16, height),
            (cx - 16, height),
        ],
        fill=palette["jacket"],
    )
    draw.ellipse([cx - 13, neck_y + 420, cx + 13, neck_y + 446], fill=(16, 20, 30, 255))

    # 6. Lapels with subtle notch and inner edge
    left_lapel = [
        (cx - 118, neck_y + 6),
        (cx - 196, neck_y + 150),
        (cx - 162, neck_y + 162),
        (cx - 192, neck_y + 185),
        (cx - 14, neck_y + 365),
        (cx - 68, neck_y + 145),
    ]
    right_lapel = [
        (cx + 118, neck_y + 6),
        (cx + 196, neck_y + 150),
        (cx + 162, neck_y + 162),
        (cx + 192, neck_y + 185),
        (cx + 14, neck_y + 365),
        (cx + 68, neck_y + 145),
    ]
    draw.polygon(left_lapel, fill=palette["lapel"], outline=palette["lapel_edge"])
    draw.polygon(right_lapel, fill=palette["lapel"], outline=palette["lapel_edge"])

    # 7. Pocket square (viewer's right = wearer's left chest)
    draw.polygon(
        [
            (cx + 195, neck_y + 310),
            (cx + 228, neck_y + 282),
            (cx + 258, neck_y + 305),
            (cx + 288, neck_y + 286),
            (cx + 305, neck_y + 318),
        ],
        fill=palette["pocket_square"],
    )
    draw.rectangle(
        [cx + 190, neck_y + 312, cx + 310, neck_y + 328],
        fill=palette["lapel_edge"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PNG")


if __name__ == "__main__":
    assets_dir = Path(__file__).parent
    for name in SUIT_PRESETS:
        out = assets_dir / f"suit_{name}.png"
        generate_suit_png(out, preset=name)
        print(f"Generated {out}")

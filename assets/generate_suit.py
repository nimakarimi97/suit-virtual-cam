"""Generate a default transparent suit-and-tie PNG asset for the virtual camera."""

from pathlib import Path
from PIL import Image, ImageDraw


def generate_suit_png(output_path: Path, width: int = 800, height: int = 700) -> None:
    """Draw a clean navy suit, white shirt, and burgundy tie on a transparent canvas."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = width // 2
    neck_y = 60

    # 1. White dress shirt V-neck area
    shirt_pts = [
        (cx - 115, neck_y),
        (cx + 115, neck_y),
        (cx + 140, height),
        (cx - 140, height),
    ]
    draw.polygon(shirt_pts, fill=(245, 247, 250, 255))

    # 2. Tie (burgundy)
    tie_knot = [
        (cx - 24, neck_y + 18),
        (cx + 24, neck_y + 18),
        (cx + 16, neck_y + 62),
        (cx - 16, neck_y + 62),
    ]
    draw.polygon(tie_knot, fill=(135, 24, 42, 255))

    tie_body = [
        (cx - 15, neck_y + 62),
        (cx + 15, neck_y + 62),
        (cx + 36, height - 20),
        (cx, height),
        (cx - 36, height - 20),
    ]
    draw.polygon(tie_body, fill=(155, 28, 48, 255))

    # 3. Shirt collar flaps
    left_collar = [
        (cx - 105, neck_y - 5),
        (cx - 18, neck_y + 22),
        (cx - 38, neck_y + 85),
        (cx - 110, neck_y + 40),
    ]
    right_collar = [
        (cx + 105, neck_y - 5),
        (cx + 18, neck_y + 22),
        (cx + 38, neck_y + 85),
        (cx + 110, neck_y + 40),
    ]
    draw.polygon(left_collar, fill=(255, 255, 255, 255), outline=(215, 220, 228, 255))
    draw.polygon(right_collar, fill=(255, 255, 255, 255), outline=(215, 220, 228, 255))

    # 4. Navy suit jacket (left & right halves)
    navy = (24, 34, 56, 255)
    lapel = (34, 48, 78, 255)

    left_jacket = [
        (cx - 100, neck_y + 5),
        (cx - 330, neck_y + 95),
        (cx - 390, height),
        (cx - 10, height),
        (cx - 10, neck_y + 290),
    ]
    right_jacket = [
        (cx + 100, neck_y + 5),
        (cx + 330, neck_y + 95),
        (cx + 390, height),
        (cx + 10, height),
        (cx + 10, neck_y + 290),
    ]
    draw.polygon(left_jacket, fill=navy)
    draw.polygon(right_jacket, fill=navy)

    # Lapels
    left_lapel = [
        (cx - 100, neck_y + 5),
        (cx - 155, neck_y + 135),
        (cx - 10, neck_y + 290),
        (cx - 55, neck_y + 115),
    ]
    right_lapel = [
        (cx + 100, neck_y + 5),
        (cx + 155, neck_y + 135),
        (cx + 10, neck_y + 290),
        (cx + 55, neck_y + 115),
    ]
    draw.polygon(left_lapel, fill=lapel)
    draw.polygon(right_lapel, fill=lapel)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PNG")


if __name__ == "__main__":
    out = Path(__file__).parent / "suit_navy.png"
    generate_suit_png(out)
    print(f"Generated {out}")

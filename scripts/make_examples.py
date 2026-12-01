"""Generate the bundled example images (a flowchart and a simple icon)."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "examples"


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def flowchart():
    img = Image.new("RGB", (1200, 800), "white")
    d = ImageDraw.Draw(img)
    boxes = [("Upload image", (100, 100)), ("Pad to 2048", (100, 450)),
             ("Unlimited-SVG", (700, 450)), ("Editable SVG", (700, 100))]
    colors = ["#4f8ef7", "#f7a64f", "#7c5cff", "#3fb27f"]
    centers = []
    for (label, (x, y)), color in zip(boxes, colors):
        d.rounded_rectangle((x, y, x + 400, y + 220), radius=30, fill=color, outline="#222", width=4)
        d.text((x + 200, y + 110), label, fill="white", font=font(44), anchor="mm")
        centers.append((x + 200, y + 110))
    for (x1, y1), (x2, y2) in zip(centers, centers[1:]):
        if x1 == x2:
            ya, yb = (y1 + 110, y2 - 110) if y2 > y1 else (y1 - 110, y2 + 110)
            d.line((x1, ya, x2, yb), fill="#222", width=6)
            s = 1 if yb > ya else -1
            d.polygon([(x2, yb), (x2 - 18, yb - 30 * s), (x2 + 18, yb - 30 * s)], fill="#222")
        else:
            d.line((x1 + 200, y1, x2 - 200, y2), fill="#222", width=6)
            d.polygon([(x2 - 200, y2), (x2 - 230, y2 - 18), (x2 - 230, y2 + 18)], fill="#222")
    img.save(OUT / "flowchart.png")


def icon():
    img = Image.new("RGBA", (800, 800), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 740, 740), fill="#ffcc33", outline="#e08a00", width=16)
    d.ellipse((250, 260, 330, 360), fill="#333")
    d.ellipse((470, 260, 550, 360), fill="#333")
    d.arc((220, 300, 580, 600), start=20, end=160, fill="#333", width=24)
    img.save(OUT / "smiley.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    flowchart()
    icon()

"""Icono del programa: una camiseta."""
from pathlib import Path

from PIL import Image, ImageDraw

RUTA = Path.home() / ".robloxropa" / "icono.ico"


def imagen(n=256):
    im = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((20, 20, 1004, 1004), 220, fill=(52, 66, 86, 255))
    d.polygon([(370, 250), (654, 250), (880, 380), (800, 540), (710, 495), (710, 800), (314, 800), (314, 495), (224, 540), (144, 380)], fill=(238, 232, 220, 255))
    d.ellipse((410, 180, 614, 340), fill=(52, 66, 86, 255))
    for i in range(334, 700, 44):
        d.line((i, 760, i + 24, 760), fill=(196, 98, 70, 255), width=12)
    return im.resize((n, n), Image.LANCZOS)


def crear():
    RUTA.parent.mkdir(exist_ok=True)
    imagen().save(RUTA, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])

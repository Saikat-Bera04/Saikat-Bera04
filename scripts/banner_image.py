#!/usr/bin/env python3
"""Build assets/banner.png: a personal header banner inspired by assets/banner-source.png.

Takes the robots + black background from the source image, removes all of its text, and lays out
new text in Bebas Neue: an outlined kicker line, a huge name that sits *behind* the two centre
robots (like the original), and letter-spaced details along the bottom.

Usage:  pip install opencv-python numpy pillow && python3 scripts/banner_image.py
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "banner-source.png"
OUT = ROOT / "assets" / "banner.png"
FONT = ROOT / "assets" / "fonts" / "BebasNeue-Regular.ttf"
SANS = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
SCALE = 2  # source is 1200x300; render at 2400x600 so text stays crisp

KICKER = "HELLO WORLD, I'M"
NAME = "SAIKAT BERA"
BOTTOM_CENTER = "kirann.vercel.app"
BOTTOM_LEFT = "KOLKATA · INDIA"
BOTTOM_RIGHT = "FULL-STACK · AI · WEB3"

ROBOT_BOX = (438, 108, 778, 300)  # x0, y0, x1, y1 of the two centre robots in the source
OLD_SMALL_TEXT = [(470, 15, 725, 58), (505, 271, 712, 291), (1005, 268, 1168, 288)]


def masks(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # big headline letters: large, flat, near-white components
    white = ((g > 200) & (hsv[..., 1] < 40)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
    letters = np.zeros_like(white)
    for i in range(1, n):
        if st[i][4] > 150 and st[i][3] > 40:
            letters[lab == i] = 255

    # inside the robot box, only *flat* pure white is lettering; textured highlights belong to the helmets
    gf = g.astype(float)
    std = np.sqrt(np.clip(cv2.blur(gf * gf, (5, 5)) - cv2.blur(gf, (5, 5)) ** 2, 0, None))
    flat = ((g > 225) & (std < 9)).astype(np.uint8) * 255
    # + the anti-aliased grey rim of the old letters (neutral, mid-bright, right next to flat white)
    near = cv2.dilate(flat, np.ones((3, 3), np.uint8), iterations=3) > 0
    rim = near & (g > 45) & (hsv[..., 1] < 60)
    flat = np.where(rim | (flat > 0), 255, 0).astype(np.uint8)
    x0, y0, x1, y1 = ROBOT_BOX
    letters[y0:y1, x0:x1] = np.where(letters[y0:y1, x0:x1] > 0, flat[y0:y1, x0:x1], 0)

    # centre robots: anything brighter than the black backdrop inside their box, holes filled
    reg = ((g > 9) & (letters == 0)).astype(np.uint8)[y0:y1, x0:x1] * 255
    band = 205 - y0  # rows where the robots overlap the headline: close gently so no letter bits bleed in
    tight = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    loose = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    reg = np.vstack([tight[:band], loose[band:]])
    reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n2, l2, s2, _ = cv2.connectedComponentsWithStats(reg, 8)
    keep = np.zeros_like(reg)
    for i in range(1, n2):
        if s2[i][4] > 1500:
            keep[l2 == i] = 255
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(keep, cnts, -1, 255, cv2.FILLED)
    robots = np.zeros_like(g)
    robots[y0:y1, x0:x1] = keep

    # everything to erase: headline letters (+ anti-aliased edges) and the small template texts
    erase = cv2.dilate(letters, np.ones((3, 3), np.uint8), iterations=3)
    erase[robots > 0] = 0  # don't smear the robots...
    for bx0, by0, bx1, by1 in OLD_SMALL_TEXT:  # ...but the small template texts go everywhere
        local = ((g[by0:by1, bx0:bx1] > 60) * 255).astype(np.uint8)
        erase[by0:by1, bx0:bx1] |= cv2.dilate(local, np.ones((3, 3), np.uint8), iterations=2)
    return erase, robots, letters


def spaced(draw, xy, text, font, spacing, fill, anchor="m"):
    widths = [draw.textlength(c, font=font) for c in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = {"m": xy[0] - total / 2, "l": xy[0], "r": xy[0] - total}[anchor]
    for c, w in zip(text, widths):
        draw.text((x, xy[1]), c, font=font, fill=fill, anchor="lm")
        x += w + spacing


def build():
    src = cv2.imread(str(SRC))
    erase, robots, letters = masks(src)
    clean = cv2.inpaint(src, erase, 7, cv2.INPAINT_TELEA)
    # crush the faint smudges the old letters leave on the pure-black backdrop
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    smudge = cv2.GaussianBlur((cv2.dilate(erase, np.ones((5, 5), np.uint8)) > 0).astype(float), (0, 0), 2)
    smudge[robots > 0] = 0
    clean = (clean * (1 - 0.8 * smudge[..., None])).astype(np.uint8)

    W, H = src.shape[1] * SCALE, src.shape[0] * SCALE
    big = cv2.resize(clean, (W, H), interpolation=cv2.INTER_LANCZOS4)
    base = Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)).convert("RGBA")

    # ---- text layer (goes behind the centre robots)
    text = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(text)
    # name: as large as fits ~65% of the width
    size = 400
    while True:
        f = ImageFont.truetype(str(FONT), size)
        l, t, r, b = d.textbbox((0, 0), NAME, font=f)
        if r - l <= W * 0.66:
            break
        size -= 4
    name_y = int(H * 0.53)
    d.text((W / 2, name_y), NAME, font=f, fill=(250, 250, 248, 255), anchor="mm")
    cap_top = name_y - (b - t) / 2

    kf = ImageFont.truetype(str(FONT), int(size * 0.27))
    # outlined kicker line, like "LET'S MAKE YOUR" in the original
    kx_total = sum(d.textlength(c, font=kf) for c in KICKER) + 6 * SCALE * (len(KICKER) - 1)
    x = W / 2 - kx_total / 2
    ky = cap_top - 34 * SCALE
    for c in KICKER:
        d.text((x, ky), c, font=kf, fill=(0, 0, 0, 0), anchor="lm",
               stroke_width=max(2, SCALE), stroke_fill=(235, 235, 235, 255))
        x += d.textlength(c, font=kf) + 6 * SCALE

    base = Image.alpha_composite(base, text)

    # ---- centre robots back on top, soft edges; pure-black backdrop stays transparent
    hi = big  # robots come from the cleaned image, so no template text rides along
    gm = cv2.cvtColor(hi, cv2.COLOR_BGR2GRAY).astype(float)
    m = cv2.resize(robots, (W, H), interpolation=cv2.INTER_LINEAR).astype(float) / 255
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    old = cv2.GaussianBlur(cv2.resize(letters, (W, H)).astype(float) / 255, (0, 0), 1.0)
    alpha = np.clip(m * np.clip((gm - 4) / 12, 0, 1) * (1 - old), 0, 1)  # drop leftover white letter bits
    rob = np.dstack([cv2.cvtColor(hi, cv2.COLOR_BGR2RGB), (alpha * 255).astype(np.uint8)])
    base = Image.alpha_composite(base, Image.fromarray(rob))

    # ---- bottom details
    d = ImageDraw.Draw(base)
    sf = ImageFont.truetype(SANS, 13 * SCALE)
    yb = H - 22 * SCALE
    spaced(d, (W / 2, yb), BOTTOM_CENTER, sf, 2.2 * SCALE, (245, 245, 245))
    spaced(d, (40 * SCALE, yb), BOTTOM_LEFT, ImageFont.truetype(SANS.replace(" Bold", ""), 12 * SCALE),
           5 * SCALE, (200, 200, 200), anchor="l")
    spaced(d, (W - 40 * SCALE, yb), BOTTOM_RIGHT, ImageFont.truetype(SANS.replace(" Bold", ""), 12 * SCALE),
           5 * SCALE, (200, 200, 200), anchor="r")

    base.convert("RGB").save(OUT, optimize=True)
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {W}x{H})")


if __name__ == "__main__":
    build()

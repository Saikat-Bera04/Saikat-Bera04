#!/usr/bin/env python3
"""Generate assets/ascii-card.svg: a coloured ASCII portrait next to a Python "about me" script.

Usage:  pip install opencv-python numpy && python3 scripts/ascii_card.py
"""
import html
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "me.png"
OUT = ROOT / "assets" / "ascii-card.svg"

# ---------------------------------------------------------------- portrait
# person box inside the photo (x, y, w, h) for background removal, and the crop to render
PERSON_RECT = (178, 312, 425, 558)
RAMP = " .,:;-~=+*o%#&@"  # sparse -> dense; a short ramp reads cleaner than 70 random glyphs


def person_mask(img):
    mask = np.zeros(img.shape[:2], np.uint8)
    bgm, fgm = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, mask, PERSON_RECT, bgm, fgm, 8, cv2.GC_INIT_WITH_RECT)
    m = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # fill holes (glasses glare / lanyard were being cut out of the face and chest)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [big], -1, 255, cv2.FILLED)
    # keep the real gap between the crossed arms and the torso: only fill holes above the chest
    hole = (filled > 0) & (m == 0)
    hole[600:, :] = False
    m[hole] = 255
    return m


def to_ascii(bgr, mask, cols, aspect=0.5, floor=0.12, gamma=1.0, lift=(0.8, 60), q=12, bg_dim=None):
    h, w = bgr.shape[:2]
    rows = int(cols * h / w * aspect)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    gray = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)  # unsharp mask: crisper eyes, glasses, mouth
    gs = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA).astype(float)
    ms = cv2.resize(mask, (cols, rows), interpolation=cv2.INTER_AREA)
    cs = cv2.resize(bgr, (cols, rows), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(gs[ms >= 128], (2, 98))  # stretch contrast over the subject only
    if bg_dim is not None:
        sat = cv2.cvtColor(cs, cv2.COLOR_BGR2HSV)[..., 1].astype(float) / 255
        blo, bhi = np.percentile(gs, (2, 98))
        # plain grey wall -> faint texture; colourful painting -> denser glyphs
        gs_bg = np.clip(0.2 * (gs - blo) / (bhi - blo) + 1.4 * sat, 0, 1)
        fg = (ms >= 128).astype(np.uint8)
        halo = (cv2.dilate(fg, np.ones((3, 3), np.uint8)) > 0) & (fg == 0)
    gs = np.clip((gs - lo) / (hi - lo), 0, 1) ** gamma
    out = []
    for y in range(rows):
        row = []
        for x in range(cols):
            if ms[y, x] < 128:
                if bg_dim is None:
                    row.append((" ", None))
                    continue
                # background (wall + painting): sparser glyphs in dimmed colour so the subject stays in front
                if halo[y, x]:
                    row.append((" ", None))  # thin dark gap around the subject so the silhouette pops
                    continue
                v = 0.04 + 0.6 * gs_bg[y, x]
                ch = RAMP[max(1, min(len(RAMP) - 1, int(v * (len(RAMP) - 1))))]
                k = min(1.0, bg_dim * (0.6 + 1.8 * sat[y, x]))  # grey wall dim, colourful painting bright
                b, g, r = (min(255, int(c * k)) // q * q for c in cs[y, x])
                row.append((ch, f"#{r:02x}{g:02x}{b:02x}"))
                continue
            v = floor + (1 - floor) * gs[y, x]  # bright pixel -> dense glyph (dark background)
            ch = RAMP[max(1, min(len(RAMP) - 1, int(v * (len(RAMP) - 1))))]
            b, g, r = (int(c) for c in cs[y, x])
            r, g, b = (min(255, int(c * lift[0] + lift[1])) // q * q for c in (r, g, b))
            row.append((ch, f"#{r:02x}{g:02x}{b:02x}"))
        out.append(row)
    while out and all(c == " " for c, _ in out[0]):
        out.pop(0)
    while out and all(c == " " for c, _ in out[-1]):
        out.pop()
    return out


PORTRAIT_CROP = (248, 300, 572, 620)  # x0, y0, x1, y1 - head & shoulders
PORTRAIT_COLS = 100
BG_DIM = None  # brightness of the photo background (wall + Ganesha painting); None hides it


def portrait():
    img = cv2.imread(str(SRC), cv2.IMREAD_COLOR)
    m = person_mask(img)
    x0, y0, x1, y1 = PORTRAIT_CROP
    return to_ascii(img[y0:y1, x0:x1], m[y0:y1, x0:x1], PORTRAIT_COLS, floor=0.16, gamma=1.0, lift=(0.95, 34),
                    bg_dim=BG_DIM)


def ascii_rows_svg(art, x, y0, lh, width):
    """One <text> per row; fixed textLength keeps columns aligned with any monospace font."""
    o = []
    for i, row in enumerate(art):
        parts = []  # merge neighbouring glyphs of the same colour; spaces join whatever run they're in
        for ch, c in row:
            if parts and (c is None or c == parts[-1][1]):
                parts[-1][0] += ch
            else:
                parts.append([ch, c])
        spans = "".join(f'<tspan fill="{c or "#0d1117"}">{html.escape(t)}</tspan>' for t, c in parts)
        o.append(f'<text x="{x}" y="{y0 + i * lh:.1f}" xml:space="preserve" textLength="{width:.0f}" '
                 f'lengthAdjust="spacingAndGlyphs">{spans}</text>')
    return o


# ---------------------------------------------------------------- code
CODE = '''\
#!/usr/bin/env python3
# saikat.py  -  hello, stranger!

class SaikatBera(Developer):
    def __init__(self):
        self.name      = "Saikat Bera"
        self.aka       = "Kirann"
        self.github    = "@Saikat-Bera04"
        self.location  = "Kolkata, India"
        self.role      = "Full-Stack Web Developer"
        self.exploring = ["AI", "Web3", "Agents"]
        self.stack     = {
            "frontend": ["React", "Next.js", "TypeScript"],
            "backend" : ["Node", "Express", "FastAPI"],
            "data"    : ["Postgres", "MongoDB", "Redis"],
            "web3"    : ["Solidity", "Hardhat"],
        }
        self.portfolio = "kirann.vercel.app"

    def motto(self) -> str:
        return "Code -> Design -> Product -> Repeat"

if __name__ == "__main__":
    print(SaikatBera().motto())
'''

COLORS = {
    "kw": "#c678dd", "self": "#e06c75", "str": "#98c379", "com": "#5c6370",
    "fn": "#61afef", "cls": "#e5c07b", "num": "#d19a66", "op": "#56b6c2", "txt": "#abb2bf",
}
TOKEN = re.compile(
    r"(?P<com>#.*)|(?P<str>\"[^\"]*\")|(?P<kw>\b(?:class|def|return|if|import|from)\b)"
    r"|(?P<self>\bself\b)|(?P<dunder>__\w+__)|(?P<num>\b\d+\b)|(?P<op>->|==|=|:)|(?P<word>\w+)|(?P<other>.)"
)


def highlight(line):
    spans, prev = [], None
    for m in TOKEN.finditer(line):
        kind, text = m.lastgroup, m.group()
        if kind == "word":
            kind = "cls" if text[0].isupper() else ("fn" if prev in ("def", "print") or text == "print" else "txt")
        elif kind == "dunder":
            kind = "fn" if prev == "def" else "self"
        elif kind == "other":
            kind = "txt"
        if text.strip():
            prev = text
        spans.append((text, kind))
    return spans


# ---------------------------------------------------------------- svg
def build():
    art = portrait()
    code = CODE.rstrip("\n").split("\n")

    W = 1040
    pad, bar = 22, 38
    a_fs, a_lh, a_cw = 7.2, 8.6, 4.3    # ascii font-size, line height, char width
    c_fs, c_lh = 12.5, 17.6               # code font-size, line height
    art_w = PORTRAIT_COLS * a_cw
    art_h = len(art) * a_lh
    code_h = (len(code) + 3) * c_lh
    body_h = max(art_h, code_h)
    H = int(bar + pad * 2 + body_h + 8)
    ax, ay = pad + 8, bar + pad + max(0, (body_h - art_h) / 2)
    cx = ax + art_w + 44
    cy = bar + pad + max(0, (body_h - code_h) / 2) + c_lh * 0.8

    o = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             'font-family="\'JetBrains Mono\',\'Fira Code\',\'SFMono-Regular\',Consolas,\'Liberation Mono\',Menlo,monospace">')
    o.append("""<style>
  .ln{opacity:1;animation:in .35s ease-out both}
  @keyframes in{from{opacity:0;transform:translateX(-6px)}to{opacity:1;transform:none}}
  .cur{animation:blink 1s steps(1) infinite}
  @keyframes blink{50%{opacity:0}}
  .scan{animation:scan 2.4s ease-in-out both}
  @keyframes scan{from{transform:translateY(0)}to{transform:translateY(""" + f"{art_h:.0f}" + """px)}}
  .scanf{animation:fade 2.4s ease-in-out both}
  @keyframes fade{0%{opacity:.9}90%{opacity:.6}100%{opacity:0}}
</style>""")
    o.append('<defs><linearGradient id="bd" x1="0" y1="0" x2="1" y2="1">'
             '<stop offset="0" stop-color="#7aa2f7"/><stop offset=".5" stop-color="#bb9af7"/><stop offset="1" stop-color="#f7768e"/></linearGradient>'
             '<linearGradient id="sc" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7dcfff" stop-opacity="0"/>'
             '<stop offset="1" stop-color="#7dcfff" stop-opacity=".55"/></linearGradient>'
             f'<clipPath id="ac"><rect x="{ax - 4}" y="{ay - 12}" width="{art_w + 8}" height="{art_h + 8}"/></clipPath></defs>')
    # window
    o.append(f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="14" fill="#0d1117" stroke="url(#bd)" stroke-width="2"/>')
    o.append(f'<path d="M1 {bar}H{W-1}" stroke="#30363d"/>')
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        o.append(f'<circle cx="{24 + i * 20}" cy="{bar/2+1}" r="6" fill="{c}"/>')
    o.append(f'<text x="{W/2}" y="{bar/2+5}" fill="#8b949e" font-size="12.5" text-anchor="middle">'
             'saikat@kolkata: ~/Saikat-Bera04 — python3 saikat.py</text>')
    # divider between panes
    o.append(f'<path d="M{cx-22} {bar+14}V{H-14}" stroke="#21262d" stroke-dasharray="3 4"/>')

    # ascii portrait (one <text> per row, fixed textLength keeps columns aligned with any mono font)
    o.append(f'<g font-size="{a_fs}" clip-path="url(#ac)">')
    o += ascii_rows_svg(art, ax, ay, a_lh, art_w)
    o.append(f'<g class="scan"><rect x="{ax-4}" y="{ay-60}" width="{art_w+8}" height="56" fill="url(#sc)" class="scanf"/></g>')
    o.append("</g>")

    # code
    o.append(f'<g font-size="{c_fs}">')
    for i, line in enumerate(code):
        y = cy + i * c_lh
        n = f'<tspan fill="#3b4048">{i+1:>2}  </tspan>'
        spans = "".join(f'<tspan fill="{COLORS[k]}">{html.escape(t)}</tspan>' for t, k in highlight(line))
        o.append(f'<text class="ln" style="animation-delay:{0.15 + i*0.07:.2f}s" x="{cx}" y="{y:.1f}" '
                 f'xml:space="preserve">{n}{spans}</text>')
    y = cy + (len(code) + 1) * c_lh
    d = 0.15 + len(code) * 0.07 + 0.2
    o.append(f'<text class="ln" style="animation-delay:{d:.2f}s" x="{cx}" y="{y:.1f}" xml:space="preserve">'
             '<tspan fill="#27c93f">➜ </tspan><tspan fill="#7dcfff">~ </tspan><tspan fill="#abb2bf">python3 saikat.py</tspan></text>')
    o.append(f'<text class="ln" style="animation-delay:{d+0.4:.2f}s" x="{cx}" y="{y + c_lh:.1f}" xml:space="preserve">'
             '<tspan fill="#e5c07b">Code → Design → Product → Repeat</tspan><tspan class="cur" fill="#7dcfff"> ▋</tspan></text>')
    o.append("</g></svg>")
    OUT.write_text("\n".join(o), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size//1024} KB, {len(art)} ascii rows)")


# ---------------------------------------------------------------- starry night banner
ART_SRC = ROOT / "assets" / "starry-night.png"
ART_OUT = ROOT / "assets" / "ascii-starry-night.svg"


PAINT_RAMP = "  .:=+*oxaO0#%&@"  # blanks for the darkest areas (cypress silhouette), heavy glyphs elsewhere so colour fills the cells


def build_starry(cols=150, fs=9.6, lh=10.4, cw=5.75):
    img = cv2.imread(str(ART_SRC), cv2.IMREAD_COLOR)
    rows = int(cols * img.shape[0] / img.shape[1] * cw / lh)
    small = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(float)
    lum = np.clip((lum - np.percentile(lum, 2)) / (np.percentile(lum, 98) - np.percentile(lum, 2)), 0, 1)
    # vivid, brightened colours: the painting lives in its colour
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(float)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
    hsv[..., 2] = np.clip(55 + hsv[..., 2] * 1.15, 0, 255)  # lift shadows; cypress stays darkest
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB) // 12 * 12
    lum = lum ** 0.75
    n = len(PAINT_RAMP) - 1
    art = [[(PAINT_RAMP[int(round(lum[y, x] * n))], "#%02x%02x%02x" % tuple(rgb[y, x])) for x in range(cols)]
           for y in range(rows)]
    W, pad, bar = int(cols * cw + 44), 22, 34
    H = int(bar + pad * 2 + len(art) * lh)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="\'JetBrains Mono\',\'Fira Code\',\'SFMono-Regular\',Consolas,Menlo,monospace">',
         '<style>.tw{animation:tw 3s ease-in-out infinite alternate}@keyframes tw{from{opacity:1}to{opacity:.82}}</style>',
         f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="14" fill="#0d1117" stroke="#bb9af7" stroke-opacity=".6" stroke-width="2"/>',
         f'<path d="M1 {bar}H{W-1}" stroke="#30363d"/>']
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        o.append(f'<circle cx="{22 + i * 18}" cy="{bar/2+1}" r="5.5" fill="{c}"/>')
    o.append(f'<text x="{W/2}" y="{bar/2+5}" fill="#8b949e" font-size="12" text-anchor="middle">~/art/starry-night.txt</text>')
    o.append(f'<g font-size="{fs}" font-weight="700" class="tw">')
    o += ascii_rows_svg(art, 22, bar + pad + lh * 0.7, lh, cols * cw)
    o.append("</g></svg>")
    ART_OUT.write_text("\n".join(o), encoding="utf-8")
    print(f"wrote {ART_OUT} ({ART_OUT.stat().st_size//1024} KB)")


if __name__ == "__main__":
    build()
    build_starry()

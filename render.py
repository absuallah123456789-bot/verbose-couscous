#!/usr/bin/env python3
"""YOASOBI「三原色」 lyric video v2 — Japanese landscapes.  Needs numpy, Pillow, ffmpeg.
  python render.py                      full video, 1920x1080 30fps
  python render.py --preview 8,60,197   still images
  python render.py --clip 58,66         short test clip
  python render.py --thumb              thumbnail.png (1280x720)
"""
import argparse, json, math, os, subprocess, sys, time
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--size', default='1920x1080'); ap.add_argument('--fps', type=int, default=60)
ap.add_argument('--song'); ap.add_argument('--out', default='sangenshoku.mp4')
ap.add_argument('--preview'); ap.add_argument('--clip'); ap.add_argument('--thumb', action='store_true')
A = ap.parse_args()
W, H = (1280, 720) if A.thumb else map(int, A.size.lower().split('x'))
FPS = A.fps
U = H / 1080 if W >= H else W / 1080
MG = int(60 * U)                                   # spare margin for camera drift
SONG = A.song or next((p for p in (os.path.join(HERE, n) for n in ('三原色.mp3', 'song.mp3')) if os.path.exists(p)), None)
if not SONG: sys.exit('Put 三原色.mp3 (or song.mp3) next to render.py, or use --song PATH')
LINES = json.load(open(os.path.join(HERE, 'words.json'), encoding='utf-8'))
BEAT0, BEAT = 0.42, 60 / 128
SUBS = json.load(open(os.path.join(HERE, 'subs.json'), encoding='utf-8'))
RGB = [(255, 72, 106), (52, 232, 145), (64, 140, 255)]

SR = 22050
AUDIO = np.frombuffer(subprocess.check_output(['ffmpeg', '-v', 'error', '-i', SONG, '-map', '0:a', '-ac', '1',
                      '-ar', str(SR), '-f', 'f32le', '-']), np.float32)
DUR = len(AUDIO) / SR
def envelope():
    n = int(DUR * FPS) + 2; e = np.zeros(n)
    for i in range(n):
        seg = AUDIO[int(i / FPS * SR):int(i / FPS * SR) + 1024]
        if len(seg): e[i] = math.sqrt(float(np.mean(seg ** 2)))
    e /= np.percentile(e, 97) + 1e-9
    for i in range(1, n): e[i] = max(e[i], e[i - 1] * .85)
    return np.clip(e, 0, 1.3)
ENV = envelope()

def clamp(v, a=0., b=1.): return max(a, min(b, v))
def ramp(t, a, b):
    v = clamp((t - a) / (b - a)); return v * v * (3 - 2 * v)
def pulse(t): return math.exp(-((t - BEAT0) % BEAT) * 8)
def back(v):                                       # overshoot easing
    v = clamp(v) - 1; return 1 + v * v * (2.7 * v + 1.7)
def mix(a, b, k): return tuple(int(x + (y - x) * k) for x, y in zip(a, b))
def rnd(seed): return np.random.default_rng(seed)

# ================= static painting helpers =================
@lru_cache(8)
def sky(*stops):
    ys = np.linspace(0, 1, H)
    cols = np.array(stops, float); pos = np.linspace(0, 1, len(stops))
    g = np.stack([np.interp(ys, pos, cols[:, c]) for c in range(3)], 1)
    return Image.fromarray(np.repeat(g[:, None, :], W, 1).astype(np.uint8))

def canvas(): return Image.new('RGBA', (W + 2 * MG, H + 2 * MG))
def put(frame, layer, ox=0, oy=0): frame.paste(layer, (int(ox) - MG, int(oy) - MG), layer)

class P:
    """draw on a fraction-of-screen canvas"""
    def __init__(s):
        s.im = canvas(); s.d = ImageDraw.Draw(s.im)
    def xy(s, x, y): return (MG + x * W, MG + y * H)
    def poly(s, pts, col): s.d.polygon([s.xy(*p) for p in pts], fill=col)
    def line(s, pts, col, w): s.d.line([s.xy(*p) for p in pts], fill=col, width=max(1, int(w * U)), joint='curve')
    def rect(s, x0, y0, x1, y1, col): s.d.rectangle([s.xy(x0, y0), s.xy(x1, y1)], fill=col)
    def dot(s, x, y, r, col):
        cx, cy = s.xy(x, y); r *= U; s.d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)

@lru_cache(None)
def fuji(body, snow, base=.80, peak=.30, cx=.5, half=.46):
    p = P()
    def side(sign):
        return [(cx + sign * (.045 + (half - .045) * k ** 1.55), peak + (base - peak) * k) for k in np.linspace(0, 1, 30)]
    L, R = side(-1), side(1)
    p.poly(L[::-1] + [(cx - .02, peak + .012), (cx + .012, peak - .004)] + R + [(1.1, 1.1), (-.1, 1.1)][:0], body + (255,))
    cap = L[:11][::-1] + [(cx - .02, peak + .012), (cx + .012, peak - .004)] + R[:11]
    x1, y1 = R[10]; x0, y0 = L[10]
    zig = [(x1 + (x0 - x1) * i / 12, y1 + (.045 if i % 2 else -.028) * (1 if 0 < i < 12 else 0)) for i in range(1, 12)]
    p.poly(cap + zig, snow + (255,))
    return p.im

@lru_cache(None)
def hills(col, base, amp, seed, trees=False):
    p = P(); r = rnd(seed); ph = r.random(3) * 7
    f = lambda x: base - amp * (.55 * math.sin(x * 5 + ph[0]) + .3 * math.sin(x * 11 + ph[1]) + .15 * math.sin(x * 27 + ph[2]))
    xs = np.linspace(-.06, 1.06, 160)
    p.poly([(x, f(x)) for x in xs] + [(1.1, 1.1), (-.1, 1.1)], col + (255,))
    if trees:
        for x in np.linspace(-.04, 1.04, 130):
            x += r.uniform(-.006, .006); h = r.uniform(.015, .045); y = f(x) + .008
            p.poly([(x - h * .22, y), (x, y - h), (x + h * .22, y)], col + (255,))
    return p.im

def water(frame, t, y0, tint, k=.45):
    """mirror the scene above y0 with moving ripples"""
    yw = int(H * y0); hh = H - yw
    src = frame.crop((0, max(0, yw - hh), W, yw)).transpose(Image.FLIP_TOP_BOTTOM).resize((W // 3, hh // 3))
    a = np.asarray(src, np.float32)
    rows = np.arange(a.shape[0]); d = rows / a.shape[0]
    shift = (np.sin(rows * .55 - t * 3.2) * (1 + 7 * d) + np.sin(rows * .21 + t * 1.7) * 4 * d) * U
    cols = (np.arange(a.shape[1])[None, :] + shift[:, None].astype(int)) % a.shape[1]
    a = a[rows[:, None], cols]
    a = a * (1 - k) + np.array(tint, np.float32) * k
    a += (np.sin(rows * 1.3 - t * 5 + np.sin(rows * .4)) > .93)[:, None, None] * 22
    frame.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((W, hh), Image.BILINEAR), (0, yw))

# ================= sprites =================
@lru_cache(None)
def petal(col, size, ang):
    s = max(6, size) * 3
    im = Image.new('RGBA', (s, s)); d = ImageDraw.Draw(im)
    c = s / 2
    pts = [(c, c + s * .42)] + [(c + s * .30 * math.sin(a), c - s * .06 - s * .30 * math.cos(a)) for a in np.linspace(-2.0, -.25, 8)] \
        + [(c, c - s * .24)] + [(c + s * .30 * math.sin(a), c - s * .06 - s * .30 * math.cos(a)) for a in np.linspace(.25, 2.0, 8)]
    d.polygon(pts, fill=col + (255,))
    return im.rotate(ang * 15, resample=Image.BICUBIC).resize((max(6, size), max(6, size)), Image.LANCZOS)

@lru_cache(None)
def maple(col, size, ang):
    s = max(8, size) * 3; im = Image.new('RGBA', (s, s)); d = ImageDraw.Draw(im); c = s / 2
    pts = []
    for i in range(14):
        a = i / 14 * 2 * math.pi; rr = s * (.48 if i % 2 == 0 else .17)
        pts.append((c + rr * math.sin(a), c - rr * math.cos(a)))
    d.polygon(pts, fill=col + (255,)); d.line([(c, c), (c, s * .98)], fill=col + (255,), width=max(1, s // 22))
    return im.rotate(ang * 15, resample=Image.BICUBIC).resize((max(8, size),) * 2, Image.LANCZOS)

def falling(frame, t, n, cols, seed=1, speed=1., wind=1., size=(12, 30), kind=petal):
    r = rnd(seed).random((n, 6))
    for i, (x, y, z, q, w, c) in enumerate(r):
        sz = int((size[0] + (size[1] - size[0]) * z * z) * U)
        yy = ((y + t * (.05 + .09 * z) * speed) % 1.15 - .08) * H
        xx = ((x + t * (.02 + .05 * z) * wind + .025 * math.sin(t * (1 + 2 * q) + w * 9)) % 1.1 - .05) * W
        sp = kind(cols[int(c * len(cols))], sz, int(t * (4 + 9 * q) * (1 if w > .5 else -1) + w * 24) % 24)
        flip = abs(math.cos(t * (1.5 + 3 * w) + q * 7))
        if flip < .85: sp = sp.resize((sp.width, max(3, int(sp.height * (.3 + .7 * flip)))))
        frame.paste(sp, (int(xx), int(yy)), sp)

@lru_cache(None)
def blossom_cluster(seed, radius, palette):
    R = int(radius * U); im = Image.new('RGBA', (R * 2 + 30, R * 2 + 30)); r = rnd(seed)
    cols = palette
    for i in range(int(90 * (radius / 80) ** 1.3)):
        a = r.random() * 6.283; rr = r.random() ** .6 * R
        x = R + 15 + math.cos(a) * rr; y = R + 15 + math.sin(a) * rr * .72
        shade = cols[min(len(cols) - 1, int((y / (R * 2 + 30)) * len(cols) + r.random() - .3) if y > 0 else 0)]
        sz = int(r.uniform(11, 21) * U)
        fl = petal(shade, sz, int(r.random() * 24))
        im.alpha_composite(fl, (max(0, int(x - sz / 2)), max(0, int(y - sz / 2))))
    return im

PINK_N = ((255, 196, 222), (232, 140, 186), (170, 92, 150))
PINK_D = ((255, 236, 242), (255, 188, 212), (236, 140, 176))
PINK_G = ((255, 224, 216), (250, 168, 180), (196, 112, 148))

@lru_cache(None)
def tree(side, bark, seed):
    """trunk layer plus blossom cluster positions"""
    p = P(); r = rnd(seed); tips = []
    def branch(x, y, ang, ln, wd, depth):
        x2 = x + math.cos(ang) * ln * H / W; y2 = y - math.sin(ang) * ln
        mx = (x + x2) / 2 + r.uniform(-.012, .012); my = (y + y2) / 2 + r.uniform(-.012, .012)
        p.line([(x, y), (mx, my), (x2, y2)], bark + (255,), wd)
        p.dot(x2, y2, wd / 2, bark + (255,))
        if depth <= 1: tips.append((x2, y2))
        if depth > 0:
            for da in (r.uniform(.25, .7), -r.uniform(.25, .7)):
                branch(x2, y2, ang + da, ln * r.uniform(.66, .82), wd * .6, depth - 1)
    x0 = .06 if side < 0 else .94
    branch(x0, 1.04, math.pi / 2 - side * .12, .36, 62, 4)
    branch(x0, .74, math.pi / 2 + side * .95, .24, 26, 3)
    return p.im, tips

def sakura(frame, t, side, palette=PINK_D, bark=(52, 34, 40), seed=5, ox=0):
    trunk, tips = tree(side, bark, seed)
    sway = math.sin(t * .8 + side) * 4 * U
    put(frame, trunk, ox, 0)
    for i, (x, y) in enumerate(tips):
        c = blossom_cluster(i % 7, 62 + (i * 13) % 42, palette)
        dx = math.sin(t * 1.5 + i * 1.7) * 6 * U + sway; dy = math.cos(t * 1.9 + i) * 4 * U - pulse(t) * 3 * U
        frame.paste(c, (int(x * W - c.width / 2 + dx + ox), int(y * H - c.height / 2 + dy)), c)

@lru_cache(None)
def soft_dot(r, col):
    r = max(2, int(r * U)); g = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) / r
    a = (np.clip(1 - g, 0, 1) ** 2 * 255).astype(np.uint8)
    im = Image.new('RGBA', (2 * r + 1, 2 * r + 1), col + (0,)); im.putalpha(Image.fromarray(a)); return im

def glow(frame, x, y, r, col, a=1.):
    s = soft_dot(r, col)
    m = s.getchannel('A')
    if a < 1: m = m.point([int(i * clamp(a)) for i in range(256)])
    frame.paste(col, (int(x - s.width / 2), int(y - s.height / 2)), m)

@lru_cache(None)
def cloud(seed, col, w):
    w = int(w * U); h = w // 2; r = rnd(seed)
    m = Image.new('L', (w, h)); d = ImageDraw.Draw(m)
    for i in range(16):
        cx = r.uniform(.2, .8) * w; rr = r.uniform(.07, .17) * w * (1 - abs(cx / w - .5))
        cy = h * .66 - rr * r.uniform(.3, .9)
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=235)
    d.rounded_rectangle([w * .14, h * .55, w * .86, h * .72], h * .08, fill=235)
    im = Image.new('RGBA', (w, h), col + (0,)); im.putalpha(m.filter(ImageFilter.GaussianBlur(w * .012))); return im

def clouds(frame, t, col, n=5, y=(.05, .35), seed=8, speed=.012, width=(300, 620)):
    r = rnd(seed).random((n, 4))
    for i, (x, yy, w, s) in enumerate(r):
        c = cloud(i + seed, col, int(width[0] + (width[1] - width[0]) * w))
        xx = ((x + t * speed * (.5 + s)) % 1.4) * W - c.width
        frame.paste(c, (int(xx), int((y[0] + (y[1] - y[0]) * yy) * H)), c)

def stars(frame, t, n=170, ymax=.55):
    d = ImageDraw.Draw(frame)
    for i, (x, y, q) in enumerate(rnd(4).random((n, 3))):
        tw = .5 + .5 * math.sin(t * (1 + 3 * q) + i)
        rr = (1 + 1.6 * q * tw) * U; xx, yy = x * W, y * H * ymax
        v = int(130 + 125 * tw)
        d.ellipse([xx - rr, yy - rr, xx + rr, yy + rr], fill=(v, v, 255))
        if i % 23 == 0:
            L = 10 * U * tw; d.line([xx - L, yy, xx + L, yy], fill=(v, v, 255)); d.line([xx, yy - L, xx, yy + L], fill=(v, v, 255))
    k = (t % 7.3) / .7                                           # shooting star
    if k < 1:
        sx = (.15 + (int(t / 7.3) * .37) % .65) * W + k * .22 * W; sy = .08 * H + k * .14 * H
        d.line([sx - 90 * U * (1 - k), sy - 56 * U * (1 - k), sx, sy], fill=(220, 230, 255), width=max(1, int(3 * U)))

def disc(frame, x, y, r, col, halo=None):
    glow(frame, x * W, y * H, r * 3.4, halo or col, .7)
    s = 4; R = int(r * U)
    m = Image.new('L', (R * 2 * s, R * 2 * s)); ImageDraw.Draw(m).ellipse([0, 0, R * 2 * s - 1, R * 2 * s - 1], fill=255)
    frame.paste(col, (int(x * W - R), int(y * H - R)), m.resize((R * 2, R * 2), Image.LANCZOS))

def birds(frame, t, col, x0, y0, n=6, speed=.035):
    d = ImageDraw.Draw(frame)
    for i in range(n):
        x = (x0 + t * speed * (1 + .08 * i) - .045 * i + .013 * math.sin(i * 7)) % 1.2 - .1
        y = y0 + .028 * ((i * 3) % 4) + .008 * math.sin(t * 2 + i)
        fl = math.sin(t * 9 + i * 1.9); s = (17 - i % 3 * 3) * U; X, Y = x * W, y * H
        d.line([(X - s, Y - s * fl * .7), (X - s * .4, Y - s * .2 * fl), (X, Y), (X + s * .4, Y - s * .2 * fl), (X + s, Y - s * fl * .7)],
               fill=col, width=max(1, int(3 * U)), joint='curve')

def figure(d, x, y, sc, col, t, phase, walk=True, umbrella=False):
    """small original silhouette with a coloured scarf"""
    u = sc * U; ink = (20, 18, 34)
    st = math.sin(t * math.pi / BEAT + phase) if walk else 0
    b = abs(st) * 4 * u
    for s in (-1, 1):
        d.line([(x + 5 * s * u, y - 48 * u - b), (x + 5 * s * u + st * s * 17 * u, y)], fill=ink, width=max(2, int(10 * u)))
    d.polygon([(x - 17 * u, y - 44 * u - b), (x - 11 * u, y - 96 * u - b), (x + 11 * u, y - 96 * u - b), (x + 17 * u, y - 44 * u - b)], fill=ink)
    d.ellipse([x - 15 * u, y - 128 * u - b, x + 15 * u, y - 98 * u - b], fill=ink)
    wv = math.sin(t * 5 + phase) * 6 * u
    d.line([(x - 13 * u, y - 94 * u - b), (x + 13 * u, y - 94 * u - b)], fill=col, width=max(2, int(9 * u)))
    d.line([(x - 9 * u, y - 93 * u - b), (x - 30 * u, y - 84 * u - b + wv), (x - 48 * u, y - 90 * u - b - wv)], fill=col, width=max(2, int(8 * u)), joint='curve')
    if umbrella:
        d.line([(x + 14 * u, y - 70 * u), (x + 4 * u, y - 160 * u)], fill=(230, 230, 240), width=max(1, int(4 * u)))
        d.pieslice([x - 62 * u, y - 204 * u, x + 70 * u, y - 116 * u], 180, 360, fill=col)
        for i in range(4):
            d.ellipse([x + (-62 + i * 33) * u, y - 169 * u, x + (-29 + i * 33) * u, y - 151 * u], fill=col)

def trio(frame, t, xs, y, sc=1.3, walk=True, umbrella=False):
    d = ImageDraw.Draw(frame)
    for i, x in enumerate(xs):
        figure(d, x * W, y * H + (i % 2) * 6 * U, sc * (1 - .06 * (i == 2)), RGB[i], t, i * 1.3, walk, umbrella)

@lru_cache(None)
def torii(col, cx, base, sc):
    p = P(); w, h = .11 * sc, .30 * sc
    for s in (-1, 1):
        p.poly([(cx + s * w * .72 - .008 * sc, base - h), (cx + s * w * .72 + .008 * sc, base - h),
                (cx + s * w * .80 + .010 * sc, base), (cx + s * w * .80 - .010 * sc, base)], col)
    top = [(cx + w * k, base - h - .045 * sc - .03 * sc * k ** 2) for k in np.linspace(-1.12, 1.12, 20)]
    p.poly(top + [(x, y + .03 * sc) for x, y in top[::-1]], col)
    p.rect(cx - w * .96, base - h + .035 * sc, cx + w * .96, base - h + .06 * sc, col)
    p.rect(cx - .008 * sc, base - h - .012 * sc, cx + .008 * sc, base - h + .035 * sc, col)
    return p.im

def lantern(frame, t, x, y, sc, i, col=(255, 120, 70), string=True):
    sw = math.sin(t * 2.1 + i * 1.3) * 7 * U * sc
    X, Y = x * W + sw, y * H
    u = U * sc
    d = ImageDraw.Draw(frame)
    if string: d.line([(x * W, Y - 66 * u), (X, Y - 34 * u)], fill=(40, 24, 30), width=max(1, int(3 * u)))
    glow(frame, X, Y, 105 * sc, col, .45 + .2 * pulse(t + i * .1))
    d = ImageDraw.Draw(frame)
    d.ellipse([X - 27 * u, Y - 34 * u, X + 27 * u, Y + 34 * u], fill=mix(col, (255, 225, 170), .35))
    for k in (-18, -6, 6, 18):
        hw = 27 * u * math.sqrt(1 - (k / 34) ** 2)
        d.line([(X - hw, Y + k * u), (X + hw, Y + k * u)], fill=col, width=max(1, int(2 * u)))
    for k in (-34, 30):
        d.rectangle([X - 14 * u, Y + k * u, X + 14 * u, Y + (k + 6) * u], fill=(40, 24, 30))

def fireworks(frame, t, shots):
    d = ImageDraw.Draw(frame)
    for t0, x, y, c, size in shots:
        a = t - t0
        if -0.7 < a < 0:
            k = 1 + a / .7; yy = H * (.78 - (.78 - y) * (1 - (1 - k) ** 2))
            d.line([(x * W, yy + 40 * U), (x * W, yy)], fill=(255, 220, 170), width=max(1, int(3 * U)))
        elif 0 <= a < 2.2:
            fade = 1 - ramp(a, .7, 2.2); R = size * U * (1 - math.exp(-a * 3.2))
            glow(frame, x * W, y * H, size * 1.1, c, .28 * fade)
            d = ImageDraw.Draw(frame)
            for ring, n, sc, col in ((0, 30, 1., c), (1, 18, .6, mix(c, (255, 255, 255), .55))):
                for i in range(n):
                    an = i / n * 6.283 + ring * .2
                    px = x * W + math.cos(an) * R * sc; py = y * H + math.sin(an) * R * sc + 50 * U * a * a * .5
                    qx = x * W + math.cos(an) * R * sc * .8; qy = y * H + math.sin(an) * R * sc * .8 + 35 * U * a * a * .5
                    d.line([(qx, qy), (px, py)], fill=mix((30, 25, 60), col, fade), width=max(1, int(3 * U)))
                    rr = (3.6 if ring == 0 else 2.6) * U * fade
                    d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=mix((30, 25, 60), col, min(1, fade * 1.2)))

def fireflies(frame, t, n=40, y=(.5, .95)):
    for i, (x, yy, q, w) in enumerate(rnd(9).random((n, 4))):
        X = ((x + .03 * math.sin(t * (.4 + q) + i)) % 1) * W
        Y = (y[0] + (y[1] - y[0]) * yy + .025 * math.sin(t * (.7 + w) + i * 2)) * H
        a = max(0, math.sin(t * (1 + 2 * w) + i * 1.7))
        glow(frame, X, Y, 16 + 10 * q, (200, 255, 120), a)
        glow(frame, X, Y, 4, (255, 255, 220), a)

def grass(frame, t, col, y0, n=190, h=(30, 80), seed=12):
    d = ImageDraw.Draw(frame)
    for i, (x, q, w) in enumerate(rnd(seed).random((n, 3))):
        X = x * W; Y = H * (y0 + (1.02 - y0) * q); L = (h[0] + (h[1] - h[0]) * w) * U * (.5 + q)
        sw = math.sin(t * 2.2 - x * 9 + q * 3) * L * .22
        d.line([(X, Y), (X + sw * .35, Y - L * .6), (X + sw, Y - L)], fill=mix(col, (255, 255, 255), w * .14), width=max(1, int(3 * U)), joint='curve')

def rays(frame, t, x, y, col, a):
    if a <= 0: return
    m = Image.new('L', (W // 6, H // 6)); d = ImageDraw.Draw(m); cx, cy = x * W / 6, y * H / 6
    for i in range(11):
        an = i / 11 * 6.283 + t * .06
        d.polygon([(cx, cy), (cx + math.cos(an) * W, cy + math.sin(an) * W), (cx + math.cos(an + .17) * W, cy + math.sin(an + .17) * W)], fill=int(34 * a))
    frame.paste(col, (0, 0), m.filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR))

# ================= scenes =================
def sc_night(t):
    f = sky((8, 10, 38), (34, 30, 84), (110, 70, 132)).copy()
    stars(f, t); disc(f, .80, .19, 62, (255, 244, 214), (170, 160, 255))
    clouds(f, t, (86, 74, 142), 4, (.18, .42), 3, .01)
    drift = math.sin(t * .14) * 18 * U
    put(f, fuji((80, 74, 148), (214, 210, 250)), drift * .4)
    put(f, hills((26, 26, 66), .76, .03, 2, True), drift)
    water(f, t, .79, (20, 24, 70), .42)
    for i in range(7):                                       # floating paper lanterns
        x = (.12 + i * .137 + t * .008) % 1.1 - .05; y = .86 + .05 * ((i * 3) % 3) / 2 + .006 * math.sin(t * 2 + i)
        glow(f, x * W, y * H, 60, (255, 160, 80), .6)
        ImageDraw.Draw(f).rounded_rectangle([x * W - 14 * U, y * H - 18 * U, x * W + 14 * U, y * H + 10 * U], 6 * U, fill=(255, 212, 150))
    sakura(f, t, -1, PINK_N, (30, 20, 38), 5, drift * 1.6); sakura(f, t, 1, PINK_N, (30, 20, 38), 14, drift * 1.6)
    for i in range(4): lantern(f, t, .24 + i * .045, .12 + .025 * math.sin(i * 2), .62, i)
    falling(f, t, 80, PINK_N[:2])
    return f

@lru_cache(None)
def station_layer():
    p = P(); ink = (44, 30, 56, 255)
    for x in (.09, .40, .71, 1.02):                              # utility poles and wires
        p.line([(x, .25), (x, .82)], ink, 9)
        for y in (.28, .33): p.line([(x - .022, y), (x + .022, y)], ink, 6)
        for y in (.28, .33):
            for dx in (-.02, .02):
                p.line([(x + dx - .31 + .31 * k, y + .045 * (1 - (2 * k - 1) ** 2)) for k in np.linspace(0, 1, 14)], (44, 30, 56, 200), 2)
    return p.im

def sc_train(t):
    f = sky((48, 56, 118), (166, 104, 148), (255, 170, 128), (255, 214, 160)).copy()
    k = ramp(t, 23, 42)
    disc(f, .66, .44 + .2 * k, 74, (255, 232, 186), (255, 150, 110))
    clouds(f, t, (255, 184, 168), 6, (.06, .34), 21, .016)
    birds(f, t, (60, 36, 66), .1, .17)
    put(f, hills((122, 80, 128), .66, .06, 7), -(t - 23) * 1.4 * U)
    put(f, hills((86, 56, 100), .73, .035, 17, True), -(t - 23) * 2.6 * U)
    put(f, station_layer())
    d = ImageDraw.Draw(f)
    d.rectangle([0, H * .755, W, H * .80], fill=(60, 38, 66))     # embankment
    for tstart in (27.5, 36.5):                                   # passing train
        pr = (t - tstart) / 7
        if 0 < pr < 1:
            x = W * (1.05 - 2.6 * pr)
            for c in range(5):
                cx = x + c * 262 * U; y = H * .758
                d.rounded_rectangle([cx, y - 92 * U, cx + 250 * U, y - 8 * U], 14 * U, fill=(238, 226, 214))
                d.rectangle([cx, y - 34 * U, cx + 250 * U, y - 22 * U], fill=RGB[c % 3])
                for j in range(5):
                    d.rounded_rectangle([cx + (16 + j * 45) * U, y - 78 * U, cx + (48 + j * 45) * U, y - 44 * U], 5 * U, fill=(255, 222, 128))
                for wx in (44, 200):
                    d.ellipse([cx + (wx - 13) * U, y - 14 * U, cx + (wx + 13) * U, y + 10 * U], fill=(30, 22, 40))
    d.rectangle([0, H * .80, W, H], fill=(70, 66, 78))
    water(f, t, .80, (96, 70, 100), .38)                          # flooded rice field
    d = ImageDraw.Draw(f)
    for j in range(4):
        yy = H * (.83 + .048 * j)
        for i in range(34):
            x = (i + .5 * (j % 2)) / 33 * W; L = (12 + 7 * j) * U; sw = math.sin(t * 2 + i * .5 + j) * 4 * U
            for s in (-1, 0, 1):
                d.line([(x, yy), (x + s * L * .4 + sw, yy - L)], fill=(62, 108, 72), width=max(1, int(3 * U)))
    trio(f, t, (.13, .5 + .02 * math.sin(t * .3), .86), .99, 1.35)
    falling(f, t, 22, [(255, 210, 190), (255, 180, 170)], 31, .7, 1.6, (10, 20))
    return f

@lru_cache(None)
def hydrangea(seed):
    R = int(150 * U); im = Image.new('RGBA', (R * 2, R * 2)); d = ImageDraw.Draw(im); r = rnd(seed)
    for i in range(16):
        x, y = R + r.uniform(-.8, .8) * R, R + r.uniform(-.2, .8) * R; a = r.random() * 6.28; L = r.uniform(.3, .5) * R
        d.polygon([(x, y), (x + math.cos(a - .45) * L * .6, y + math.sin(a - .45) * L * .6), (x + math.cos(a) * L, y + math.sin(a) * L),
                   (x + math.cos(a + .45) * L * .6, y + math.sin(a + .45) * L * .6)], fill=(36, int(r.uniform(90, 130)), 84, 255))
    base = [(110, 140, 255), (168, 120, 236), (232, 130, 196), (96, 190, 236)][seed % 4]
    for i in range(130):
        a = r.random() * 6.283; rr = r.random() ** .5 * R * .6
        x, y = R + math.cos(a) * rr, R * .9 + math.sin(a) * rr * .8; s = 11 * U
        col = mix(base, (255, 255, 255), float(r.random()) * .4)
        for q in range(4):
            qa = q * 1.571 + a; ex, ey = x + math.cos(qa) * s * .6, y + math.sin(qa) * s * .6
            d.ellipse([ex - s * .6, ey - s * .6, ex + s * .6, ey + s * .6], fill=col + (255,))
        d.ellipse([x - 2 * U, y - 2 * U, x + 2 * U, y + 2 * U], fill=(255, 250, 220, 255))
    return im

def sc_rain(t):
    clear = ramp(t, 47.5, 50.5)
    f = Image.blend(sky((30, 40, 70), (70, 92, 124), (120, 142, 160)), sky((50, 96, 170), (128, 180, 220), (222, 232, 226)), clear)
    clouds(f, t, mix((104, 118, 146), (240, 240, 246), clear), 8, (.0, .3), 41, .02, (420, 760))
    put(f, hills((62, 88, 112), .68, .06, 12)); put(f, hills((40, 68, 86), .77, .03, 13, True))
    water(f, t, .80, (52, 78, 104), .45)
    d = ImageDraw.Draw(f)
    for i, (x, y, q) in enumerate(rnd(51).random((34, 3))):       # ripple rings
        a = (t * 1.3 + q) % 1; R = 62 * U * a; X, Y = x * W, H * (.82 + .17 * y)
        if clear < q: d.ellipse([X - R, Y - R * .28, X + R, Y + R * .28], outline=mix((190, 215, 240), (70, 100, 130), a), width=max(1, int(2 * U)))
    trio(f, t, (.36, .5, .64), .86, 1.25, True, True)
    for i, x in enumerate((-.01, .09, .19, .75, .85, .95)):
        h = hydrangea(i); y = H * (.80 + .05 * (i % 2)) + math.sin(t * 2 + i) * 4 * U - pulse(t) * 5 * U
        f.paste(h, (int(x * W - h.width / 2 + math.sin(t * 1.2 + i) * 5 * U + 40 * U), int(y)), h)
    d = ImageDraw.Draw(f)
    n = int(330 * (1 - clear))
    for x, y, q in rnd(52).random((330, 3))[:n]:
        Y = ((y + t * (1.3 + q)) % 1.1 - .05) * H; X = ((x * 1.2 - .1) - t * .05) % 1.1 * W
        d.line([X, Y, X - 7 * U, Y + (30 + 30 * q) * U], fill=(178, 204, 236), width=max(1, int((1 + q) * 1.3 * U)))
    return f

def sc_rainbow(t):
    f = sky((46, 104, 196), (116, 180, 232), (224, 238, 232)).copy()
    rays(f, t, .88, .06, (255, 248, 214), 1)
    disc(f, .88, .10, 56, (255, 248, 218))
    clouds(f, t, (250, 250, 255), 6, (.04, .36), 61, .018)
    k = ramp(t, 56.6, 60.0)
    if k > 0:
        m = Image.new('RGBA', (W // 2, H // 2)); d = ImageDraw.Draw(m)
        cols = [(255, 84, 84), (255, 156, 60), (255, 228, 80), (90, 214, 110), (70, 196, 250), (84, 112, 236), (168, 100, 226)]
        for i, c in enumerate(cols):
            rx, ry = W / 2 * (.46 - i * .0085), H / 2 * (.66 - i * .012)
            d.arc([W / 4 - rx, H * .39 - ry, W / 4 + rx, H * .39 + ry], 180, 180 + 180 * k, fill=c + (170,), width=max(2, int(8 * U)))
        m = m.resize((W, H), Image.BILINEAR); f.paste(m, (0, 0), m)
    put(f, fuji((78, 114, 178), (250, 250, 255), .80, .36, .5, .40))
    put(f, hills((64, 140, 118), .76, .04, 62, True))
    water(f, t, .80, (84, 150, 190), .28)
    for i in range(14):                                           # sun sparkles
        a = max(0, math.sin(t * 3 + i * 2.3))
        glow(f, ((i * .618) % 1) * W, H * (.83 + .14 * ((i * .37) % 1)), 16, (255, 255, 255), a)
    birds(f, t, (250, 250, 255), .25, .14, 7, .05)
    sakura(f, t, -1, PINK_D, (62, 40, 46), 5, -40 * U)
    falling(f, t, 55, PINK_D[:2], 63)
    return f

def sc_avenue(t):
    late = ramp(t, 72, 82)
    f = Image.blend(sky((60, 80, 176), (178, 134, 196), (255, 188, 180)), sky((44, 40, 120), (146, 80, 156), (255, 146, 128)), late)
    disc(f, .5, .47, 92, (255, 236, 206), (255, 160, 140)); rays(f, t, .5, .47, (255, 220, 200), 1)
    clouds(f, t, (255, 196, 206), 5, (.05, .3), 71, .022)
    put(f, fuji((112, 86, 152), (255, 226, 232), .70, .34, .5, .32))
    d = ImageDraw.Draw(f)
    d.rectangle([0, H * .69, W, H], fill=(72, 92, 92))
    water(f, t, .69, (116, 82, 140), .30)
    d = ImageDraw.Draw(f)
    d.polygon([(W * .485, H * .69), (W * .515, H * .69), (W * .80, H * 1.02), (W * .20, H * 1.02)], fill=(196, 148, 160))
    z = (t * .28) % 1
    items = sorted([((i / 9 + z) % 1, s) for i in range(9) for s in (-1, 1)])
    for q, s in items:                                            # trees rushing past in perspective
        e = q ** 2.1; X = W * (.5 + s * (.04 + .52 * e)); Y = H * (.69 + .42 * e); sc = .08 + 1.6 * e
        d.line([(X, Y), (X, Y - 250 * U * sc)], fill=(66, 40, 58), width=max(1, int(24 * U * sc)))
        d.line([(X, Y - 150 * U * sc), (X - s * 90 * U * sc, Y - 290 * U * sc)], fill=(66, 40, 58), width=max(1, int(13 * U * sc)))
        base = blossom_cluster(int(q * 9) % 3 + 20, 150, PINK_G)
        for dx, dy, m in ((0, -300, 1.25), (-s * 120, -300, .9), (s * 80, -230, .75)):
            w = max(8, int(base.width * sc * m * .9)); h = max(8, int(base.height * sc * m * .9))
            c = base.resize((w, h), Image.BILINEAR)
            f.paste(c, (int(X + dx * U * sc - w / 2), int(Y + dy * U * sc - h / 2 + math.sin(t * 2 + q * 9) * 5 * U)), c)
        d = ImageDraw.Draw(f)
    for i in range(10):
        x = (i + .5) / 10; lantern(f, t, x, .055 + .03 * math.sin(x * math.pi * 3), .55, i, RGB[i % 3])
    trio(f, t, (.42, .5, .58), .965, 1.55)
    burst = 1 + ramp(t, 82, 87)
    falling(f, t, int(90 * burst), PINK_D, 72, 1.3, 2.2 * burst, (12, 36))
    return f

def mini(kind, w, h):
    return SCENE_STILL[kind]().resize((w, h), Image.LANCZOS)

@lru_cache(None)
def polaroid(kind):
    w, h = int(330 * U), int(360 * U); im = Image.new('RGBA', (w, h), (250, 246, 236, 255))
    pw, ph = int(296 * U), int(272 * U)
    src = SCENE_STILL[kind](); side = src.crop((W // 2 - H // 2, 0, W // 2 + H // 2, H))
    im.paste(side.resize((pw, ph), Image.LANCZOS), (int(17 * U), int(17 * U)))
    ImageDraw.Draw(im).rectangle([w * .36, 0, w * .64, 18 * U], fill=RGB[len(kind) % 3] + (255,))
    return im

def sc_festival(t):
    f = sky((10, 12, 46), (44, 26, 88), (128, 52, 112)).copy()
    stars(f, t, 90, .4)
    fireworks(f, t, [(BEAT0 + n * BEAT, .1 + (n * .383) % .8, .12 + .12 * ((n * 7) % 3) / 2, RGB[n % 3], 150)
                     for n in range(188, 248, 8)])
    put(f, hills((32, 20, 58), .70, .03, 81, True))
    d = ImageDraw.Draw(f)
    d.rectangle([0, H * .78, W, H], fill=(58, 30, 54))
    for i in range(7):                                             # food stalls
        x = (i * .163 - (t - 89) * .012) % 1.14 - .1; X, Y = x * W, H * .66
        glow(f, X + 100 * U, Y + 110 * U, 190, (255, 170, 90), .55); d = ImageDraw.Draw(f)
        d.rectangle([X, Y + 40 * U, X + 200 * U, Y + 170 * U], fill=(120, 66, 54))
        d.rectangle([X + 14 * U, Y + 56 * U, X + 186 * U, Y + 120 * U], fill=(255, 200, 120))
        for j in range(6):
            d.polygon([(X - 14 * U + j * 38 * U, Y), (X - 14 * U + (j + 1) * 38 * U, Y), (X - 14 * U + (j + 1) * 38 * U, Y + 44 * U), (X - 14 * U + j * 38 * U, Y + 44 * U)],
                      fill=RGB[i % 3] if j % 2 else (248, 238, 224))
            d.pieslice([X - 14 * U + j * 38 * U, Y + 26 * U, X - 14 * U + (j + 1) * 38 * U, Y + 62 * U], 0, 180, fill=RGB[i % 3] if j % 2 else (248, 238, 224))
    for row, y0 in ((0, .03), (1, .12)):
        pts = [(x * W, H * (y0 + .06 * math.sin(math.pi * ((x * 2 + row * .5) % 1)))) for x in np.linspace(0, 1, 50)]
        ImageDraw.Draw(f).line(pts, fill=(36, 22, 40), width=max(1, int(3 * U)))
        for i in range(9):
            x = (i + .5 + row * .4) / 9.4
            lantern(f, t, x, y0 + .06 * math.sin(math.pi * ((x * 2 + row * .5) % 1)) + .055, .7, i + row * 9, (240, 76, 60) if i % 3 else (255, 180, 80), False)
    n0 = int((t - BEAT0) / (BEAT * 4))
    kinds = ['night', 'train', 'rainbow', 'avenue', 'rain']
    for n in range(n0 - 2, n0 + 1):                                # memory snapshots thrown onto the night
        tb = BEAT0 + n * BEAT * 4; age = t - tb
        if tb < 89 or age < 0: continue
        side = -1 if n % 2 else 1; k = back(age / .45)
        p = polaroid(kinds[n % 5]).rotate(side * (-9 + 3 * math.sin(age * 2)) + (1 - k) * 60 * side, expand=True, resample=Image.BICUBIC)
        X = W * (.5 + side * (.37 - .02 * (n % 3))) + (1 - k) * side * W * .4; Y = H * (.62 + .04 * ((n * 3) % 3)) - age * 14 * U
        al = p.getchannel('A')
        if age > 3.0: al = al.point([int(i * (1 - ramp(age, 3.0, 5.6))) for i in range(256)])
        f.paste(p, (int(X - p.width / 2), int(Y - p.height / 2)), al)
    trio(f, t, (.43, .5, .57), .985, 1.45, False)
    falling(f, t, 45, [RGB[0], RGB[1], RGB[2], (255, 230, 150)], 82, .8, .7, (8, 16))
    return f

def sc_hanabi(t):
    f = sky((4, 6, 26), (16, 20, 62), (52, 36, 96)).copy()
    stars(f, t, 130, .5)
    shots = []
    for i, n in enumerate(range(246, 282, 2)):
        tt = BEAT0 + n * BEAT
        shots.append((tt, .12 + (i * .311) % .76, .15 + .2 * ((i * 5) % 7) / 7, [RGB[0], RGB[1], RGB[2], (255, 214, 130)][i % 4], 190 + 60 * (i % 3)))
    shots.append((130.6, .5, .28, (255, 244, 224), 380))
    fireworks(f, t, shots)
    put(f, fuji((46, 48, 104), (150, 156, 214), .74, .46, .24, .30))
    put(f, hills((14, 16, 44), .72, .025, 91, True))
    water(f, t, .745, (10, 14, 46), .25)
    put(f, torii((210, 62, 58, 255), .72, .90, 1.15))
    d = ImageDraw.Draw(f)
    d.polygon([(-10, H), (-10, H * .87), (W * .2, H * .91), (W * .44, H), ], fill=(9, 10, 26))
    trio(f, t, (.07, .12, .17), .925, 1.2, False)
    fireflies(f, t, 45, (.66, .96))
    return f

def sc_dawn(t):
    k = ramp(t, 132, 158)
    f = Image.blend(sky((26, 30, 82), (94, 72, 138), (214, 122, 134), (255, 172, 130)),
                    sky((92, 138, 208), (190, 182, 222), (255, 206, 176), (255, 234, 184)), k)
    if k < .8: stars(f, t, int(90 * (1 - k)), .3)
    sy = .70 - .34 * k
    rays(f, t, .5, sy, (255, 226, 180), k)
    disc(f, .5, sy, 98, (255, 242, 206), (255, 160, 120))
    clouds(f, t, mix((150, 100, 148), (255, 224, 214), k), 6, (.05, .33), 101, .009)
    put(f, fuji(mix((60, 46, 100), (108, 108, 174), k), mix((216, 160, 190), (255, 236, 232), k), .77, .42, .27, .34), math.sin(t * .1) * 10 * U)
    put(f, hills((70, 56, 100), .745, .025, 102, True))
    water(f, t, .765, (160, 112, 140), .25)
    for i in range(3):                                             # mist
        c = cloud(200 + i, (255, 226, 220), 800)
        f.paste(c, (int(((i * .4 + t * .012) % 1.5) * W - c.width), int(H * .65)), c.getchannel('A').point([int(v * .45) for v in range(256)]))
    birds(f, t, (54, 40, 74), .0, .2, 8, .028)
    put(f, hills((38, 32, 56), .93, .012, 103))
    apart = ramp(t, 145.5, 153); together = ramp(t, 156.5, 163.5)
    s = apart * (1 - together)
    trio(f, t, (.44 - .30 * s, .5, .56 + .30 * s), .945, 1.45, True)
    grass(f, t, (46, 44, 62), .93, 150)
    falling(f, t, 26, PINK_G[:2], 104, .6, 1.)
    return f

def sc_day(t):
    f = sky((66, 122, 214), (140, 192, 242), (236, 232, 240)).copy()
    rays(f, t, .5, -.05, (255, 250, 230), 1)
    clouds(f, t, (255, 255, 255), 7, (.05, .45), 111, .03)
    put(f, fuji((104, 134, 200), (255, 255, 255), .82, .46, .5, .36))
    put(f, hills((116, 176, 126), .80, .035, 112)); put(f, hills((84, 146, 104), .89, .02, 113))
    trio(f, t, (.43, .5, .57), .955, 1.4)
    sakura(f, t, -1, PINK_D, (70, 46, 50), 5, -20 * U); sakura(f, t, 1, PINK_D, (70, 46, 50), 14, 20 * U)
    for i in range(12):                                            # pages taking flight
        x = (i * .137 + (t - 166) * (.05 + .004 * i)) % 1.15 - .07
        y = .62 - ((t - 166) * .03 + i * .071) % .6 + .03 * math.sin(t * 3 + i)
        a = math.sin(t * 2.4 + i) * .5; w, h = 34 * U * (.35 + .65 * abs(math.cos(t * 3 + i))), 44 * U
        X, Y = x * W, y * H; c, s = math.cos(a), math.sin(a)
        ImageDraw.Draw(f).polygon([(X + px * c - py * s, Y + px * s + py * c) for px, py in ((-w, -h), (w, -h), (w, h), (-w, h))], fill=(252, 250, 240))
    grass(f, t, (70, 132, 88), .92, 150, seed=114)
    falling(f, t, 110, PINK_D, 115, 1.1, 1.7, (12, 34))
    return f

def sc_momiji(t):
    k = ramp(t, 180.6, 184.6)
    f = sky((86, 28, 66), (190, 56, 56), (255, 126, 54), (255, 188, 92)).copy()
    disc(f, .5, .44 + .16 * k, 180, (255, 112, 52), (255, 130, 60))
    clouds(f, t, (255, 130, 92), 5, (.1, .45), 121, .02)
    birds(f, t * 1.3, (60, 16, 28), .15, .2, 9)
    put(f, hills((122, 40, 48), .74, .05, 122, True))
    water(f, t, .78, (150, 52, 50), .25)
    put(f, torii((42, 10, 20, 255), .5, .93, 1.55))
    put(f, hills((40, 12, 24), .94, .014, 123))
    trio(f, t, (.455, .5, .545), .96, 1.15, False)
    for i, (x, y, q) in enumerate(rnd(124).random((150, 3))):     # maple canopy
        side = 0 if i % 2 else 1
        X = (side + (1 if side == 0 else -1) * x * x * .30) * W; Y = (y * y * .46 - .04) * H
        sp = maple([(206, 36, 40), (240, 84, 36), (164, 20, 44)][i % 3], int((40 + 50 * q) * U), int(math.sin(t * 2 + i) * 2 + i) % 24)
        f.paste(sp, (int(X - sp.width / 2), int(Y)), sp)
    falling(f, t, 55, [(226, 44, 40), (255, 124, 44), (255, 176, 60)], 125, 1.2, 1.3, (20, 46), maple)
    return f

def sc_summer(t):
    f = sky((18, 74, 190), (50, 146, 236), (176, 226, 250)).copy()
    disc(f, .84, .13, 58, (255, 252, 232))
    for i, (x, w) in enumerate(((.10, 900), (.62, 1100), (.36, 560))):   # towering summer clouds
        c = cloud(300 + i, (255, 255, 255), w)
        f.paste(c, (int(x * W - c.width / 2 + (t - 184) * 9 * U * (i + 1)), int(H * .64 - c.height * .72 - (t - 184) * 5 * U)), c)
    birds(f, t, (255, 255, 255), .3, .2, 5, .05)
    d = ImageDraw.Draw(f)
    d.rectangle([0, H * .62, W, H], fill=(26, 112, 190))
    for j in range(9):
        y = H * (.64 + .036 * j + .001 * j * j); amp = (3 + j * 2.1) * U
        pts = [(x, y + math.sin(x / (50 * U + j * 9 * U) + t * (2 + j * .2) + j) * amp) for x in np.linspace(0, W, 90)]
        d.polygon(pts + [(W, H), (0, H)], fill=mix((34, 132, 204), (10, 68, 144), j / 8))
        d.line(pts, fill=mix((196, 234, 250), (110, 190, 236), j / 8), width=max(1, int((1.5 + j * .5) * U)))
    d.polygon([(0, H), (0, H * .90), (W * .5, H * .925), (W, H * .89), (W, H)], fill=(238, 214, 164))
    trio(f, t, (.44, .5, .56), .965, 1.3)
    d = ImageDraw.Draw(f)                                          # wind chime
    sw = math.sin(t * 2.6) * 16 * U; X = W * .12
    d.line([(X, 0), (X + sw * .4, H * .14)], fill=(240, 250, 255), width=max(1, int(3 * U)))
    cx, cy = X + sw * .4, H * .14 + 50 * U
    d.pieslice([cx - 58 * U, cy - 52 * U, cx + 58 * U, cy + 64 * U], 180, 360, fill=(220, 244, 255))
    d.ellipse([cx - 24 * U, cy - 34 * U, cx + 6 * U, cy - 4 * U], fill=RGB[0])
    d.line([(cx, cy), (cx + sw, cy + 90 * U)], fill=(240, 250, 255), width=max(1, int(2 * U)))
    sw2 = sw * 1.5
    d.polygon([(cx + sw - 18 * U, cy + 90 * U), (cx + sw + 18 * U, cy + 90 * U), (cx + sw2 + 18 * U, cy + 190 * U), (cx + sw2 - 18 * U, cy + 190 * U)], fill=(255, 255, 255))
    return f

@lru_cache(None)
def bamboo_stalk(col, wd, seed):
    w = int(320 * U); h = H + 40; im = Image.new('RGBA', (w, h)); d = ImageDraw.Draw(im); x = w // 2; ww = wd * U
    d.rectangle([x - ww / 2, 0, x + ww / 2, h], fill=col + (255,))
    d.rectangle([x - ww / 2, 0, x - ww / 4, h], fill=mix(col, (255, 255, 220), .25) + (255,))
    r = rnd(seed); y = r.uniform(0, 150) * U
    while y < h:
        d.rectangle([x - ww * .62, y, x + ww * .62, y + 8 * U], fill=mix(col, (0, 30, 20), .35) + (255,))
        if r.random() < .55:
            s = 1 if r.random() < .5 else -1
            for i in range(4):
                a = r.uniform(-.5, .9); L = r.uniform(70, 140) * U; bx, by = x + s * ww / 2, y + i * 6 * U
                ex, ey = bx + s * math.cos(a) * L, by + math.sin(a) * L
                d.polygon([(bx, by), ((bx + ex) / 2, (by + ey) / 2 - 11 * U), (ex, ey), ((bx + ex) / 2, (by + ey) / 2 + 7 * U)], fill=mix(col, (180, 255, 140), .2) + (255,))
        y += r.uniform(130, 210) * U
    return im

def sc_bamboo(t):
    f = sky((188, 236, 190), (98, 176, 130), (30, 92, 82)).copy()
    rays(f, t, .5, -.1, (240, 255, 210), 1.6)
    grow = ramp(t, 190.7, 193.5)
    for layer, col, wd, n in ((0, (92, 160, 112), 22, 13), (1, (56, 130, 80), 36, 9), (2, (34, 96, 58), 58, 6)):
        for i in range(n):
            x = (i + .5) / n + .03 * math.sin(i * 7 + layer)
            if layer == 2 and .2 < x < .8: continue
            s = bamboo_stalk(col, wd, i + layer * 20)
            sw = math.sin(t * 1.4 + i + layer) * (5 + 6 * layer) * U
            f.paste(s, (int(x * W - s.width / 2 + sw), int(H * (1 - grow) * (.5 + .2 * ((i * 3) % 4) / 3))), s)
    d = ImageDraw.Draw(f)
    d.rectangle([0, H * .9, W, H], fill=(38, 84, 50))
    trio(f, t, (.43, .5, .57), .955, 1.3)
    grass(f, t, (86, 170, 84), .9, 220, seed=131)
    fireflies(f, t, 30, (.2, .9))
    falling(f, t, 26, [(150, 220, 110), (200, 240, 140)], 132, .9, 1.4, (14, 30))
    return f

def sc_white(t):
    f = sky((132, 172, 228), (198, 210, 242), (255, 224, 216), (255, 240, 214)).copy()
    k = ramp(t, 195.2, 200)
    sy = .64 - .22 * k
    rays(f, t, .5, sy, (255, 255, 244), 1.5)
    disc(f, .5, sy, 120, (255, 253, 240), (255, 216, 180))
    clouds(f, t, (255, 246, 244), 6, (.04, .36), 141, .008)
    put(f, fuji((112, 132, 192), (255, 255, 255), .78, .40, .5, .42))
    put(f, hills((138, 140, 184), .76, .022, 142, True))
    water(f, t, .785, (176, 188, 226), .3)
    put(f, hills((80, 76, 116), .945, .012, 143))
    trio(f, t, (.44, .5, .56), .96, 1.3, False)
    sakura(f, t, -1, PINK_D, (80, 56, 66), 5, -60 * U); sakura(f, t, 1, PINK_D, (80, 56, 66), 14, 60 * U)
    falling(f, t, 45, PINK_D[1:], 144, .7, 1.)
    return f

def sc_finale(t):
    f = sky((20, 18, 66), (74, 40, 118), (214, 100, 150), (255, 176, 140)).copy()
    stars(f, t, 120, .4)
    fireworks(f, t, [(BEAT0 + n * BEAT, .14 + (i * .29) % .72, .14 + .16 * (i % 3) / 2, RGB[i % 3], 230)
                     for i, n in enumerate(range(431, 457, 2))])
    put(f, fuji((52, 36, 96), (236, 196, 232), .78, .46, .5, .36))
    put(f, hills((40, 26, 70), .76, .025, 151, True))
    water(f, t, .785, (92, 46, 104), .3)
    for i, (x, y, z) in enumerate(rnd(152).random((46, 3))):       # sky lanterns rising
        yy = (y - (t - 202) * (.03 + .045 * z)) % 1.0 * H * .9; xx = (x + .012 * math.sin(t + i)) * W; s = (.4 + z) * U
        glow(f, xx, yy, 46 * (.4 + z), (255, 156, 76), .6)
        ImageDraw.Draw(f).polygon([(xx - 13 * s, yy - 17 * s), (xx + 13 * s, yy - 17 * s), (xx + 9 * s, yy + 17 * s), (xx - 9 * s, yy + 17 * s)], fill=(255, 208, 134))
    put(f, hills((28, 16, 44), .935, .014, 153))
    jump = abs(math.sin((t - BEAT0) * math.pi / BEAT)) * .02
    trio(f, t, (.43, .5, .57), .955 - jump, 1.45, False)
    sakura(f, t, -1, PINK_G, (40, 24, 44), 5, -40 * U); sakura(f, t, 1, PINK_G, (40, 24, 44), 14, 40 * U)
    falling(f, t, 120, PINK_D + (RGB[1], RGB[2]), 154, 1.2, 1.2)
    return f

SCENE_STILL = {
    'night': lambda: sc_night(10.), 'train': lambda: sc_train(31.), 'rain': lambda: sc_rain(45.),
    'rainbow': lambda: sc_rainbow(61.), 'avenue': lambda: sc_avenue(70.)}
TIMELINE = [(0, sc_night, None), (23.0, sc_train, 'petals'), (41.6, sc_rain, 'shoji'), (50.4, sc_rainbow, 'iris'),
            (59.9, sc_avenue, 'petals'), (89.1, sc_festival, 'shoji'), (115.8, sc_hanabi, 'fade'), (131.9, sc_dawn, 'ink'),
            (165.8, sc_day, 'petals'), (180.6, sc_momiji, 'iris'), (184.6, sc_summer, 'ink'), (190.8, sc_bamboo, 'shoji'),
            (195.1, sc_white, 'fade'), (202.3, sc_finale, 'petals'), (215.3, sc_white, 'fade')]

def scene_at(t):
    i = max(i for i, s in enumerate(TIMELINE) if s[0] <= t)
    return i

def backdrop(t):
    D = .8
    i = scene_at(t + D / 2)                        # incoming scene during a transition
    if i == 0 or not (-D / 2 <= t - TIMELINE[i][0] < D / 2): return TIMELINE[scene_at(t)][1](t)
    cut, fn, kind = TIMELINE[i]; p = (t - cut + D / 2) / D
    old, new = TIMELINE[i - 1][1](t), fn(t)
    e = p * p * (3 - 2 * p)
    if kind == 'fade': return Image.blend(old, new, e)
    if kind == 'iris':
        m = Image.new('L', (W // 2, H // 2)); d = ImageDraw.Draw(m); R = e * math.hypot(W, H) / 4 * 1.05
        d.ellipse([W / 4 - R, H / 4 - R, W / 4 + R, H / 4 + R], fill=255)
        old.paste(new, (0, 0), m.resize((W, H), Image.BILINEAR))
        d = ImageDraw.Draw(old)
        for c in range(3):
            rr = R * 2 + (c * 16 + 4) * U
            d.ellipse([W / 2 - rr, H / 2 - rr, W / 2 + rr, H / 2 + rr], outline=RGB[c], width=max(2, int(12 * U * (1 - e))))
        return old
    if kind == 'ink':                               # brush strokes paint the next view in
        m = Image.new('L', (W // 4, H // 4)); d = ImageDraw.Draw(m); r = rnd(i)
        for j in range(7):
            k = clamp(p * 1.7 - j * .1)
            if k <= 0: continue
            y = (j + .5) / 7 * H / 4; x1 = k * W / 4 * 1.25; a, b = (0, x1) if j % 2 == 0 else (W / 4 - x1, W / 4)
            d.line([(a - 20, y + r.uniform(-6, 6)), (b + 4, y + r.uniform(-6, 6))], fill=255, width=int(H / 4 / 7 * (1.1 + .6 * k)))
        if p > .85: m = Image.blend(m, Image.new('L', m.size, 255), (p - .85) / .15)
        old.paste(new, (0, 0), m.filter(ImageFilter.GaussianBlur(2)).resize((W, H), Image.BILINEAR))
        return old
    if kind == 'shoji':                             # paper sliding doors close, then open
        close = math.sin(math.pi * p) ** .6
        f = old if p < .5 else new
        d = ImageDraw.Draw(f); w = W / 2 * min(1, close * 1.15)
        for x0, x1 in ((0, w), (W - w, W)):
            if w < 2: continue
            d.rectangle([x0, 0, x1, H], fill=(238, 228, 204))
            off = (x1 - W / 2) if x0 == 0 else x0
            for k in range(5): d.rectangle([off + k * W / 8 - 5 * U, 0, off + k * W / 8 + 5 * U, H], fill=(96, 62, 48))
            for k in range(1, 6): d.rectangle([x0, H * k / 6 - 4 * U, x1, H * k / 6 + 4 * U], fill=(96, 62, 48))
            d.rectangle([x0, H * .86, x1, H], fill=(112, 72, 54))
        return f
    # storm of petals sweeping left to right
    edge = -0.25 + 1.5 * e
    m = Image.new('L', (W // 4, H // 4)); d = ImageDraw.Draw(m)
    d.polygon([(0, 0), (W / 4 * (edge + .12), 0), (W / 4 * (edge - .12), H / 4), (0, H / 4)], fill=255)
    old.paste(new, (0, 0), m.filter(ImageFilter.GaussianBlur(8)).resize((W, H), Image.BILINEAR))
    for j, (x, y, q) in enumerate(rnd(i + 90).random((190, 3))):
        sz = int((34 + 80 * q) * U)
        sp = petal(PINK_D[j % 3], sz, int(t * 12 + j) % 24)
        X = (edge + (x - .5) * .34) * W + (y - .5) * -.22 * W; Y = y * H * 1.1 - .05 * H + math.sin(t * 7 + j) * 20 * U
        old.paste(sp, (int(X - sz / 2), int(Y - sz / 2)), sp)
    return old

# ================= visualizer ribbons =================
def ribbons(f, t):
    """three light ribbons, one per friend, woven over the lower third"""
    w, h = W // 2, int(H * .2) // 2
    seg = AUDIO[int(t * SR):int(t * SR) + 1400]
    if len(seg) < 1400: seg = np.zeros(1400)
    seg = np.convolve(seg, np.hanning(25) / np.hanning(25).sum(), 'same')
    together = ramp(t, 60, 66) - .6 * ramp(t, 132, 138) + .6 * ramp(t, 160, 164)
    env = ENV[min(int(t * FPS), len(ENV) - 1)]
    x = np.linspace(0, w, 130); u = x / w
    y0 = int(H * (.645 if t < 215 else .63))
    for c in range(3):
        m = Image.new('L', (w, h)); d = ImageDraw.Draw(m)
        y = h / 2 + (c - 1) * h * .16 * (1 - together) + np.sin(u * 8 + t * (1.4 + .3 * c) + c * 2.1) * h * .08 \
            + seg[(u * 500).astype(int) + c * 200] * h * .30 * np.sin(u * math.pi)
        d.line(list(zip(x.tolist(), y.tolist())), fill=255, width=max(2, int((1.5 + 1.5 * env) * U)), joint='curve')
        g = m.filter(ImageFilter.GaussianBlur(6 * U))
        a = ImageChops.add(m.point([int(i * .65) for i in range(256)]), g.point([min(255, int(i * 1.3)) for i in range(256)]))
        f.paste(RGB[c], (0, y0), a.resize((W, h * 2), Image.BILINEAR))

# ================= type =================
@lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype(os.path.join(HERE, 'fonts', 'NotoSansJP.ttf'), size); f.set_variation_by_axes([weight]); return f

@lru_cache(3000)
def glyph(ch, size, weight=800):
    f = font(size, weight); pad = max(10, size // 4); adv = f.getlength(ch)
    w = int(math.ceil(adv)) + 2 * pad; h = int(size * 1.45) + 2 * pad
    m = Image.new('L', (w, h)); ImageDraw.Draw(m).text((pad, pad), ch, font=f, fill=255)
    edge = Image.new('L', (w, h)); ImageDraw.Draw(edge).text((pad, pad), ch, font=f, fill=255, stroke_width=max(2, size // 17), stroke_fill=255)
    soft = edge.filter(ImageFilter.GaussianBlur(max(3, size // 9))).point([min(255, int(i * 1.3)) for i in range(256)])
    return m, edge, soft, pad, adv

def fade(mask, a): return mask if a >= .995 else mask.point([int(i * clamp(a)) for i in range(256)])
def ink(f, mask, x, y, col, a=1.):
    if a > .01: f.paste(col, (int(x), int(y)), fade(mask, a))

def style(t):
    if t < 23: return 92, 700, .40, 'rise'
    if t < 59.9: return 88, 700, .33, 'rise'
    if t < 89: return 100, 900, .36, 'bloom'
    if t < 115.8: return 82, 900, .36, 'bounce'
    if t < 165.8: return 88, 700, .31, 'rise'
    if t < 200: return 96, 900, .35, 'bloom'
    if t < 202.3: return 170, 700, .34, 'rise'
    return 140, 900, .34, 'bounce'

def rows_of(line, size, weight, maxw):
    fnt = font(size, weight); ascii_line = line['text'].isascii(); rows = [[]]; used = 0
    for wi, w in enumerate(line['words']):
        text = w['t'] + (' ' if ascii_line else '')
        grp = [(ch, w['c'][j] if j < len(w['c']) else w['e'], wi) for j, ch in enumerate(text)]
        gw = sum(fnt.getlength(c[0]) for c in grp)
        if rows[-1] and used + gw > maxw: rows.append([]); used = 0
        for c in grp:
            if rows[-1] and used + fnt.getlength(c[0]) > maxw: rows.append([]); used = 0
            rows[-1].append(c); used += fnt.getlength(c[0])
    return rows

def draw_line(f, t, li):
    line = LINES[li]; start = line['words'][0]['s']
    nxt = LINES[li + 1]['words'][0]['s'] if li + 1 < len(LINES) else DUR
    end = min(nxt - .06, line['end'] + .2, line['words'][-1]['c'][-1] + 3.2)
    if t < start - .2 or t > end: return
    base, wt, yp, anim = style(line['lrc'])
    size = int(base * U); rows = rows_of(line, size, wt, W * .86)
    if len(rows) > 2: size = int(size * .82); rows = rows_of(line, size, wt, W * .86)
    fnt = font(size, wt); lh = size * 1.3; out = ramp(t, end - .2, end)
    y0 = H * yp - lh * len(rows) / 2
    idx = 0
    draw_subs(f, t, li, y0 + len(rows) * lh + size * .42, ramp(t, start - .18, start + .12) * (1 - out))
    for r, row in enumerate(rows):
        total = sum(fnt.getlength(c[0]) for c in row); x = W / 2 - total / 2; x_start = x; done = x
        for ch, tc, wi in row:
            m, edge, soft, pad, adv = glyph(ch, size, wt); idx += 1
            enter = clamp((t - start + .2 - idx * .006) / .26); age = t - tc
            word = line['words'][wi]['t']
            col = (255, 255, 255); accent = RGB[wi % 3]
            for key, kc in (('赤い', (255, 110, 92)), ('青い', (120, 196, 255)), ('緑', (132, 255, 160))):
                if key in word and ch in key + ('が' if key == '緑' else ''): col = kc
            dx = dy = 0.; rot = 0.; scale = 1.
            if anim == 'rise':
                dy = (1 - back(enter)) * 46 * U
                if age >= 0: dy -= math.sin(clamp(age / .4) * math.pi) * 14 * U; dy += math.sin(t * 2.4 + idx * .5) * 3 * U
            elif anim == 'bloom':
                dy = (1 - back(enter)) * -40 * U
                if age >= 0: scale = 1 + .34 * math.sin(clamp(age / .34) * math.pi); dy -= math.sin(clamp(age / .34) * math.pi) * 18 * U
                dy += math.sin(t * math.pi / BEAT + idx * .7) * 3 * U
            else:
                dy = -(1 - back(enter)) * 120 * U; rot = (1 - enter) * (25 if idx % 2 else -25)
                if age >= 0:
                    j = math.sin(clamp(age / .3) * math.pi); dy -= j * 30 * U; rot = j * (11 if idx % 2 else -11); scale = 1 + .18 * j
            if 'ほどけて' in line['text']: dx += math.sin(idx * 2.4) * 50 * U * out; dy += math.cos(idx * 1.7) * 40 * U * out
            dy -= out * 36 * U
            al = enter * (1 - out)
            px, py = x - pad + dx, y0 + r * lh - pad + dy
            mm, ee = m, edge
            if (abs(scale - 1) > .02 or abs(rot) > 1) and al > .01:
                sz = (int(m.width * scale), int(m.height * scale))
                mm = m.resize(sz, Image.BILINEAR); ee = edge.resize(sz, Image.BILINEAR)
                if abs(rot) > 1: mm = mm.rotate(rot, resample=Image.BILINEAR); ee = ee.rotate(rot, resample=Image.BILINEAR)
                px -= (sz[0] - m.width) / 2; py -= (sz[1] - m.height) / 2
            ink(f, soft, x - pad + dx, y0 + r * lh - pad + dy, (10, 6, 28), al * .80)
            if age < 0:
                ink(f, ee, px, py, (24, 16, 48), al * .8); ink(f, mm, px, py, (176, 176, 204), al * .85)
            else:
                k = clamp(age / .3); done = x + adv
                if k < 1:
                    rad = (1 - k) ** 1.5 * size * .62
                    for c in range(3):
                        an = -math.pi / 2 + c * 2.094 + (1 - k) * 2.2
                        ink(f, mm, px + math.cos(an) * rad, py + math.sin(an) * rad, RGB[c], al)
                    glow(f, x + adv / 2, y0 + r * lh + size * .65, base * .9, accent, .55 * (1 - k) * al)
                ink(f, ee, px, py, mix(accent, (30, 20, 60), ramp(age, .15, .7)), al)
                ink(f, mm, px, py, col, al * clamp(age / .1 + .35))
                if anim == 'bloom' and age < .7 and ch.strip():                # sparks fly from each sung character
                    d = ImageDraw.Draw(f)
                    for s in range(4):
                        an = s * 1.7 + idx; dist = (30 + age * 150) * U
                        sx = x + adv / 2 + math.cos(an) * dist; sy = y0 + r * lh + size * .65 + math.sin(an) * dist * .8 + age * age * 90 * U
                        rr = 6 * U * (1 - age / .7)
                        d.polygon([(sx - rr * 2, sy), (sx, sy - rr * .5), (sx + rr * 2, sy), (sx, sy + rr * .5)], fill=RGB[s % 3])
                        d.polygon([(sx, sy - rr * 2), (sx + rr * .5, sy), (sx, sy + rr * 2), (sx - rr * .5, sy)], fill=RGB[s % 3])
            x += adv
        al = ramp(t, start - .1, start + .2) * (1 - out)                  # three-colour progress brush
        if al > .05 and done > x_start + 4:
            d = ImageDraw.Draw(f); by = y0 + r * lh + size * 1.5
            for c in range(3):
                pts = [(xx, by + c * 6 * U + math.sin(xx / (60 * U) - t * 5 + c * 2.1) * 4 * U) for xx in np.linspace(x_start, done, 40)]
                d.line(pts, fill=RGB[c], width=max(1, int(4 * U * al)))
            p = petal((255, 226, 236), int(38 * U * al) + 6, int(t * 10) % 24)
            f.paste(p, (int(done - p.width / 2), int(by - p.height / 3)), p)

def run(f, parts, size, weight, cy):
    """one centred subtitle row of (text, colour) pieces, shrunk to fit"""
    size = int(size); whole = ''.join(p[0] for p, *_ in [(p,) for p in parts])
    total = font(size, weight).getlength(whole)
    if total > W * .92: size = int(size * W * .92 / total); total = font(size, weight).getlength(whole)
    x = W / 2 - total / 2
    for text, col, al in parts:
        for ch in text:
            m, edge, soft, pad, adv = glyph(ch, size, weight)
            px, py = x - pad, cy - size * .72 - pad
            ink(f, soft, px, py, (10, 6, 28), al * .9); ink(f, edge, px, py, (28, 18, 56), al * .9); ink(f, m, px, py, col, al)
            x += adv

def draw_subs(f, t, li, top, al):
    sub = SUBS.get(str(li))
    if not sub or al <= .01: return
    words = LINES[li]['words']; parts = []
    for i, (r, w) in enumerate(zip(sub['r'], words)):
        nxt = words[i + 1]['s'] if i + 1 < len(words) else w['e']
        col = (188, 188, 216) if t < w['s'] else mix(RGB[i % 3], (255, 255, 255), .45) if t < nxt else (255, 255, 255)
        parts.append((r + (' ' if i + 1 < len(words) else ''), col, al))
    slide = (1 - back(ramp(t, words[0]['s'] - .2, words[0]['s'] + .2))) * 24 * U
    run(f, parts, 42 * U, 700, top + 26 * U + slide)
    run(f, [(sub['en'], (255, 232, 184), al)], 46 * U, 600, top + 92 * U + slide)

def text_c(f, s, size, weight, cx, cy, col=(255, 255, 255), a=1., split=0., rise=None):
    size = int(size); fnt = font(size, weight); x = cx - sum(fnt.getlength(c) for c in s) / 2
    for i, ch in enumerate(s):
        m, edge, soft, pad, adv = glyph(ch, size, weight)
        k = 1 if rise is None else clamp(rise * 1.6 - i * .6 / max(1, len(s) - 1))
        py = cy - size * .72 - pad + (1 - back(k)) * 60 * U; px = x - pad
        ink(f, soft, px, py, (10, 6, 28), a * k * .8)
        if split > .5:
            for c in range(3):
                an = -math.pi / 2 + c * 2.094 + split * .02
                ink(f, m, px + math.cos(an) * split, py + math.sin(an) * split, RGB[c], a)
        ink(f, edge, px, py, (34, 22, 66), a * k * clamp(1 - split / 40))
        ink(f, m, px, py, col, a * k * clamp(1 - split / 60))
        x += adv

def render(t):
    f = backdrop(t)
    cam = 1 + .010 * pulse(t) * (1 if 60 < t < 115 or 166 < t < 215 else 0)
    if cam > 1.002:                                              # gentle beat zoom on the scenery
        cw, ch = W / cam, H / cam
        f = f.resize((W, H), Image.BILINEAR, box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2))
    ribbons(f, t)
    if t < 6.9:
        a = 1 - ramp(t, 6.2, 6.85)
        text_c(f, '三原色', 230 * U, 900, W / 2, H * .34, a=a * ramp(t, .4, 1.4), split=(1 - ramp(t, .6, 3.6)) * 95 * U)
        text_c(f, 'YOASOBI', 62 * U, 700, W / 2, H * .53, a=a, rise=clamp((t - 2.6) / 1.2))
    for li in range(len(LINES)): draw_line(f, t, li)
    if 117 < t < 130.5:
        a = 1 - ramp(t, 129, 130.5)
        for i, ch in enumerate('RGB'):
            text_c(f, ch, (130 + 26 * pulse(t - i * .05)) * U, 900, W * (.38 + .12 * i), H * .46 + math.sin(t * 3 + i * 2) * 18 * U,
                   RGB[i], a, rise=clamp((t - 117 - i * BEAT) / .7))
    if t > 215.6:
        a = 1 - ramp(t, DUR - .8, DUR)
        for i, (s, sz, wt, y) in enumerate((('三原色', 150, 900, .24), ('YOASOBI ／ 作詞・作曲 Ayase', 44, 700, .39), ('原作小説「RGB」小御門優一郎', 38, 700, .46))):
            text_c(f, s, sz * U, wt, W / 2, H * y, a=a, rise=clamp((t - 215.8 - i * .5) / 1.3))
    k = ramp(t, 0, .8) * (1 - ramp(t, DUR - .5, DUR))
    if k < 1: f = f.point([int(i * k) for i in range(256)] * 3)
    return f

def thumbnail():
    f = sc_avenue(70.0)
    cx, cy, r = W * .5, H * .39, H * .235
    yy, xx = np.mgrid[0:H, 0:W]; add = np.zeros((H, W, 3))
    for c in range(3):
        a = -math.pi / 2 + c * 2.094
        d = np.hypot(xx - cx - math.cos(a) * r * .6, yy - cy - math.sin(a) * r * .6)
        add += np.clip(r - d, 0, 1.5)[..., None] / 1.5 * np.array(RGB[c]) * .8
    base = np.asarray(f, float) * .62
    f = Image.fromarray((255 - (255 - base) * (255 - np.clip(add, 0, 255)) / 255).astype(np.uint8))
    text_c(f, '三原色', H * .27, 900, W / 2, H * .40)
    text_c(f, 'YOASOBI', H * .085, 900, W / 2, H * .66)
    text_c(f, 'LYRIC VIDEO ・「RGB」', H * .045, 700, W / 2, H * .76)
    f.save(os.path.join(HERE, 'thumbnail.png')); print('saved thumbnail.png')

if __name__ == '__main__':
    if A.thumb: thumbnail(); sys.exit()
    if A.preview:
        for s in A.preview.split(','):
            render(float(s)).save(os.path.join(HERE, f'preview_{float(s):.1f}.png'))
        sys.exit()
    a, b = map(float, A.clip.split(',')) if A.clip else (0, DUR)
    first, last = int(round(a * FPS)), int(math.ceil(min(b, DUR) * FPS))
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-ss', str(a), '-i', SONG, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'veryfast',
           '-crf', '23', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k', '-t', str((last - first) / FPS), '-movflags', '+faststart', A.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE); t0 = time.time()
    for i in range(first, last):
        p.stdin.write(render(i / FPS).tobytes())
        if (i - first) % FPS == 0:
            done = i - first + 1; left = (time.time() - t0) / done * (last - first - done)
            print(f'\r{done}/{last - first} frames, about {left / 60:.1f} min left   ', end='', flush=True)
    p.stdin.close(); p.wait(); print('\nsaved', A.out)

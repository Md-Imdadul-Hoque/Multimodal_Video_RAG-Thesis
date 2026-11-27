r"""Draw the pictures of docs/PERCEPTUAL_HASHING.md into docs/images/phash/.

Every picture is made here. The slides and the landscape are drawn by this
script, so the guide shows no frame of any corpus video and can be published
with the code. The hash is the system's own, compute_phash in
processors/frame_extractor.py, loaded from that file directly so that the
package's OCR and app imports stay out of it. Every bit shown is therefore a
bit the pipeline would compute.

The last figure reads only the hashes stored in frame_metadata.json of the
105 corpus videos (demo_data, skipping folders that start with an
underscore, as the thesis analysis does). It opens no image and no video.

Every number the guide quotes is printed and saved to
docs/images/phash/numbers.json. Run from the project folder:

    venv/Scripts/python.exe docs/make_phash_figures.py
"""
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "frame_extractor", ROOT / "processors" / "frame_extractor.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
X = _module.ImprovedFrameExtractor

OUT = ROOT / "docs" / "images" / "phash"
OUT.mkdir(parents=True, exist_ok=True)
NUMBERS = {}

# ── Colours: the reference palette of the chart guidance ─────────────
INK, INK2, MUTED = "#1f2328", "#52514e", "#898781"
GRID, AXIS, SURFACE, PALE = "#e1e0d9", "#c3c2b7", "#ffffff", "#f0efec"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
BLUE_MID = "#86b6ef"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f6f9fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.monospace": ["Consolas", "DejaVu Sans Mono"],
    "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", OUT / name)


# ── The scenes ────────────────────────────────────────────────────────
W, H = 960, 540
BG = "#fafaf7"
BG_BGR = (247, 250, 250)
TITLE_BAR = "#1f3a68"
SHAPES = ["#eb6834", "#1baf7a", "#6250d6"]
SKIN, SKIN_EDGE = "#d9a066", "#b9824f"


def font(name, size):
    try:
        return ImageFont.truetype(os.path.join("C:/Windows/Fonts", name), size)
    except OSError:
        return ImageFont.load_default()


def bgr(pil):
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_hand(d, hx, hy):
    """A forearm from the lower right corner and a pointing hand."""
    d.line([(W + 40, H + 60), (hx + 40, hy + 30)], fill=SKIN_EDGE, width=96)
    d.line([(W + 40, H + 60), (hx + 40, hy + 30)], fill=SKIN, width=84)
    d.ellipse([hx - 10, hy - 30, hx + 100, hy + 70], fill=SKIN, outline=SKIN_EDGE, width=4)
    d.line([(hx + 10, hy), (hx - 70, hy - 50)], fill=SKIN, width=26)
    d.ellipse([hx - 84, hy - 64, hx - 56, hy - 36], fill=SKIN)


def slide(title, bullets, chart="bars", hand=None, page="12"):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 96], fill=TITLE_BAR)
    d.text((40, 22), title, font=font("segoeuib.ttf", 44), fill="white")
    body = font("segoeui.ttf", 30)
    y = 140
    for line in bullets:
        d.ellipse([46, y + 15, 58, y + 27], fill=TITLE_BAR)
        d.text((74, y), line, font=body, fill="#2b2b2b")
        y += 64
    if chart == "bars":
        for i, (h, c) in enumerate(zip((210, 140, 250), SHAPES)):
            x = 660 + i * 85
            d.rectangle([x, 440 - h, x + 60, 440], fill=c)
        d.line([640, 440, 920, 440], fill="#9a9a9a", width=3)
    else:
        for r in range(3):
            for c in range(3):
                x, y0 = 660 + c * 82, 170 + r * 82
                d.rectangle([x, y0, x + 64, y0 + 64], fill=SHAPES[(r + c) % 3])
    d.line([40, 500, 920, 500], fill="#d4d4d0", width=2)
    small = font("segoeui.ttf", 18)
    d.text((40, 508), "Lecture 4  ·  Video retrieval", font=small, fill="#7a7a7a")
    d.text((890, 508), page, font=small, fill="#7a7a7a")
    if hand:
        draw_hand(d, *hand)
    return bgr(img)


def landscape():
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    top, bottom = np.array([127, 183, 236]), np.array([223, 240, 255])
    for y in range(H):
        t = y / (H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(v) for v in top * (1 - t) + bottom * t))
    d.ellipse([725, 55, 835, 165], fill="#ffd166")
    d.polygon([(0, 360), (170, 210), (340, 320), (520, 170), (720, 330), (960, 230),
               (960, 540), (0, 540)], fill="#5b8c5a")
    d.polygon([(0, 440), (300, 370), (620, 430), (960, 380), (960, 540), (0, 540)],
              fill="#3f6e3a")
    d.rectangle([300, 330, 420, 420], fill="#b5651d")
    d.polygon([(290, 335), (360, 280), (430, 335)], fill="#7a3e12")
    d.rectangle([348, 370, 372, 420], fill="#5a2d0c")
    return bgr(img)


TITLE_A = "Finding duplicate frames"
BULLETS_A = ["Shrink each frame to 32 x 32", "Keep only the coarse pattern",
             "Compare 64 bits, not pixels"]
A = slide(TITLE_A, BULLETS_A)
A_WORD = slide(TITLE_A, [BULLETS_A[0], "Keep only the coarse shape", BULLETS_A[2]])
A_BUILD = slide(TITLE_A, BULLETS_A + ["Count the bits that differ"])
A_HAND = slide(TITLE_A, BULLETS_A, hand=(600, 330))
A_HAND_2 = slide(TITLE_A, BULLETS_A, hand=(470, 250))
B = slide("Comparing two hashes", ["Line up the 64 bits", "Mark where they differ",
                                   "Small count, same picture"], chart="grid", page="13")
SCENE = landscape()


# ── The hashes ────────────────────────────────────────────────────────
def phash(img):
    return X.compute_phash(img)


def hexh(bits):
    return X.phash_to_hex(bits)


def dist(a, b):
    return X.hamming_distance(a, b)


def ahash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (8, 8),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g > g.mean()).flatten()


def dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g[:, 1:] > g[:, :-1]).flatten()


def colour(a, b):
    return float(X.histogram_difference(X.compact_histogram(a), X.compact_histogram(b)))


def sha(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def jpeg(img, quality):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def moved(img, dx=30):
    m = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_BGR)


def turned(img, degrees=5):
    m = cv2.getRotationMatrix2D((W / 2, H / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_BGR)


def grainy(img):
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 15, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


dy, dx = int(H * 0.05), int(W * 0.05)
CASES = [
    ("JPEG at quality 10", jpeg(A, 10)),
    ("Half the size", cv2.resize(A, (W // 2, H // 2), interpolation=cv2.INTER_AREA)),
    ("Brighter, less contrast", cv2.convertScaleAbs(A, alpha=0.75, beta=50)),
    ("Blurred", cv2.GaussianBlur(A, (0, 0), 3)),
    ("Grainy", grainy(A)),
    ("Edges cut off by 5 %", A[dy:H - dy, dx:W - dx].copy()),
    ("Moved 30 px to the right", moved(A)),
    ("Turned by 5 degrees", turned(A)),
    ("Mirrored", cv2.flip(A, 1)),
    ("One word changed", A_WORD),
    ("One bullet added", A_BUILD),
    ("A hand in front", A_HAND),
]

H_A = phash(A)
rows = []
for label, img in CASES:
    rows.append({"case": label, "phash": dist(phash(img), H_A),
                 "ahash": dist(ahash(img), ahash(A)), "dhash": dist(dhash(img), dhash(A)),
                 "colour": round(colour(img, A), 4)})
NUMBERS["robustness"] = rows
NUMBERS["slide_hash"] = hexh(H_A)
NUMBERS["ones_in_slide_hash"] = int(H_A.sum())
for r in rows:
    print(f"  {r['case']:<28} pHash {r['phash']:>2}  aHash {r['ahash']:>2}  "
          f"dHash {r['dhash']:>2}  colour {r['colour']:.3f}")


# ── Figure 1. A cryptographic hash against a perceptual hash ───────────
def fig_crypto():
    one_px = A.copy()
    one_px[270, 480] = np.clip(one_px[270, 480].astype(int) + 1, 0, 255)
    items = [("The slide", A), ("One pixel made one step brighter", one_px),
             ("Saved as JPEG, quality 30", jpeg(A, 30))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    rec = []
    for ax, (title, img) in zip(axes, items):
        ax.imshow(rgb(img))
        ax.set_axis_off()
        ax.set_title(title, fontsize=12, pad=6)
        s, p = sha(img), hexh(phash(img))
        d = dist(phash(img), H_A)
        rec.append({"image": title, "sha256": s, "phash": p, "phash_distance": d})
        ax.text(0.5, -0.07, f"SHA-256   {s[:20]}…", transform=ax.transAxes, ha="center",
                va="top", fontsize=10.5, family="monospace")
        ax.text(0.5, -0.19, f"pHash     {p}", transform=ax.transAxes, ha="center",
                va="top", fontsize=10.5, family="monospace")
        ax.text(0.5, -0.32, "the original" if img is A else f"pHash differs in {d} of 64 bits",
                transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=INK2)
    NUMBERS["crypto"] = rec
    save(fig, "fig01_crypto_vs_perceptual.png")


# ── The six steps on the slide ────────────────────────────────────────
GREY = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY)
SMALL = cv2.resize(GREY, (32, 32), interpolation=cv2.INTER_AREA)
DCT = cv2.dct(np.float32(SMALL))
LOW = DCT[:8, :8]
MED = float(np.median(LOW))
BITS = LOW > MED
assert hexh(BITS.flatten()) == hexh(H_A), "the steps must give the system's hash"
NUMBERS["median"] = round(MED, 2)
NUMBERS["dc"] = round(float(LOW[0, 0]), 1)
NUMBERS["mean_brightness_32"] = round(float(SMALL.mean()), 2)


def draw_bits(ax, bits, on=INK, off=SURFACE, edge=GRID, mark=None):
    bits = np.asarray(bits).reshape(8, 8)
    for r in range(8):
        for c in range(8):
            face = on if bits[r, c] else off
            if mark is not None:
                face = RED if mark[r, c] else PALE
            ax.add_patch(Rectangle((c, 7 - r), 0.94, 0.94, facecolor=face,
                                   edgecolor=edge, linewidth=0.8))
    ax.set_xlim(-0.1, 8)
    ax.set_ylim(-0.1, 8)
    ax.set_aspect("equal")
    ax.set_axis_off()


def fig_overview():
    fig = plt.figure(figsize=(16, 2.7))
    gs = GridSpec(1, 11, figure=fig, width_ratios=[1.75, .22, 1.75, .22, 1, .22, 1, .22, 1, .22, 1],
                  wspace=0.05, top=0.84, bottom=0.17)
    panels = [gs[0, i] for i in range(0, 11, 2)]
    titles = ["1  The frame", "2  Grey", "3  Shrunk to 32 x 32", "4  DCT, 1,024 numbers",
              "5  The lowest 8 x 8", "6  Above the median = 1"]
    ax = fig.add_subplot(panels[0]); ax.imshow(rgb(A))
    ax2 = fig.add_subplot(panels[1]); ax2.imshow(GREY, cmap="gray", vmin=0, vmax=255)
    ax3 = fig.add_subplot(panels[2]); ax3.imshow(SMALL, cmap="gray", vmin=0, vmax=255,
                                                 interpolation="nearest")
    ax4 = fig.add_subplot(panels[3])
    ax4.imshow(np.log10(np.abs(DCT) + 1), cmap=SEQ, interpolation="nearest")
    ax4.add_patch(Rectangle((-0.5, -0.5), 8, 8, fill=False, edgecolor=ORANGE, linewidth=2.2))
    ax5 = fig.add_subplot(panels[4])
    ax5.imshow(np.log10(np.abs(LOW) + 1), cmap=SEQ, interpolation="nearest")
    ax6 = fig.add_subplot(panels[5]); draw_bits(ax6, BITS)
    for a, t in zip([ax, ax2, ax3, ax4, ax5, ax6], titles):
        a.set_title(t, fontsize=12, pad=7)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color(GRID)
    for i in range(1, 11, 2):
        arrow = fig.add_subplot(gs[0, i])
        arrow.set_axis_off()
        arrow.text(0.5, 0.5, "→", ha="center", va="center", fontsize=22, color=MUTED)
    fig.text(0.5, 0.08, f"pHash  =  {hexh(H_A)}", ha="center", va="top", fontsize=15,
             family="monospace")
    save(fig, "fig02_steps_overview.png")


def fig_grey_small():
    fig = plt.figure(figsize=(11, 3.7))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.78, 1], wspace=0.12)
    a = fig.add_subplot(gs[0, 0]); a.imshow(GREY, cmap="gray", vmin=0, vmax=255)
    a.set_title("Step 1. Grey, still 960 x 540 pixels", fontsize=12, pad=7)
    b = fig.add_subplot(gs[0, 1]); b.imshow(SMALL, cmap="gray", vmin=0, vmax=255,
                                            interpolation="nearest")
    b.set_title("Step 2. 32 x 32 = 1,024 pixels, squashed square", fontsize=12, pad=7)
    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    save(fig, "fig03_grey_and_32x32.png")


def fig_basis():
    fig, axes = plt.subplots(8, 8, figsize=(7.4, 7.4))
    for u in range(8):
        for v in range(8):
            impulse = np.zeros((32, 32), np.float32)
            impulse[u, v] = 1
            pattern = cv2.idct(impulse)
            pattern = pattern / np.abs(pattern).max()
            ax = axes[u, v]
            ax.imshow(pattern, cmap="gray", vmin=-1, vmax=1, interpolation="bicubic")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(ORANGE if (u, v) == (0, 0) else GRID)
                s.set_linewidth(2.2 if (u, v) == (0, 0) else 0.8)
            if u == 0:
                ax.set_title(str(v), fontsize=10, color=INK2, pad=3)
            if v == 0:
                ax.set_ylabel(str(u), fontsize=10, color=INK2, rotation=0, labelpad=10, va="center")
    fig.text(0.5, 0.955, "left to right: how often the pattern changes across  →",
             ha="center", fontsize=11, color=INK2)
    fig.text(0.035, 0.47, "top to bottom: how often it changes downwards  →",
             rotation=-90, ha="center", va="center", fontsize=11, color=INK2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.02, wspace=0.08, hspace=0.08)
    save(fig, "fig04_dct_patterns.png")


def fig_dct():
    fig = plt.figure(figsize=(13, 5.8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.08], wspace=0.18)
    a = fig.add_subplot(gs[0, 0])
    a.imshow(np.log10(np.abs(DCT) + 1), cmap=SEQ, interpolation="nearest")
    a.add_patch(Rectangle((-0.5, -0.5), 8, 8, fill=False, edgecolor=ORANGE, linewidth=2.5))
    a.set_title("All 1,024 amounts. Darker = bigger, square = the 64 kept", fontsize=12, pad=8)
    a.set_xticks([0, 8, 16, 24, 31]); a.set_yticks([0, 8, 16, 24, 31])
    a.set_xlabel("how often the pattern changes across", fontsize=10.5)
    a.set_ylabel("how often it changes downwards", fontsize=10.5)
    for s in a.spines.values():
        s.set_color(GRID)
    b = fig.add_subplot(gs[0, 1])
    for r in range(8):
        for c in range(8):
            above = LOW[r, c] > MED
            b.add_patch(Rectangle((c, 7 - r), 0.96, 0.96, facecolor=BLUE_MID if above else PALE,
                                  edgecolor=SURFACE, linewidth=1.5))
            b.text(c + 0.48, 7 - r + 0.48, f"{LOW[r, c]:.0f}", ha="center", va="center",
                   fontsize=9.6, color=INK)
    b.set_xlim(0, 8); b.set_ylim(0, 8); b.set_aspect("equal"); b.set_axis_off()
    b.set_title(f"The 64 kept amounts. Their median is {MED:.1f}", fontsize=12, pad=8)
    b.add_patch(Rectangle((0.0, -0.62), 0.32, 0.32, facecolor=BLUE_MID, clip_on=False))
    b.text(0.42, -0.46, "above the median, becomes 1", va="center", fontsize=10.5)
    b.add_patch(Rectangle((4.3, -0.62), 0.32, 0.32, facecolor=PALE, clip_on=False))
    b.text(4.72, -0.46, "not above, becomes 0", va="center", fontsize=10.5)
    save(fig, "fig05_dct_amounts.png")


def fig_bits():
    fig = plt.figure(figsize=(10.5, 4.6))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.25], wspace=0.08)
    a = fig.add_subplot(gs[0, 0]); draw_bits(a, BITS)
    a.set_title("64 bits, dark = 1", fontsize=12, pad=6)
    b = fig.add_subplot(gs[0, 1]); b.set_axis_off()
    hx = hexh(H_A)
    for r in range(8):
        bits = "".join("1" if x else "0" for x in BITS[r])
        b.text(0.02, 0.93 - r * 0.118, f"row {r}   {bits[:4]} {bits[4:]}   →   {hx[2 * r:2 * r + 2]}",
               fontsize=13, family="monospace", va="center", transform=b.transAxes)
    fig.text(0.5, -0.03, f"Read row by row:  {hx}", ha="center", fontsize=15, family="monospace")
    save(fig, "fig06_bits_to_hex.png")


def fig_sees():
    keep = np.zeros((32, 32), np.float32)
    keep[:8, :8] = LOW
    rebuilt = np.clip(cv2.idct(keep), 0, 255)
    fig = plt.figure(figsize=(14, 3.9))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.78], wspace=0.1)
    panels = [(SMALL, "The 32 x 32 picture", "nearest"),
              (rebuilt, "Rebuilt from the 64 kept amounts", "nearest"),
              (cv2.resize(rebuilt, (480, 270), interpolation=cv2.INTER_CUBIC),
               "The same, stretched back to the frame's shape", "bilinear")]
    for i, (img, title, interp) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation=interp)
        ax.set_title(title, fontsize=12, pad=7)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    save(fig, "fig07_what_the_hash_keeps.png")


def fig_xor():
    pairs = [("One bullet added", A_BUILD), ("A hand in front", A_HAND)]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.4))
    rec = {}
    for row, (label, img) in enumerate(pairs):
        h = phash(img)
        diff = (H_A != h).reshape(8, 8)
        rec[label] = int(diff.sum())
        draw_bits(axes[row, 0], H_A)
        draw_bits(axes[row, 1], h)
        draw_bits(axes[row, 2], diff, mark=diff)
        axes[row, 0].set_title("The slide", fontsize=12, pad=6)
        axes[row, 1].set_title(label, fontsize=12, pad=6)
        axes[row, 2].set_title(f"Different bits: {int(diff.sum())} of 64", fontsize=12, pad=6)
    NUMBERS["xor"] = rec
    fig.subplots_adjust(hspace=0.25, wspace=0.12)
    save(fig, "fig08_hamming_distance.png")


def fig_robustness():
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.4))
    for ax, (label, img), r in zip(axes.flat, CASES, rows):
        ax.imshow(rgb(img))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(label, fontsize=12, pad=6)
        same = r["phash"] <= 4
        ax.add_patch(Rectangle((0.0, -0.135), 0.045, 0.075, transform=ax.transAxes,
                               facecolor=BLUE if same else ORANGE, clip_on=False))
        ax.text(0.065, -0.1, f"pHash: {r['phash']} bits, "
                + ("the same picture" if same else "a new picture"),
                transform=ax.transAxes, va="center", fontsize=11)
        ax.text(0.065, -0.22, f"aHash {r['ahash']}   dHash {r['dhash']}",
                transform=ax.transAxes, va="center", fontsize=10, color=INK2)
    fig.subplots_adjust(hspace=0.55, wspace=0.08)
    save(fig, "fig09_what_survives.png")


def fig_motion():
    items = [("The slide", A, None), ("Same slide, a hand in front", A_HAND, "same"),
             ("A different slide, same colours", B, "changed"),
             ("A different scene", SCENE, "none on screen")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    rec = []
    for ax, (title, img, text) in zip(axes, items):
        ax.imshow(rgb(img))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(title, fontsize=12, pad=6)
        if text is None:
            ax.text(0.5, -0.09, "the reference", transform=ax.transAxes, ha="center",
                    va="top", fontsize=11, color=INK2)
            continue
        d, c = dist(phash(img), H_A), colour(img, A)
        rec.append({"case": title, "phash": d, "colour": round(c, 4), "text": text,
                    "ahash": dist(ahash(img), ahash(A)), "dhash": dist(dhash(img), dhash(A))})
        ax.text(0.5, -0.07, f"hash: {d} of 64 bits differ", transform=ax.transAxes,
                ha="center", va="top", fontsize=11)
        ax.text(0.5, -0.2, f"colour correlation: {c:.3f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=11)
        ax.text(0.5, -0.33, f"text: {text}", transform=ax.transAxes, ha="center",
                va="top", fontsize=11)
    rec.append({"case": "Same slide, hand at a second place", "phash": dist(phash(A_HAND_2), H_A),
                "colour": round(colour(A_HAND_2, A), 4), "text": "same",
                "ahash": dist(ahash(A_HAND_2), ahash(A)), "dhash": dist(dhash(A_HAND_2), dhash(A))})
    NUMBERS["motion"] = rec
    save(fig, "fig10_motion_or_new_slide.png")


# ── Figure 11. Distances in the real corpus ───────────────────────────
def corpus():
    folders = sorted(os.path.dirname(p) for p in glob.glob(
        str(ROOT / "demo_data" / "*" / "*" / "demo_metadata.json"))
        if "/_" not in p.replace("\\", "/"))
    nearest, all_hashes, owner, ones = [], [], [], []
    for k, folder in enumerate(folders):
        with open(os.path.join(folder, "frame_metadata.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        hashes = np.array([int(m["phash"], 16) for m in meta if m.get("phash")], dtype=np.uint64)
        ones.extend(np.bitwise_count(hashes).tolist())
        for i in range(1, len(hashes)):
            nearest.append(int(np.bitwise_count(hashes[:i] ^ hashes[i]).min()))
        all_hashes.extend(hashes.tolist())
        owner.extend([k] * len(hashes))
    all_hashes = np.array(all_hashes, dtype=np.uint64)
    owner = np.array(owner)
    rng = np.random.default_rng(20261105)
    i = rng.integers(0, len(all_hashes), 400_000)
    j = rng.integers(0, len(all_hashes), 400_000)
    keep = owner[i] != owner[j]
    i, j = i[keep][:200_000], j[keep][:200_000]
    random_pairs = np.bitwise_count(all_hashes[i] ^ all_hashes[j]).astype(int)
    nearest = np.array(nearest)
    ones = np.array(ones)

    def share(a, lo, hi):
        return round(100 * float(((a >= lo) & (a <= hi)).mean()), 1)

    stats = {
        "videos": len(folders), "frames": int(len(all_hashes)),
        "hashes_with_32_ones_pct": round(100 * float((ones == 32).mean()), 2),
        "nearest": {"n": int(len(nearest)), "median": float(np.median(nearest)),
                    "odd_pct": round(100 * float((nearest % 2 == 1).mean()), 3),
                    "0-4": share(nearest, 0, 4), "5-10": share(nearest, 5, 10),
                    "11-28": share(nearest, 11, 28), "29-64": share(nearest, 29, 64),
                    "count_0-4": int((nearest <= 4).sum())},
        "random": {"n": int(len(random_pairs)), "median": float(np.median(random_pairs)),
                   "mean": round(float(random_pairs.mean()), 2),
                   "odd_pct": round(100 * float((random_pairs % 2 == 1).mean()), 3),
                   "0-4": share(random_pairs, 0, 4), "5-10": share(random_pairs, 5, 10),
                   "11-28": share(random_pairs, 11, 28), "29-64": share(random_pairs, 29, 64),
                   "min": int(random_pairs.min()), "count_0-4": int((random_pairs <= 4).sum()),
                   "count_0-10": int((random_pairs <= 10).sum())},
    }
    # How long one candidate takes against every kept frame of the largest
    # video, with the system's own nearest_hash.
    import timeit
    largest = max(folders, key=lambda f: len(json.load(open(os.path.join(f, "frame_metadata.json"),
                                                            encoding="utf-8"))))
    with open(os.path.join(largest, "frame_metadata.json"), encoding="utf-8") as fh:
        saved = [X.hex_to_phash(m["phash"]) for m in json.load(fh) if m.get("phash")]
    probe = saved[len(saved) // 2]
    runs = 2000
    seconds = timeit.timeit(lambda: X.nearest_hash(probe, saved), number=runs) / runs
    stats["timing"] = {"stored_hashes": len(saved), "ms_per_candidate": round(1000 * seconds, 3)}
    NUMBERS["corpus"] = stats
    print("corpus:", json.dumps(stats))

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True)
    data = [(nearest, BLUE, "Each kept frame and the closest earlier kept frame of its video "
                            f"({len(nearest):,} pairs)"),
            (random_pairs, ORANGE, "Two frames from two different videos "
                                   f"({len(random_pairs):,} random pairs)")]
    for k, (ax, (values, col, title)) in enumerate(zip(axes, data)):
        counts = np.bincount(values, minlength=65)[:65]
        pct = 100 * counts / counts.sum()
        x = np.arange(65)
        ax.bar(x[pct > 0], pct[pct > 0], width=1.5, color=col, linewidth=0)
        # The top panel's title sits higher, above the labels of the lines.
        ax.set_title(title, fontsize=12, loc="left", pad=26 if k == 0 else 8)
        ax.set_ylabel("share of pairs (%)", fontsize=10.5)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for edge in (5, 11, 29):
            ax.axvline(edge, color=MUTED, linewidth=1)
    top = axes[0].get_ylim()[1]
    for edge, label in ((5, "4"), (11, "10"), (29, "28")):
        axes[0].text(edge, top * 1.01, label, ha="center", va="bottom", fontsize=10.5,
                     color=INK2, clip_on=False)
    axes[0].text(38, top * 0.92, "The lines follow 4, 10 and 28 bits.\n"
                 "4 or less: merged into the earlier frame\n"
                 "10 or less: never shown side by side\n"
                 "28: the gray zone ends, where the text decides",
                 va="top", fontsize=10.5, color=INK2, linespacing=1.5)
    axes[1].set_xlabel("Hamming distance: bits that differ, of 64", fontsize=10.5)
    axes[1].set_xticks(range(0, 65, 4))
    fig.subplots_adjust(hspace=0.32)
    save(fig, "fig11_distances_in_the_corpus.png")


if __name__ == "__main__":
    fig_crypto()
    fig_overview()
    fig_grey_small()
    fig_basis()
    fig_dct()
    fig_bits()
    fig_sees()
    fig_xor()
    fig_robustness()
    fig_motion()
    corpus()
    with open(OUT / "numbers.json", "w", encoding="utf-8") as fh:
        json.dump(NUMBERS, fh, indent=2)
    print("wrote", OUT / "numbers.json")

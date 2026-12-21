"""Turn a photo or video into ASCII characters that fly in and form the picture.

    pip install numpy opencv-python pillow pygame
    python ascii_reveal.py photo.jpg                       # live window
    python ascii_reveal.py clip.mp4                        # plays as live ASCII
    python ascii_reveal.py photo.jpg --crop 0.37,0.02,0.6,0.56
    python ascii_reveal.py photo.jpg --out reveal.mp4      # save a video

Live window keys: SPACE replays the scatter, ESC quits.
"""
import argparse
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

FPS = 30
INK = np.array([240, 232, 214], np.float32)  # warm off-white
PAPER = np.array([10, 10, 13], np.float32)
CHARS = " .,:;-=+*co?xaeoXO0%$#&8B@M"
FONTS = ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "Menlo.ttc", "LiberationMono-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"]
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def load_frames(path):
    if path.lower().endswith(IMAGE_TYPES):
        rgb = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return [np.array(rgb)]
    cap, frames = cv2.VideoCapture(path), []
    while len(frames) < FPS * 20:  # keep memory bounded
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not frames:
        sys.exit(f"Could not read any frames from {path!r}")
    return frames


def crop(img, box):
    h, w = img.shape[:2]
    x, y, cw, ch = box
    return img[int(y * h):int((y + ch) * h), int(x * w):int((x + cw) * w)]


def subject_mask(rgb):
    """Soft mask of the person, so the background can be dimmed."""
    h, w = rgb.shape[:2]
    s = 400 / max(h, w)
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    cv2.ellipse(mask, (sw // 2, int(sh * .45)), (int(sw * .34), int(sh * .42)), 0, 0, 360, cv2.GC_PR_FGD, -1)
    mask[int(sh * .88):, int(sw * .2):] = cv2.GC_PR_FGD
    cv2.ellipse(mask, (sw // 2, int(sh * .42)), (int(sw * .3), int(sh * .37)), 0, 0, 360, cv2.GC_FGD, -1)
    mask[:int(sh * .3), :int(sw * .08)] = cv2.GC_BGD
    mask[:int(sh * .3), int(sw * .95):] = cv2.GC_BGD
    # Chest and shoulders fill the bottom of a portrait: pin them so clothing is never faded.
    chest = np.array([(.3, .72), (.7, .72), (.88, 1), (.12, 1)]) * (sw, sh)
    cv2.fillPoly(mask, [chest.astype(np.int32)], cv2.GC_FGD)
    cv2.setRNGSeed(1)  # same photo, same mask, every run
    cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fg = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 3)
    return cv2.resize(fg, (w, h))


def remove_green_glare(rgb):
    """Paint out bright green screen reflections on glasses."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    mask = ((g > r + 25) & (g > b + 15) & (g > 90)).astype(np.uint8)
    k = max(3, max(rgb.shape) // 130)
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    return cv2.inpaint(rgb, mask, k, cv2.INPAINT_TELEA)


def glyph_atlas(cell_w, cell_h):
    """Glyph bitmaps ordered from least to most ink."""
    font = None
    for name in FONTS:
        try:
            font = ImageFont.truetype(name, int(cell_h * 1.2))
            break
        except OSError:
            pass
    font = font or ImageFont.load_default()
    glyphs = []
    for c in dict.fromkeys(CHARS):
        im = Image.new("L", (cell_w, cell_h))
        ImageDraw.Draw(im).text((cell_w / 2, cell_h / 2), c, fill=255, font=font, anchor="mm")
        glyphs.append(np.array(im, np.float32) / 255)
    glyphs.sort(key=lambda g: g.sum())
    return np.stack(glyphs)


def tone_grids(frames, cols, rows, dim_background, contrast):
    clahe = cv2.createCLAHE(contrast, (4, 4))
    keep = subject_mask(frames[0]) if dim_background else None
    grids = []
    for f in frames:
        g = clahe.apply(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)).astype(np.float32)
        g += .7 * (g - cv2.GaussianBlur(g, (0, 0), max(f.shape) / 150))  # crisp edges
        if keep is not None:
            g *= .12 + .88 * keep
        grids.append(cv2.resize(g, (cols, rows), interpolation=cv2.INTER_AREA))
    grids = np.stack(grids)
    lo, hi = np.percentile(grids, (3, 98))  # one range for all frames: no flicker
    return np.clip((grids - lo) / max(hi - lo, 1e-5), 0, 1)


class Reveal:
    def __init__(self, frames, width, cell, dim_background, contrast=2.0, seed=7):
        self.cw, self.ch = cell, round(cell * 1.6)
        h, w = frames[0].shape[:2]
        self.cols = width // self.cw
        self.rows = int(self.cols * self.cw * h / w) // self.ch
        self.W, self.H = self.cols * self.cw // 2 * 2, self.rows * self.ch // 2 * 2
        self.atlas = glyph_atlas(self.cw, self.ch)
        self.tones = tone_grids(frames, self.cols, self.rows, dim_background, contrast)
        self.rng = np.random.default_rng(seed)
        r, c = np.mgrid[:self.rows, :self.cols]
        self.home = np.stack([c.ravel() * self.cw, r.ravel() * self.ch], 1).astype(np.float32)
        gy, gx = np.mgrid[:self.ch, :self.cw]
        self.gy, self.gx = gy.ravel(), gx.ravel()
        self.scatter()

    def scatter(self):
        n, rng = len(self.home), self.rng
        self.start = rng.normal((self.W / 2, self.H / 2), (self.W * .27, self.H * .25), (n, 2))
        self.delay = rng.uniform(0, .9, n)
        self.swirl = rng.normal(0, .9, n)
        self.phase = rng.uniform(0, 2 * np.pi, n)

    def frame(self, t):
        """RGB frame at t seconds: cloud (0-1), assemble (1-4), then hold/play."""
        p = np.clip((t - 1.0 - self.delay) / 2.1, 0, 1)
        e = (p * p * p * (p * (6 * p - 15) + 10))[:, None]
        drift = np.stack([np.sin(t * 1.7 + self.phase), np.cos(t * 1.3 + self.phase * 2)], 1) * 14
        d = self.start + drift - self.home
        a = self.swirl[:, None] * e * 1.4
        rot = np.concatenate([d[:, :1] * np.cos(a) - d[:, 1:] * np.sin(a),
                              d[:, :1] * np.sin(a) + d[:, 1:] * np.cos(a)], 1)
        pos = (self.home + rot * (1 - e)).round().astype(np.int32)

        i = int(max(0, t - 4) * FPS) % len(self.tones)
        tone = self.tones[i].ravel()
        # Gentle light sweep plus a slow shimmer, on tone only: the picture itself never moves.
        sweep = np.exp(-(((self.home.sum(1) / (self.W + self.H)) - ((t - 4.3) / 1.6)) / .06) ** 2)
        shimmer = .025 * np.sin(t * 3 + self.phase)
        level = np.clip(tone + (shimmer + .22 * sweep * tone) * e[:, 0], 0, 1)
        idx = (level ** .85 * (len(self.atlas) - 1)).round().astype(np.int32)
        alpha = (.5 + .5 * level) * min(1, t / .5 + .05)

        on = idx > 0
        pos, idx, alpha = pos[on], idx[on], alpha[on]
        x, y = pos[:, :1] + self.gx, pos[:, 1:] + self.gy
        v = self.atlas[idx].reshape(len(idx), -1) * alpha[:, None]
        ok = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
        ink = np.bincount(y[ok] * self.W + x[ok], v[ok], self.W * self.H)
        ink = np.minimum(ink, 1).reshape(self.H, self.W, 1).astype(np.float32)
        return (PAPER + (INK - PAPER) * ink).astype(np.uint8)


def save(show, out, seconds):
    if not shutil.which("ffmpeg"):
        sys.exit("--out needs ffmpeg on your PATH")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{show.W}x{show.H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "27", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for n in range(int(seconds * FPS)):
        ff.stdin.write(show.frame(n / FPS).tobytes())
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print("Saved", out)


def live(show, max_seconds=None):
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((show.W, show.H))
    pygame.display.set_caption("ASCII reveal")
    clock, began = pygame.time.Clock(), pygame.time.get_ticks()
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return pygame.quit()
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                show.scatter()
                began = pygame.time.get_ticks()
        t = (pygame.time.get_ticks() - began) / 1000
        if max_seconds and t > max_seconds:
            print(f"{clock.get_fps():.0f} fps")
            return pygame.quit()
        pygame.surfarray.blit_array(screen, show.frame(t).swapaxes(0, 1))
        pygame.display.flip()
        clock.tick(FPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--crop", help="x,y,width,height as fractions of the picture")
    ap.add_argument("--width", type=int, default=720, help="output width in pixels")
    ap.add_argument("--cell", type=int, default=5, help="character width in pixels; smaller = more detail")
    ap.add_argument("--dim-background", action="store_true", help="fade what is behind a centred person")
    ap.add_argument("--contrast", type=float, default=2.0, help="local contrast; lower = softer")
    ap.add_argument("--fix-glare", action="store_true", help="remove green reflections on glasses")
    ap.add_argument("--out", help="save an MP4 instead of opening a window")
    ap.add_argument("--seconds", type=float, default=9)
    ap.add_argument("--test-seconds", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args()
    frames = load_frames(a.source)
    if a.crop:
        box = [float(v) for v in a.crop.split(",")]
        frames = [crop(f, box) for f in frames]
    if a.fix_glare:
        frames = [remove_green_glare(f) for f in frames]
    show = Reveal(frames, a.width, a.cell, a.dim_background, a.contrast)
    save(show, a.out, a.seconds) if a.out else live(show, a.test_seconds)


if __name__ == "__main__":
    main()

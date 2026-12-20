"""La Maritza | Golden willow (recriação executável em Python puro)"""

import argparse
from dataclasses import dataclass
from math import cos, exp, pi, sin, sqrt
from pathlib import Path
from random import Random

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS, LENGTH = 60, 18
BREAK = 3.50
LOGICAL_W, LOGICAL_H = 1080, 1080
LOGICAL_HORIZON = 770
CENTER = (540, 514)


@dataclass
class Satellite:
    cx: float
    cy: float
    delay: float
    life: float
    radius: float
    angles: np.ndarray
    speeds: np.ndarray
    color: np.ndarray


@dataclass
class WillowBranch:
    angle: float
    speed: float
    life: float
    sway_amp: float
    sway_freq: float
    phase: float
    color_bias: float


@dataclass
class SceneState:
    scale: float
    width: int
    height: int
    horizon: int
    sky_base: np.ndarray
    city_mask: np.ndarray
    win_x: np.ndarray
    win_y: np.ndarray
    win_color: np.ndarray
    win_phase: np.ndarray
    star_x: np.ndarray
    star_y: np.ndarray
    star_bright: np.ndarray
    star_phase: np.ndarray
    chrys_angles: np.ndarray
    chrys_speeds: np.ndarray
    chrys_color: np.ndarray
    font: ImageFont.ImageFont
    satellites: list
    willow: list


STATE: SceneState | None = None
satellites: list = []
willow: list = []


def load_mono_font(size: int) -> ImageFont.ImageFont:
    for name in ("consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def gravity(age, drag: float = 0.29, g: float = 14.5):
    """Queda vertical com arrasto linear (aceita float ou ndarray)."""
    return (g / drag) * (age - (1.0 - np.exp(-drag * age)) / drag)


def ascent(center, duration):
    """Trajetória suave de subida até o ponto de explosão."""
    cx, cy = center
    start_y = LOGICAL_HORIZON - 4.0

    def trajectory(t_sec: float):
        u = min(max(t_sec / duration, 0.0), 1.0)
        ease = 1.0 - (1.0 - u) ** 2.15
        sway = 14.0 * sin(u * pi * 2.5) * (1.0 - u)
        return cx + sway, start_y + (cy - start_y) * ease

    return trajectory


def flame(progress: float) -> float:
    """Intensidade do pavio ao longo da subida."""
    u = min(max(progress, 0.0), 1.0)
    return 0.60 + 0.40 * sin(pi * u)


def init_scene(scale: float = 1.0) -> None:
    global STATE, satellites, willow
    rng = Random(42)

    width = int(round(LOGICAL_W * scale))
    height = int(round(LOGICAL_H * scale))
    horizon = int(round(LOGICAL_HORIZON * scale))

    ys = np.linspace(0.0, 1.0, horizon, dtype=np.float32)[:, None]
    top_rgb = np.array([0.008, 0.012, 0.036], dtype=np.float32)
    mid_rgb = np.array([0.018, 0.025, 0.068], dtype=np.float32)
    hor_rgb = np.array([0.068, 0.056, 0.088], dtype=np.float32)

    sky_col = np.where(
        ys[:, :, None] < 0.72,
        top_rgb + (mid_rgb - top_rgb) * (ys[:, :, None] / 0.72),
        mid_rgb + (hor_rgb - mid_rgb) * ((ys[:, :, None] - 0.72) / 0.28),
    )
    sky_base = np.broadcast_to(sky_col, (horizon, width, 3)).copy()

    city_mask = np.zeros((horizon, width), dtype=bool)
    win_x, win_y, win_color, win_phase = [], [], [], []
    x = 0
    while x < width:
        bw = max(int(round(rng.randint(24, 68) * scale)), 6)
        bh = int(round(rng.randint(28, 122) * scale))
        if rng.random() < 0.14:
            bh = int(round(bh * 1.45))
        x1 = min(x + bw, width)
        y0 = max(horizon - bh, 0)
        city_mask[y0:horizon, x:x1] = True

        step_x = max(int(round(8 * scale)), 3)
        step_y = max(int(round(10 * scale)), 3)
        pad = max(int(round(4 * scale)), 1)
        for wy in range(y0 + pad, horizon - pad, step_y):
            for wx in range(x + pad, x1 - pad, step_x):
                if rng.random() < 0.28:
                    warm = rng.random()
                    col = (0.75, 0.56, 0.28) if warm < 0.75 else (0.48, 0.62, 0.85)
                    win_x.append(wx)
                    win_y.append(wy)
                    win_color.append(col)
                    win_phase.append(rng.uniform(0, 2 * pi))
        x += bw - max(int(round(rng.randint(0, 6) * scale)), 0)

    n_stars = 190
    star_x = np.array([rng.uniform(0, width - 2) for _ in range(n_stars)], dtype=np.float32)
    star_y = np.array([rng.uniform(0, horizon * 0.80) for _ in range(n_stars)], dtype=np.float32)
    star_bright = np.array([rng.uniform(0.18, 0.85) for _ in range(n_stars)], dtype=np.float32)
    star_phase = np.array([rng.uniform(0, 2 * pi) for _ in range(n_stars)], dtype=np.float32)

    n_chrys = 140
    chrys_angles, chrys_speeds, chrys_color = [], [], []
    for _ in range(n_chrys):
        phi = rng.uniform(0, 2 * pi)
        ring = sqrt(rng.uniform(0.08, 1.0))
        chrys_angles.append(phi)
        chrys_speeds.append(ring * rng.uniform(130.0, 235.0))
        tint = rng.uniform(0.0, 1.0)
        chrys_color.append((2.4, 1.85, 0.85) if tint < 0.65 else (2.2, 1.45, 0.55))

    sats = []
    sat_palette = [
        (2.2, 1.75, 0.78),
        (2.0, 1.40, 0.55),
        (2.3, 1.95, 1.15),
        (1.9, 1.25, 0.65),
    ]
    for i in range(7):
        theta = (2 * pi * i / 7.0) + rng.uniform(-0.22, 0.22)
        dist = rng.uniform(155.0, 300.0)
        scx = CENTER[0] + dist * cos(theta)
        scy = CENTER[1] + dist * sin(theta) * 0.70 - 35.0
        n_sp = rng.randint(30, 44)
        s_angles = np.array([2 * pi * k / n_sp + rng.uniform(-0.08, 0.08) for k in range(n_sp)], dtype=np.float32)
        s_speeds = np.array([sqrt(rng.uniform(0.25, 1.0)) for _ in range(n_sp)], dtype=np.float32)
        sats.append(
            Satellite(
                cx=scx,
                cy=scy,
                delay=0.65 + i * 0.42 + rng.uniform(-0.10, 0.16),
                life=rng.uniform(2.3, 3.6),
                radius=rng.uniform(62.0, 108.0),
                angles=s_angles,
                speeds=s_speeds,
                color=np.array(sat_palette[i % len(sat_palette)], dtype=np.float32),
            )
        )

    branches = []
    n_branches = 160
    for _ in range(n_branches):
        ang = rng.uniform(0, 2 * pi)
        spd = sqrt(rng.uniform(0.10, 1.0)) * 124.0
        life = rng.uniform(5.8, 12.6)
        branches.append(
            WillowBranch(
                angle=ang,
                speed=spd,
                life=life,
                sway_amp=rng.uniform(2.5, 9.5),
                sway_freq=rng.uniform(0.8, 1.7),
                phase=rng.uniform(0, 2 * pi),
                color_bias=rng.uniform(0.85, 1.18),
            )
        )

    STATE = SceneState(
        scale=scale,
        width=width,
        height=height,
        horizon=horizon,
        sky_base=sky_base,
        city_mask=city_mask,
        win_x=np.array(win_x, dtype=np.int32),
        win_y=np.array(win_y, dtype=np.int32),
        win_color=np.array(win_color, dtype=np.float32) if win_color else np.zeros((0, 3), dtype=np.float32),
        win_phase=np.array(win_phase, dtype=np.float32),
        star_x=star_x,
        star_y=star_y,
        star_bright=star_bright,
        star_phase=star_phase,
        chrys_angles=np.array(chrys_angles, dtype=np.float32),
        chrys_speeds=np.array(chrys_speeds, dtype=np.float32),
        chrys_color=np.array(chrys_color, dtype=np.float32),
        font=load_mono_font(max(int(round(18 * scale)), 10)),
        satellites=sats,
        willow=branches,
    )
    satellites = STATE.satellites
    willow = STATE.willow


class NightSky:
    def __init__(self, t: float):
        assert STATE is not None, "Chame init_scene() antes de renderizar."
        self.t = t
        self.s = STATE
        self.base = self.s.sky_base.copy()
        self.fx = np.zeros((self.s.horizon, self.s.width, 3), dtype=np.float32)
        self.frame = np.zeros((self.s.height, self.s.width, 3), dtype=np.float32)

        twinkle = self.s.star_bright * (0.72 + 0.28 * np.sin(t * 2.4 + self.s.star_phase))
        star_rgb = twinkle[:, None] * np.array([0.82, 0.88, 1.0], dtype=np.float32)
        self._add_points(self.s.star_x, self.s.star_y, star_rgb)

    def _add_points(self, xs, ys, rgb, cross: bool = False) -> None:
        xs = np.asarray(xs, dtype=np.float32)
        ys = np.asarray(ys, dtype=np.float32)
        rgb = np.asarray(rgb, dtype=np.float32)

        if cross:
            offsets = ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.42), (1.0, 0.0, 0.42), (0.0, -1.0, 0.42), (0.0, 1.0, 0.42))
        else:
            offsets = ((0.0, 0.0, 1.0),)

        w_lim = self.s.width - 1
        h_lim = self.s.horizon - 1
        for ox, oy, weight in offsets:
            px = xs + ox
            py = ys + oy
            mask = (px >= 0.0) & (px < w_lim) & (py >= 0.0) & (py < h_lim)
            if not np.any(mask):
                continue
            px = px[mask]
            py = py[mask]
            col = rgb if rgb.ndim == 1 else rgb[mask]
            col = col * weight

            ix = px.astype(np.int32)
            iy = py.astype(np.int32)
            dx = (px - ix)[:, None]
            dy = (py - iy)[:, None]

            np.add.at(self.fx, (iy, ix), col * ((1.0 - dx) * (1.0 - dy)))
            np.add.at(self.fx, (iy, ix + 1), col * (dx * (1.0 - dy)))
            np.add.at(self.fx, (iy + 1, ix), col * ((1.0 - dx) * dy))
            np.add.at(self.fx, (iy + 1, ix + 1), col * (dx * dy))

    def city_lights(self) -> None:
        self.base[self.s.city_mask] = (0.008, 0.010, 0.020)
        if self.s.win_x.size > 0:
            flicker = 0.78 + 0.22 * np.sin(self.t * 1.1 + self.s.win_phase)
            cols = self.s.win_color * flicker[:, None]
            np.add.at(self.fx, (self.s.win_y, self.s.win_x), cols)

    def fuse(self, path, t: float, heat: float, glyphs: str) -> None:
        sc = self.s.scale
        hx, hy = path(t)
        hx_s, hy_s = hx * sc, hy * sc

        ts = np.linspace(max(0.0, t - 0.55), t, 48)
        pts = np.array([path(float(ti)) for ti in ts], dtype=np.float32) * sc
        u = np.linspace(0.0, 1.0, len(ts), dtype=np.float32)
        rgb = (u ** 1.8 * heat)[:, None] * np.array([2.2, 1.35, 0.45], dtype=np.float32)
        self._add_points(pts[:, 0], pts[:, 1], rgb, cross=True)

        self._add_points(
            np.array([hx_s]),
            np.array([hy_s]),
            np.array([3.6 * heat, 3.0 * heat, 1.8 * heat]),
            cross=True,
        )

        layer = Image.new("L", (self.s.width, self.s.horizon), 0)
        draw = ImageDraw.Draw(layer)
        n_g = len(glyphs)
        for k in range(1, 14):
            tk = t - k * 0.042
            if tk < 0.0:
                break
            gx, gy = path(tk)
            jitter_x = sin(t * 27.0 + k * 2.1) * (4.0 + k * 0.9) * sc
            px = int(round(gx * sc + jitter_x))
            py = int(round(gy * sc))
            if 0 <= py < self.s.horizon - 2 and 0 <= px < self.s.width - 2:
                ch = glyphs[(int(t * 22) + k) % n_g]
                alpha = int(235 * exp(-k * 0.22) * heat)
                draw.text((px, py), ch, font=self.s.font, fill=alpha)
        mask_arr = (np.asarray(layer, dtype=np.float32) / 255.0)
        self.fx += mask_arr[:, :, None] * np.array([1.7, 1.15, 0.42], dtype=np.float32)

    def flash(self, center, age: float) -> None:
        if age > 1.35:
            return
        sc = self.s.scale
        cx, cy = center[0] * sc, center[1] * sc
        radius = max(int(round(190 * sc)), 16)
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius, self.s.width)
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius, self.s.horizon)
        if x1 <= x0 or y1 <= y0:
            return

        gx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
        gy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        d2 = gx * gx + gy * gy
        sigma = (28.0 + 95.0 * min(age, 0.5)) * sc
        intensity = 3.2 * exp(-age * 7.8) * np.exp(-d2 / (2.0 * sigma * sigma))
        tint = np.array([1.35, 1.08, 0.62], dtype=np.float32)
        self.fx[y0:y1, x0:x1] += intensity[:, :, None] * tint

    def chrysanthemum(self, center, spread: float) -> None:
        if spread > 3.6:
            return
        sc = self.s.scale
        cx, cy = center[0] * sc, center[1] * sc
        fade = exp(-spread * 1.18)
        if fade < 0.015:
            return

        n_seg = 7
        tail_fracs = np.linspace(0.68, 1.0, n_seg, dtype=np.float32)
        ca = np.cos(self.s.chrys_angles)
        sa = np.sin(self.s.chrys_angles)
        drop = 12.0 * (spread ** 1.7) * sc

        for idx, frac in enumerate(tail_fracs):
            r = self.s.chrys_speeds * (spread * frac * 0.72) * sc
            xs = cx + ca * r
            ys = cy + sa * r + drop * (frac ** 2)
            w = ((idx + 1) / n_seg) ** 1.6 * fade
            cols = self.s.chrys_color * w
            self._add_points(xs, ys, cols, cross=(idx == n_seg - 1))

    def bloom(self, shell: Satellite, dt: float) -> None:
        if dt < 0.0 or dt >= shell.life:
            return
        sc = self.s.scale
        u = dt / shell.life
        expand = 1.0 - exp(-dt * 2.2)
        fade = (1.0 - u) ** 1.45
        cx, cy = shell.cx * sc, shell.cy * sc
        drop = gravity(dt, drag=0.29, g=10.0) * sc

        ca = np.cos(shell.angles)
        sa = np.sin(shell.angles)
        n_seg = 6
        for idx, frac in enumerate(np.linspace(0.62, 1.0, n_seg, dtype=np.float32)):
            r = shell.radius * shell.speeds * expand * frac * sc
            xs = cx + ca * r
            ys = cy + sa * r + drop * (frac ** 2)
            strobe = 0.80 + 0.25 * sin(dt * 24.0 + shell.delay * 9.0 + idx)
            w = ((idx + 1) / n_seg) ** 1.4 * fade * strobe
            self._add_points(xs, ys, shell.color * w, cross=(idx == n_seg - 1))

    def cascade(self, branch: WillowBranch, age: float, fall: float) -> None:
        sc = self.s.scale
        life_u = age / branch.life
        if life_u >= 1.0:
            return

        n_seg = 28
        t_start = max(0.0, age - 2.65)
        ts = np.linspace(t_start, age, n_seg, dtype=np.float32)

        drag = 0.29
        disp = (1.0 - np.exp(-drag * ts)) / drag
        falls = gravity(ts, drag=drag)
        falls[-1] = fall

        sway = branch.sway_amp * np.sin(ts * branch.sway_freq + branch.phase) * (ts / 4.2)
        xs = (CENTER[0] + branch.speed * cos(branch.angle) * disp + sway) * sc
        ys = (CENTER[1] + branch.speed * sin(branch.angle) * disp + falls) * sc

        u = np.linspace(0.0, 1.0, n_seg, dtype=np.float32)
        env = (1.0 - life_u) ** 1.15
        flicker = 0.82 + 0.18 * sin(age * 18.0 + branch.phase)

        r_col = (0.45 + 2.25 * (u ** 1.5)) * env * branch.color_bias
        g_col = (0.16 + 1.85 * (u ** 2.0)) * env * branch.color_bias
        b_col = (0.03 + 1.05 * (u ** 3.1)) * env * branch.color_bias
        rgb = np.stack([r_col, g_col, b_col], axis=1) * (u[:, None] ** 1.2) * flicker

        self._add_points(xs[:-1], ys[:-1], rgb[:-1])
        self._add_points(xs[-1:], ys[-1:], rgb[-1:] * 1.35, cross=True)

    def _compute_bloom(self) -> np.ndarray:
        sc = self.s.scale
        hdr = np.clip(self.fx / (1.0 + 0.35 * self.fx), 0.0, 1.0)
        src = Image.fromarray((hdr * 255.0).astype(np.uint8))
        bilinear = getattr(Image, "Resampling", Image).BILINEAR

        bw1, bh1 = max(self.s.width // 4, 16), max(self.s.horizon // 4, 16)
        small1 = src.resize((bw1, bh1), bilinear).filter(ImageFilter.GaussianBlur(radius=max(1.5, 3.0 * sc)))
        b1 = np.asarray(small1.resize((self.s.width, self.s.horizon), bilinear), dtype=np.float32) / 255.0

        bw2, bh2 = max(self.s.width // 8, 16), max(self.s.horizon // 8, 16)
        small2 = src.resize((bw2, bh2), bilinear).filter(ImageFilter.GaussianBlur(radius=max(2.0, 4.2 * sc)))
        b2 = np.asarray(small2.resize((self.s.width, self.s.horizon), bilinear), dtype=np.float32) / 255.0

        return b1 * 0.95 + b2 * 0.72

    def reflect(self, wave: float) -> None:
        bloom = self._compute_bloom()
        upper = self.base + self.fx + bloom
        self.frame[: self.s.horizon] = upper

        water_h = self.s.height - self.s.horizon
        src_rows = np.linspace(self.s.horizon - 1, int(self.s.horizon * 0.22), water_h).astype(np.int32)
        src_rows = np.clip(src_rows, 0, self.s.horizon - 1)
        ref = upper[src_rows]

        depth = np.linspace(0.0, 1.0, water_h, dtype=np.float32)
        row_idx = np.arange(water_h, dtype=np.float32)
        shifts = np.round((1.5 + 9.0 * depth) * self.s.scale * np.sin(row_idx * 0.22 + wave * 2.4 + self.t * 2.0)).astype(np.int32)
        base_x = np.arange(self.s.width, dtype=np.int32)[None, :]
        x_idx = np.clip(base_x + shifts[:, None], 0, self.s.width - 1)
        rippled = ref[np.arange(water_h)[:, None], x_idx]

        fade = (0.58 * np.exp(-1.45 * depth))[:, None, None]
        tint = np.array([0.84, 0.89, 1.04], dtype=np.float32)
        water_base = np.array([0.008, 0.012, 0.024], dtype=np.float32)
        self.frame[self.s.horizon :] = water_base + rippled * fade * tint

        self.frame[self.s.horizon : self.s.horizon + max(1, int(2 * self.s.scale))] += np.array([0.06, 0.05, 0.04], dtype=np.float32)

    def expose(self) -> np.ndarray:
        mapped = 1.0 - np.exp(-np.clip(self.frame, 0.0, 12.0) * 1.15)
        mapped = np.power(mapped, 1.0 / 1.06)

        yy = np.linspace(-1.0, 1.0, self.s.height, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, self.s.width, dtype=np.float32)[None, :]
        vig = np.clip(1.0 - 0.18 * (xx * xx + yy * yy), 0.72, 1.0)
        out = np.clip(mapped * vig[:, :, None] * 255.0, 0.0, 255.0).astype(np.uint8)
        return out


def fireworks(t: float) -> np.ndarray:
    sky = NightSky(t)
    sky.city_lights()
    if t < BREAK:
        path = ascent(CENTER, BREAK)
        heat = flame(t / BREAK)
        sky.fuse(path, t, heat, "|!:.+'")
    else:
        age = t - BREAK
        sky.flash(CENTER, age)
        spread = age * (1.0 - 0.27 * exp(-age))
        sky.chrysanthemum(CENTER, spread)
        for shell in satellites:
            dt = age - shell.delay
            if 0.0 <= dt < shell.life:
                sky.bloom(shell, dt)
        fall = gravity(age, drag=0.29)
        for branch in willow:
            if age < branch.life:
                sky.cascade(branch, age, fall)
    sky.reflect(sin(2 * pi * t / 3))
    return sky.expose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Renderiza a animação Golden willow em MP4.")
    parser.add_argument("--preview", action="store_true", help="Gera prévia rápida (540x540 a 30 FPS).")
    parser.add_argument("--out", default="golden_willow.mp4", help="Nome do arquivo de saída.")
    args = parser.parse_args()

    scale = 0.5 if args.preview else 1.0
    fps = 30 if args.preview else FPS
    total_frames = fps * LENGTH
    out_path = Path(args.out).resolve()

    init_scene(scale=scale)
    print(f"Renderizando {total_frames} frames ({STATE.width}x{STATE.height} @ {fps} FPS)...")

    with imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=1,
    ) as writer:
        for idx in range(total_frames):
            t = idx / fps
            writer.append_data(fireworks(t))
            if (idx + 1) % 15 == 0 or idx + 1 == total_frames:
                pct = 100.0 * (idx + 1) / total_frames
                print(f"\rProgresso: {idx + 1}/{total_frames} ({pct:.0f}%)", end="", flush=True)

    print(f"\nPronto! Vídeo salvo em: {out_path}")


if __name__ == "__main__":
    main()
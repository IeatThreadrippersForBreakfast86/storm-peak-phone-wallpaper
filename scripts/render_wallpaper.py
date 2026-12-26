#!/usr/bin/env python3
"""Render a seamless portrait phone-wallpaper video from a still mountain image.

The animation is built from one portrait scene plus procedural layers:

  * slow breathing camera move with a small pan
  * cloud banks churning around the sunlit peak (soft cloud-only warp)
  * two bright cloud ribbons sliding and curling across the summit
  * valley mist layers drifting in opposite directions
  * drifting cloud shadows and breathing sunlight on the lit face
  * soft sunbeams spilling from the bright gap on the right
  * static fine dither to keep dark gradients free of banding

Every motion uses whole cycles per loop, so the last frame flows into the first.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
TAU = 2.0 * math.pi


# ----------------------------------------------------------------------------
# Small math helpers
# ----------------------------------------------------------------------------


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    """Hermite smoothstep. Edge order may be ascending or descending."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ellipse(
    X: np.ndarray,
    Y: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle: float = 0.0,
    soft: float = 0.55,
) -> np.ndarray:
    """Soft-edged rotated ellipse in normalized screen coordinates."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    dx = (X - cx) * ca + (Y - cy) * sa
    dy = -(X - cx) * sa + (Y - cy) * ca
    d = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
    return smoothstep(1.0, 1.0 - soft, d).astype(np.float32)


def fbm_tile(size: int, beta: float, seed: int) -> np.ndarray:
    """Tileable fractal noise with a power-law spectrum, zero mean and unit std."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((size, size)).astype(np.float32)
    spectrum = np.fft.fft2(white)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    k = np.sqrt(fx * fx + fy * fy)
    k[0, 0] = 1.0
    filt = 1.0 / np.power(k, beta)
    filt[0, 0] = 0.0
    out = np.fft.ifft2(spectrum * filt).real.astype(np.float32)
    out -= out.mean()
    out /= out.std()
    return out


def sample_tile(tile: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample of a periodic tile with wrapped coordinates."""
    return cv2.remap(
        tile,
        np.mod(u, tile.shape[1]).astype(np.float32),
        np.mod(v, tile.shape[0]).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


# ----------------------------------------------------------------------------
# Source framing and per-frame layers
# ----------------------------------------------------------------------------


class WallpaperRenderer:
    def __init__(
        self,
        source: Path,
        width: int = 1080,
        height: int = 2400,
        fps: int = 30,
        seconds: float = 15.0,
        seed: int = 7,
    ) -> None:
        self.W = int(width)
        self.H = int(height)
        self.fps = int(fps)
        self.seconds = float(seconds)
        self.frames = int(round(self.fps * self.seconds))
        self.seed = int(seed)
        self.aspect = self.H / self.W

        # Oversized working canvas gives the camera room to breathe.
        self.cw = int(round(self.W * 1.08))
        self.ch = int(round(self.H * 1.08))
        self.base = self._load_canvas(source)

        # Low-resolution analysis grid (1/3 of the output size).
        self.lw = max(2, self.W // 3)
        self.lh = max(2, self.H // 3)
        xs = np.linspace(0.0, 1.0, self.lw, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, self.lh, dtype=np.float32)
        self.X, self.Y = np.meshgrid(xs, ys)
        self.X = self.X.astype(np.float32)
        self.Y = self.Y.astype(np.float32)

        # Full-resolution sampling grids.
        self.gx, self.gy = np.meshgrid(
            np.arange(self.W, dtype=np.float32),
            np.arange(self.H, dtype=np.float32),
        )

        # Neutral framing, used to derive colour-based light masks.
        neutral = self._camera_frame(0.0)
        neutral_low = cv2.resize(neutral, (self.lw, self.lh), interpolation=cv2.INTER_AREA)
        self._build_masks(neutral_low)
        self._build_layers()
        self._build_static_layers()

        # Deterministic fine dither (suppresses banding in storm-cloud gradients).
        rng = np.random.default_rng(self.seed + 101)
        self.dither = rng.normal(0.0, 0.9 / 255.0, (self.H, self.W, 1)).astype(np.float32)

    # -- source -------------------------------------------------------------

    def _load_canvas(self, source: Path) -> np.ndarray:
        src = Image.open(source).convert("RGB")
        scale = max(self.cw / src.width, self.ch / src.height)
        nw = int(math.ceil(src.width * scale))
        nh = int(math.ceil(src.height * scale))
        big = src.resize((nw, nh), Image.LANCZOS)
        big = big.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=3))
        left = (nw - self.cw) // 2
        top = (nh - self.ch) // 2
        canvas = big.crop((left, top, left + self.cw, top + self.ch))
        return np.asarray(canvas, dtype=np.float32) / 255.0

    # -- masks --------------------------------------------------------------

    def _build_masks(self, neutral_low: np.ndarray) -> None:
        X, Y = self.X, self.Y
        r, g, b = neutral_low[..., 0], neutral_low[..., 1], neutral_low[..., 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        warm = r - b
        green = g - np.maximum(r, b)

        # Pixels that are warm and bright: sunlit rock and warm cloud edges.
        sun = smoothstep(0.10, 0.24, warm) * smoothstep(0.22, 0.48, luma)
        sun = sun.astype(np.float32)

        # Hand-placed cloud zones on the 1080x2400 frame.
        sky = smoothstep(0.36, 0.20, Y).astype(np.float32)
        bank_top = ellipse(X, Y, 0.56, 0.420, 0.43, 0.075, -6.0, 0.65)
        bank_right = ellipse(X, Y, 0.86, 0.465, 0.23, 0.175, 0.0, 0.60)
        bank_low = ellipse(X, Y, 0.78, 0.590, 0.30, 0.072, 12.0, 0.60)
        bank_left = ellipse(X, Y, 0.24, 0.405, 0.19, 0.050, 10.0, 0.65)

        zone = np.clip(
            0.58 * sky
            + 0.58 * bank_top
            + 0.78 * bank_right
            + 0.80 * bank_low
            + 0.62 * bank_left,
            0.0,
            0.94,
        ).astype(np.float32)

        # Keep the lit rock and green foreground rigid.
        protect = np.clip(
            smoothstep(0.14, 0.28, warm) * smoothstep(0.18, 0.46, luma)
            + smoothstep(0.018, 0.060, green),
            0.0,
            1.0,
        ).astype(np.float32)
        self.cloud_mask = (zone * (1.0 - 0.88 * protect)).astype(np.float32)

        # Ribbon masks for the bright cloud layers around the summit.
        ribbon = np.clip(
            0.95 * ellipse(X, Y, 0.53, 0.408, 0.37, 0.058, -7.0, 0.70)
            + 0.85 * ellipse(X, Y, 0.28, 0.392, 0.19, 0.046, 10.0, 0.70)
            + 0.72 * ellipse(X, Y, 0.88, 0.475, 0.23, 0.185, 0.0, 0.55)
            + 0.55 * ellipse(X, Y, 0.73, 0.550, 0.26, 0.056, 14.0, 0.70),
            0.0,
            1.0,
        ).astype(np.float32)

        # Narrower version for faster fine wisps.
        wisps = np.clip(
            0.85 * ellipse(X, Y, 0.55, 0.416, 0.33, 0.040, -8.0, 0.75)
            + 0.70 * ellipse(X, Y, 0.76, 0.512, 0.22, 0.050, 8.0, 0.70)
            + 0.45 * ellipse(X, Y, 0.90, 0.470, 0.20, 0.150, 0.0, 0.60),
            0.0,
            1.0,
        ).astype(np.float32)

        # Valley mist stays between the two dark foreground ridges.
        valley_a = np.clip(
            0.95 * ellipse(X, Y, 0.50, 0.712, 0.275, 0.054, -2.0, 0.70)
            + 0.78 * ellipse(X, Y, 0.70, 0.642, 0.175, 0.032, 20.0, 0.70)
            + 0.45 * ellipse(X, Y, 0.62, 0.600, 0.14, 0.026, 28.0, 0.70),
            0.0,
            1.0,
        ).astype(np.float32)
        valley_b = np.clip(
            0.90 * ellipse(X, Y, 0.57, 0.772, 0.19, 0.034, 2.0, 0.75)
            + 0.65 * ellipse(X, Y, 0.64, 0.748, 0.15, 0.030, -8.0, 0.75),
            0.0,
            1.0,
        ).astype(np.float32)

        # Cloud-density modulation mask (upper storm sky plus bright bank).
        density = np.clip(
            0.85 * smoothstep(0.38, 0.18, Y)
            + 0.55 * ellipse(X, Y, 0.66, 0.435, 0.40, 0.11, -6.0, 0.65),
            0.0,
            1.0,
        ).astype(np.float32)

        # Warm/cool colour gradients for the fog layers.
        right = smoothstep(0.30, 0.92, X)
        cool_peak = np.array([0.76, 0.82, 0.88], dtype=np.float32)
        warm_peak = np.array([1.00, 0.90, 0.76], dtype=np.float32)
        peak_color = cool_peak[None, None, :] * (1.0 - right[..., None]) + warm_peak[None, None, :] * right[..., None]

        cool_wisp = np.array([0.82, 0.86, 0.90], dtype=np.float32)
        warm_wisp = np.array([1.00, 0.93, 0.82], dtype=np.float32)
        wisp_color = cool_wisp[None, None, :] * (1.0 - right[..., None]) + warm_wisp[None, None, :] * right[..., None]

        self.ribbon = ribbon
        self.wisps = wisps
        self.valley_a = valley_a
        self.valley_b = valley_b
        self.density_mask = density
        self.peak_color = peak_color.astype(np.float32)
        self.wisp_color = wisp_color.astype(np.float32)

        # Valley fog colours: slightly darker and bluer near the bottom.
        depth = smoothstep(0.62, 0.82, Y)
        top_color = np.array([0.63, 0.70, 0.77], dtype=np.float32)
        low_color = np.array([0.45, 0.53, 0.62], dtype=np.float32)
        valley_color = top_color[None, None, :] * (1.0 - depth[..., None]) + low_color[None, None, :] * depth[..., None]
        self.valley_color = valley_color.astype(np.float32)

        self.sun_mask = sun

    # -- moving layers ------------------------------------------------------

    def _build_layers(self) -> None:
        S = 512
        self.S = S
        self.tiles = {
            "broad": (fbm_tile(S, 2.55, self.seed + 1), fbm_tile(S, 2.15, self.seed + 2)),
            "wisp": (fbm_tile(S, 2.10, self.seed + 3), fbm_tile(S, 1.75, self.seed + 4)),
            "soft": (fbm_tile(S, 2.85, self.seed + 5), fbm_tile(S, 2.45, self.seed + 6)),
            "matte": (fbm_tile(S, 2.60, self.seed + 7), fbm_tile(S, 2.20, self.seed + 8)),
        }

        def base_uv(sw: float, shift_u: float, shift_v: float) -> tuple[np.ndarray, np.ndarray]:
            u = (self.X * S / sw + shift_u * S).astype(np.float32)
            v = (self.Y * self.aspect * S / sw + shift_v * S).astype(np.float32)
            return u, v

        # Broad bright billows around the summit (slides left, one full tile / loop).
        self.peak_broad_uv = base_uv(1.25, 0.23, 0.31)
        # Fine curling wisps (slides left, two tiles / loop).
        self.peak_wisp_uv = base_uv(0.56, 0.61, 0.07)
        # Valley mist, two layers moving in opposite directions.
        self.valley_a_uv = base_uv(1.45, 0.12, 0.44)
        self.valley_b_uv = base_uv(0.88, 0.73, 0.18)
        # Low-frequency cloud density and shadow bands.
        self.density_uv = base_uv(1.70, 0.37, 0.55)
        self.shadow_uv = base_uv(1.05, 0.84, 0.26)

        # Static radial bloom around the bright cloud gap on the right.
        self.bloom = np.exp(
            -(((self.X - 0.985) / 0.20) ** 2 + ((self.Y - 0.445) / 0.14) ** 2)
        ).astype(np.float32)

        # Vignette and rays geometry (low-resolution, resized per frame).
        self.vignette_low = (
            1.0
            - 0.075
            * np.clip(((self.X - 0.5) / 0.62) ** 2 + ((self.Y - 0.5) / 0.86) ** 2, 0.0, 2.0)
        ).astype(np.float32)

        dx = self.X - 0.98
        dy = self.Y - 0.425
        self.ray_r = np.sqrt(dx * dx + dy * dy).astype(np.float32)
        self.ray_theta = np.arctan2(dy, dx).astype(np.float32)

    def _build_static_layers(self) -> None:
        self.vignette = cv2.resize(self.vignette_low, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        self.vignette = self.vignette[..., None]
        self.sun_mask_full = cv2.resize(self.sun_mask, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        self.cloud_mask_full = cv2.resize(self.cloud_mask, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    # -- per-frame building blocks -----------------------------------------

    def _camera_frame(self, t: float) -> np.ndarray:
        ph = TAU * t
        zoom = 1.012 - 0.012 * math.cos(ph)  # 1.000 -> 1.024 -> 1.000
        pan_x = 0.0052 * math.sin(ph + 0.45)
        pan_y = 0.0036 * math.sin(2.0 * ph + 0.75)
        m = np.array(
            [
                [1.0 / zoom, 0.0, self.cw * 0.5 - 0.5 * self.W / zoom + pan_x * self.cw],
                [0.0, 1.0 / zoom, self.ch * 0.5 - 0.5 * self.H / zoom + pan_y * self.ch],
            ],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            self.base,
            m,
            (self.W, self.H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def _warp_clouds(self, frame: np.ndarray, t: float) -> np.ndarray:
        ph = TAU * t
        X, Y = self.X, self.Y
        # Displacement in low-resolution pixels (x3 for full resolution).
        wa = np.sin(
            TAU * (Y * 3.0 + X * 0.35) + ph + 0.55 * np.sin(TAU * X * 1.2 - ph)
        )
        wb = np.sin(
            TAU * (Y * 5.0 - X * 0.80) - 2.0 * ph + 0.40 * np.sin(TAU * Y * 1.3 + ph)
        )
        swirl_x = np.cos(TAU * (X * 1.10 + Y * 1.60) + ph + 1.2)
        swirl_y = np.sin(TAU * (X * 1.40 - Y * 1.00) + 2.0 * ph + 0.4)
        wa2 = np.cos(TAU * (Y * 2.40 - X * 0.30) + ph + 0.7)

        m = self.cloud_mask
        dx = m * (4.1 * wa + 1.7 * wb + 1.5 * swirl_x)
        dy = m * (1.25 * wa2 + 1.35 * swirl_y)

        scale = self.W / self.lw
        dxf = cv2.resize(dx, (self.W, self.H), interpolation=cv2.INTER_LINEAR) * scale
        dyf = cv2.resize(dy, (self.W, self.H), interpolation=cv2.INTER_LINEAR) * scale
        return cv2.remap(
            frame,
            self.gx + dxf,
            self.gy + dyf,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def _screen_low(self, frame: np.ndarray, add_low: np.ndarray, gain: float = 1.0) -> np.ndarray:
        add = cv2.resize(add_low, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        np.clip(add, 0.0, 1.0, out=add)
        frame *= 1.0 - add
        frame += add
        return frame

    def _alpha_low(self, frame: np.ndarray, color_low: np.ndarray, alpha_low: np.ndarray) -> np.ndarray:
        a = cv2.resize(alpha_low, (self.W, self.H), interpolation=cv2.INTER_LINEAR)[..., None]
        add = cv2.resize(color_low * alpha_low[..., None], (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        frame *= 1.0 - a
        frame += add
        return frame

    def _fog_noise(
        self,
        tile_pair: tuple[np.ndarray, np.ndarray],
        U0: np.ndarray,
        V0: np.ndarray,
        t: float,
        cycles: int,
        warp_cycles: int,
        phase: float,
        dir_left: bool = True,
        warp_x: float = 0.095,
        warp_y: float = 0.075,
    ) -> np.ndarray:
        """Domain-warped periodic cloud noise at low resolution."""
        ph = TAU * t
        S = self.S
        X, Y = self.X, self.Y
        wc = warp_cycles
        k = cycles
        shift = (k if dir_left else -k) * t * S

        wx = S * (
            warp_x * np.sin(TAU * (Y * 1.15 + 0.25 * X) + wc * ph + phase)
            + 0.42 * warp_x * np.sin(TAU * (X * 1.60 - Y * 0.70) - wc * ph + 1.7 + 0.3 * phase)
            + 0.30 * warp_x * np.sin(TAU * (Y * 2.10 + 0.10 * X) + 2 * wc * ph + 0.9)
        )
        wy = S * (
            warp_y * np.sin(TAU * (X * 1.25 - 0.35 * Y) - wc * ph + 0.8 + 0.45 * phase)
            + 0.45 * warp_y * np.sin(TAU * (Y * 1.90 + X * 0.60) + 2 * wc * ph + 0.4)
        )

        u = U0 + shift + wx
        v = V0 + 0.025 * S * np.sin(TAU * X * 1.0 + wc * ph + 0.6) + wy
        a = tile_pair[0]
        b = tile_pair[1]
        na = sample_tile(a, u, v)
        nb = sample_tile(b, u * 2.0 + 37.0, v * 2.0 + 53.0)
        return (0.68 * na + 0.32 * nb * 0.78).astype(np.float32)

    def render_frame(self, t: float) -> np.ndarray:
        ph = TAU * t
        X, Y = self.X, self.Y
        S = self.S

        frame = self._camera_frame(t)
        frame = self._warp_clouds(frame, t)

        # ---- drifting cloud density (multiplicative, no flat overlay) ----
        n_density = self._fog_noise(
            self.tiles["soft"],
            self.density_uv[0],
            self.density_uv[1],
            t,
            cycles=1,
            warp_cycles=1,
            phase=0.35,
            dir_left=True,
            warp_x=0.13,
            warp_y=0.09,
        )
        mod_low = 1.0 + 0.075 * self.density_mask * np.clip(n_density, -1.8, 1.8)
        mod = cv2.resize(mod_low.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        frame *= mod[..., None]

        # ---- broad bright billows around the summit ----------------------
        n_broad = self._fog_noise(
            self.tiles["broad"],
            self.peak_broad_uv[0],
            self.peak_broad_uv[1],
            t,
            cycles=1,
            warp_cycles=1,
            phase=0.2,
            dir_left=True,
        )
        alpha_broad = (
            0.30
            * smoothstep(-0.30, 0.95, n_broad)
            * self.ribbon
        ).astype(np.float32)
        frame = self._screen_low(frame, self.peak_color * alpha_broad[..., None], alpha_broad)

        # ---- fine curling wisps sliding across the cloud bank ------------
        n_wisp = self._fog_noise(
            self.tiles["wisp"],
            self.peak_wisp_uv[0],
            self.peak_wisp_uv[1],
            t,
            cycles=2,
            warp_cycles=1,
            phase=1.4,
            dir_left=True,
            warp_x=0.075,
            warp_y=0.060,
        )
        alpha_wisp = (
            0.24
            * smoothstep(0.22, 1.10, n_wisp)
            * self.wisps
        ).astype(np.float32)
        frame = self._screen_low(frame, self.wisp_color * alpha_wisp[..., None], alpha_wisp)

        # ---- valley mist, two counter-drifting layers --------------------
        n_val_a = self._fog_noise(
            self.tiles["matte"],
            self.valley_a_uv[0],
            self.valley_a_uv[1],
            t,
            cycles=1,
            warp_cycles=1,
            phase=2.1,
            dir_left=True,
            warp_x=0.11,
            warp_y=0.075,
        )
        alpha_val_a = (
            0.40
            * smoothstep(-0.10, 0.80, n_val_a)
            * self.valley_a
        ).astype(np.float32)
        frame = self._alpha_low(frame, self.valley_color, alpha_val_a)

        n_val_b = self._fog_noise(
            self.tiles["matte"],
            self.valley_b_uv[0],
            self.valley_b_uv[1],
            t,
            cycles=1,
            warp_cycles=1,
            phase=4.0,
            dir_left=False,
            warp_x=0.09,
            warp_y=0.065,
        )
        alpha_val_b = (
            0.30
            * smoothstep(0.05, 0.90, n_val_b)
            * self.valley_b
        ).astype(np.float32)
        frame = self._alpha_low(frame, self.valley_color, alpha_val_b)

        # ---- sunlit face: breathing light + drifting cloud shadow --------
        n_shadow = self._fog_noise(
            self.tiles["soft"],
            self.shadow_uv[0],
            self.shadow_uv[1],
            t,
            cycles=1,
            warp_cycles=1,
            phase=3.0,
            dir_left=False,
            warp_x=0.10,
            warp_y=0.07,
        )
        shadow = smoothstep(-0.05, 0.85, n_shadow)
        glow = math.sin(ph - 0.6)
        gain_low = 1.0 + self.sun_mask * (0.075 * glow - 0.07 * shadow)
        gain = cv2.resize(gain_low.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        frame *= gain[..., None]

        # ---- soft sunbeams from the bright gap on the right --------------
        theta = self.ray_theta
        r = self.ray_r
        fan = smoothstep(2.35, 2.62, theta) * smoothstep(3.32, 3.05, theta)
        beam = (
            0.54
            + 0.28
            * np.sin(
                38.0 * theta
                + 0.8 * np.sin(9.0 * theta + ph + 0.5)
                + ph
                + 1.0
            )
            + 0.19
            * np.sin(
                71.0 * theta
                + 0.5 * np.sin(5.0 * theta - ph)
                - 2.0 * ph
                + 0.2
            )
        )
        radial = smoothstep(0.05, 0.34, r) * (1.0 - smoothstep(0.56, 1.06, r))
        spatial = smoothstep(0.80, 0.62, Y)
        ray_pattern = np.clip(fan * radial * beam * spatial, 0.0, 1.0).astype(np.float32)
        ray_gain = 0.125 * (0.62 + 0.38 * math.sin(ph - 0.8))
        ray_color = np.array([1.0, 0.84, 0.62], dtype=np.float32)
        ray_add = ray_color[None, None, :] * (ray_pattern * ray_gain)[..., None]
        frame = self._screen_low(frame, ray_add, ray_gain)

        # ---- breathing bloom at the bright cloud gap ---------------------
        bloom_gain = 0.062 + 0.034 * math.sin(ph - 0.35)
        bloom_color = np.array([1.0, 0.80, 0.56], dtype=np.float32)
        bloom_add = bloom_color[None, None, :] * (self.bloom * bloom_gain)[..., None]
        frame = self._screen_low(frame, bloom_add, bloom_gain)

        # ---- finish ------------------------------------------------------
        frame *= self.vignette
        frame += self.dither
        np.clip(frame, 0.0, 1.0, out=frame)
        return frame

    def frame_u8(self, t: float) -> np.ndarray:
        frame = self.render_frame(t)
        # Small pre-encode lift keeps deep storm shadows from clipping in 4:2:0.
        np.clip(frame + 0.35 / 255.0, 0.0, 1.0, out=frame)
        return np.clip(frame * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------


def save_jpeg(rgb: np.ndarray, path: Path, quality: int = 94) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, quality=quality, subsampling=0, optimize=True)


def find_ffmpeg() -> str:
    env = os.environ.get("FFMPEG_BINARY")
    if env:
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise SystemExit("FFmpeg not found. Install ffmpeg or set FFMPEG_BINARY.") from exc


def encode_video(
    renderer: WallpaperRenderer,
    out_path: Path,
    cover_path: Path,
    preset: str,
    crf: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cover_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    W, H, fps = renderer.W, renderer.H, renderer.fps
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-profile:v",
        "high",
        "-level",
        "5.0",
        "-x264-params",
        "keyint=30:min-keyint=30:scenecut=0:bframes=2:ref=4",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        "-an",
        str(out_path),
    ]
    print(f"Encoding with: {ffmpeg}", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    start = time.time()
    try:
        for i in range(renderer.frames):
            t = i / renderer.frames
            rgb = renderer.frame_u8(t)
            if i == 0:
                save_jpeg(rgb, cover_path, quality=95)
            proc.stdin.write(rgb.tobytes())
            if (i + 1) % 30 == 0 or i == renderer.frames - 1:
                elapsed = time.time() - start
                rate = (i + 1) / elapsed if elapsed > 0 else 0.0
                print(
                    f"Frame {i + 1}/{renderer.frames}  ({elapsed:.1f}s, {rate:.2f} fps)",
                    flush=True,
                )
    finally:
        proc.stdin.close()
    code = proc.wait()
    if code != 0:
        raise SystemExit(f"FFmpeg failed with exit code {code}")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1_048_576:.2f} MiB)", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "assets" / "source.jpg", help="Portrait source image")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "storm-peak-wallpaper-1080x2400.mp4")
    parser.add_argument("--cover", type=Path, default=ROOT / "output" / "cover.jpg")
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=2400)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--preset", default="slow")
    parser.add_argument("--crf", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--stills",
        default="",
        help="Comma-separated loop positions (0 to 1). Writes JPG stills instead of a video.",
    )
    parser.add_argument("--stills-dir", type=Path, default=ROOT / "work" / "preview")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.source.exists():
        raise SystemExit(f"Source image not found: {args.source}")

    renderer = WallpaperRenderer(
        args.source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        seconds=args.seconds,
        seed=args.seed,
    )

    if args.stills:
        times = [float(part.strip()) for part in args.stills.split(",") if part.strip()]
        args.stills_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        for t in times:
            rgb = renderer.frame_u8(t)
            path = args.stills_dir / f"still_{t:0.3f}.jpg"
            save_jpeg(rgb, path, quality=93)
            print(f"Wrote {path}", flush=True)
        print(f"{len(times)} still(s) in {time.time() - start:.1f}s", flush=True)
        return 0

    encode_video(renderer, args.out, args.cover, args.preset, args.crf)
    return 0


if __name__ == "__main__":
    sys.exit(main())

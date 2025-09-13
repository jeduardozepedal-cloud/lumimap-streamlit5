#!/usr/bin/env python3
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    a = 0.055
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + a) / (1 + a)) ** 2.4)

def rgb_to_xyz(rgb_lin: np.ndarray) -> np.ndarray:
    H, W, _ = rgb_lin.shape
    resh = rgb_lin.reshape(-1, 3)
    xyz = resh @ SRGB_TO_XYZ.T
    return xyz.reshape(H, W, 3)

def compute_luminance_Y(xyz: np.ndarray) -> np.ndarray:
    return xyz[:, :, 1]

def apply_absolute_calibration(Y_rel, absolute=None, ref_box=None, scale=None):
    if absolute is not None and ref_box is not None:
        x0, y0, x1, y1 = ref_box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(Y_rel.shape[1], x1), min(Y_rel.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Invalid ref_box coordinates")
        patch = Y_rel[y0:y1, x0:x1]
        mean_rel = float(np.mean(patch))
        if mean_rel <= 1e-9:
            raise ValueError("Reference patch average is ~0; cannot calibrate")
        k = absolute / mean_rel
        return Y_rel * k, "cd/m^2", mean_rel
    elif scale is not None:
        return Y_rel * scale, "cd/m^2", None
    else:
        return Y_rel, "relative", None

def make_legend(min_val, max_val, units, height, cmap_name="turbo"):
    grad = np.linspace(0, 1, height).reshape(height, 1)
    cmap = plt.get_cmap(cmap_name)
    colors = (cmap(grad)[:, :, :3] * 255).astype(np.uint8)
    strip = Image.fromarray(np.repeat(colors, 40, axis=1), mode="RGB")
    draw = ImageDraw.Draw(strip)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=14)
    except:
        font = ImageFont.load_default()
    ticks = np.linspace(min_val, max_val, 7)
    for t in ticks:
        y = int((1 - (t - min_val) / (max_val - min_val + 1e-12)) * (height - 1))
        draw.line([(0, y), (strip.width, y)], fill=(0,0,0))
        label = f"{t:.2f}" if max_val - min_val < 10 else f"{t:.0f}"
        draw.text((5, max(0, y-7)), label, fill=(0,0,0), font=font)
    draw.text((5, 5), units, fill=(0,0,0), font=font)
    return strip

def colorize(Y, vmin, vmax, cmap_name="turbo"):
    Yc = np.clip((Y - vmin) / (vmax - vmin + 1e-12), 0, 1)
    cmap = plt.get_cmap(cmap_name)
    rgb = (cmap(Yc)[:, :, :3] * 255).astype(np.uint8)
    return rgb

def add_legend_to_image(rgb_img, legend_img, pad=8):
    h, w, _ = rgb_img.shape
    canvas = Image.new("RGB", (w + pad + legend_img.width, h), (255,255,255))
    canvas.paste(Image.fromarray(rgb_img), (0,0))
    canvas.paste(legend_img, (w + pad, 0))
    return canvas

def process_array(rgb, absolute=None, ref_box=None, scale=None, vmin=None, vmax=None, cmap="turbo"):
    lin = srgb_to_linear(rgb)
    xyz = rgb_to_xyz(lin)
    Yrel = compute_luminance_Y(xyz)
    Y, units, ref_mean_rel = apply_absolute_calibration(Yrel, absolute, ref_box, scale)
    if vmin is None: vmin = float(np.percentile(Y, 2.0))
    if vmax is None: vmax = float(np.percentile(Y, 98.0))
    if vmax <= vmin: vmax = vmin + 1e-6
    heat = colorize(Y, vmin, vmax, cmap_name=cmap)
    legend = make_legend(vmin, vmax, units, height=heat.shape[0], cmap_name=cmap)
    canvas = add_legend_to_image(heat, legend)
    return canvas, Y, units, vmin, vmax, ref_mean_rel

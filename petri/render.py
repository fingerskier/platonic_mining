"""Compact views of a dish for readers that cannot take in a raw grid."""

from __future__ import annotations

import struct
import zlib

import numpy as np

RAMP = " .:-=+*#%@"


def region(arr: np.ndarray, x: int = 0, y: int = 0, w: int | None = None,
           h: int | None = None) -> np.ndarray:
    H, W = arr.shape
    w = W if w is None else max(1, min(int(w), W))
    h = H if h is None else max(1, min(int(h), H))
    rows = (int(y) + np.arange(h)) % H
    cols = (int(x) + np.arange(w)) % W
    return arr[np.ix_(rows, cols)]


def downsample(a: np.ndarray, max_width: int) -> tuple[np.ndarray, int]:
    """Block-average so the result is at most max_width wide."""
    f = -(-a.shape[1] // max(1, int(max_width)))
    if f <= 1:
        return a, 1
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    if h == 0:
        return a[:, :w].reshape(a.shape[0], w // f, f).mean(axis=2), f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)), f


def ascii_view(a: np.ndarray, vmax: float | None = None, max_width: int = 64) -> str:
    a, factor = downsample(a, max_width)
    top = float(vmax) if vmax else float(a.max())
    top = top if top > 0 else 1.0
    levels = np.clip(a / top * (len(RAMP) - 1), 0, len(RAMP) - 1).round().astype(int)
    lines = ["".join(RAMP[v] for v in row) for row in levels]
    note = f"scale: ' '=0 .. '@'={top:g}; 1 char = {factor}x{factor} cells"
    return "\n".join([note, *lines])


def png(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array as a PNG."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in np.ascontiguousarray(rgb))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def image(channels: list[np.ndarray | None], tops: list[float | None],
          target: int = 384) -> bytes:
    """A PNG with up to three arrays as the red, green and blue channels."""
    shape = next(c.shape for c in channels if c is not None)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    for i, (c, top) in enumerate(zip(channels, tops)):
        if c is None:
            continue
        top = float(top) if top else float(c.max())
        rgb[..., i] = (np.clip(c / (top if top > 0 else 1.0), 0, 1) * 255).astype(np.uint8)
    scale = max(1, min(16, target // max(shape)))
    return png(rgb.repeat(scale, axis=0).repeat(scale, axis=1))

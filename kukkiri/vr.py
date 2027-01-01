from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

LAYOUTS, LENSES = ("sbs",), ("equirect", "fisheye")
THRESHOLD = 0.15
SAME = 0.5


def eye_size(frame_w: int) -> int:
    return frame_w // 2


def eye_bounds(box, frame_w: int) -> tuple[int, int]:
    n = eye_size(frame_w)
    return (0, n) if (box[0] + box[2]) / 2 < n else (n, 2 * n)


def detect_eyes(detector, frames: list, batch_size: int = 32, fisheye: bool = False) -> list[list]:
    from kukkiri.detector import Detection

    n = eye_size(frames[0].shape[1])
    left = detector.detect_frames([f[:, :n] for f in frames], batch_size=batch_size)
    right = detector.detect_frames([f[:, n : 2 * n] for f in frames], batch_size=batch_size)
    out = []
    for dl, dr in zip(left, right):
        dets = []
        for d, side in [(d, 0) for d in dl] + [(d, 1) for d in dr]:
            m = _beside(d.mask, side)
            x0, y0, x1, y1 = d.box
            dets.append(Detection((x0 + side * n, y0, x1 + side * n, y1), d.score, d.label, m))
        out.append(dets)
    if fisheye:
        for side in (0, 1):
            strips = [low_strip(f[:, side * n : (side + 1) * n]) for f in frames]
            for dets, found in zip(out, detector.detect_frames(strips, batch_size=batch_size)):
                for d in found:
                    b = strip_box_to_eye(d.box, n)
                    if b is not None:
                        m = _beside(strip_mask_to_eye(d.mask), side)
                        box = (b[0] + side * n, b[1], b[2] + side * n, b[3])
                        u0, v0, _ = _strip_origin(n)
                        fish = (d.box[0] + u0, d.box[1] + v0, d.box[2] + u0, d.box[3] + v0)
                        _keep_stronger(dets, Detection(box, d.score, d.label, m, fish))
    return out


def _beside(mask, side: int):
    if mask is None:
        return None
    z = np.zeros_like(mask)
    return np.concatenate([mask, z] if side == 0 else [z, mask], axis=1)


def _keep_stronger(dets: list, fd) -> None:
    def same(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return small > 0 and ix * iy >= SAME * small

    rivals = [d for d in dets if d.label == fd.label and not d.fisheye and same(d.box, fd.box)]
    if any(d.score >= fd.score for d in rivals):
        return
    for d in rivals:
        dets.remove(d)
    dets.append(fd)


def fisheye_share(track) -> float:
    return sum(f in track.fish_boxes for f in track.seen) / max(len(track.seen), 1)


def _strip_origin(n: int) -> tuple[int, int, int]:
    m = n // 2
    return n // 4, n // 2, m


_GRIDS: dict = {}


def low_strip(eye):
    import torch
    import torch.nn.functional as F

    n = eye.shape[0]
    key = (n, eye.device)
    if key not in _GRIDS:
        u0, v0, m = _strip_origin(n)
        t = np.arange(m) + 0.5
        gu, gv = np.meshgrid(u0 + t, v0 + t)
        x, y = fisheye_to_equirect(gu, gv, n)
        inside = np.hypot(gu - n / 2, gv - n / 2) <= n / 2
        grid = np.stack([x / n * 2 - 1, y / n * 2 - 1], -1).astype(np.float32)
        _GRIDS[key] = (torch.from_numpy(grid)[None].to(eye.device), torch.from_numpy(inside).to(eye.device))
    grid, inside = _GRIDS[key]
    out = F.grid_sample(eye.permute(2, 0, 1)[None].float(), grid, mode="bilinear", padding_mode="border",
                        align_corners=False)[0]
    return (out * inside).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()


def strip_box_to_eye(box, n: int):
    u0, v0, _ = _strip_origin(n)
    xs = np.linspace(box[0], box[2], 9) + u0
    ys = np.linspace(box[1], box[3], 9) + v0
    gu, gv = np.meshgrid(xs, ys)
    keep = np.hypot(gu - n / 2, gv - n / 2) <= n / 2
    if not keep.any():
        return None
    x, y = fisheye_to_equirect(gu[keep], gv[keep], n)
    x0, y0 = int(max(np.floor(x.min()), 0)), int(max(np.floor(y.min()), 0))
    x1, y1 = int(min(np.ceil(x.max()), n)), int(min(np.ceil(y.max()), n))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


MASK_SAMPLES = 4


@lru_cache(maxsize=4)
def _strip_cells(h: int, w: int):
    k = MASK_SAMPLES
    x, y = np.meshgrid((np.arange(w * k) + 0.5) / (w * k), (np.arange(h * k) + 0.5) / (h * k))
    u, v = equirect_to_fisheye(x, y, 1)
    col, row = np.floor((u - 0.25) * 2 * w).astype(int), np.floor((v - 0.5) * 2 * h).astype(int)
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    return row.clip(0, h - 1), col.clip(0, w - 1), inside


def strip_mask_to_eye(mask):
    if mask is None:
        return None
    h, w = mask.shape
    row, col, inside = _strip_cells(h, w)
    k = MASK_SAMPLES
    share = (mask[row, col] & inside).reshape(h, k, w, k).mean((1, 3))
    m = share >= 0.5
    if not m.any():
        m = share > 0
    return m if m.any() else None


def _xp(a):
    if isinstance(a, np.ndarray) or np.isscalar(a):
        return np
    import torch

    return torch


def equirect_to_fisheye(x, y, n: int):
    xp = _xp(x)
    lon = (x / n - 0.5) * math.pi
    lat = (0.5 - y / n) * math.pi
    dx, dy, dz = xp.cos(lat) * xp.sin(lon), xp.sin(lat), xp.cos(lat) * xp.cos(lon)
    theta = xp.arccos(xp.clip(dz, -1.0, 1.0))
    r = theta / (math.pi / 2) * (n / 2)
    phi = xp.arctan2(dy, dx)
    return n / 2 + r * xp.cos(phi), n / 2 - r * xp.sin(phi)


def fisheye_to_equirect(u, v, n: int):
    xp = _xp(u)
    px, py = u - n / 2, n / 2 - v
    theta = xp.hypot(px, py) / (n / 2) * (math.pi / 2)
    phi = xp.arctan2(py, px)
    dx, dy, dz = xp.sin(theta) * xp.cos(phi), xp.sin(theta) * xp.sin(phi), xp.cos(theta)
    lon = xp.arctan2(dx, dz)
    lat = xp.arcsin(xp.clip(dy, -1.0, 1.0))
    return (lon / math.pi + 0.5) * n, (0.5 - lat / math.pi) * n


def _eye_mask(mask, e0: int):
    g = mask.shape[1] // 2
    return mask[:, g:] if e0 else mask[:, :g]


def _mask_box(eye_mask, n: int):
    """The fisheye box around the set cells of an eye's mask, or None when it is empty."""
    ys, xs = np.nonzero(eye_mask)
    if not len(ys):
        return None
    gh, gw = eye_mask.shape
    x = np.concatenate([xs, xs + 1, xs, xs + 1]) * n / gw
    y = np.concatenate([ys, ys, ys + 1, ys + 1]) * n / gh
    u, v = equirect_to_fisheye(x, y, n)
    return (float(u.min()), float(v.min()), float(u.max()), float(v.max()))


def track_box(track, i: int, n: int):
    """A track's box in its eye's fisheye view. Frames found only in the eye view get it from their mask or box."""
    got = track.fish_boxes.get(i)
    if got is not None:
        return got
    x0, y0, x1, y1 = track.boxes[i]
    e0 = eye_bounds(track.boxes[i], 2 * n)[0]
    mask = track.masks.get(i)
    got = _mask_box(_eye_mask(mask, e0), n) if mask is not None else None
    if got is not None:
        return got
    gx, gy = np.meshgrid(np.linspace(x0 - e0, x1 - e0, 33), np.linspace(y0, y1, 33))
    u, v = equirect_to_fisheye(gx, gy, n)
    return (float(u.min()), float(v.min()), float(u.max()), float(v.max()))


def view_rect(view, n: int, e0: int = 0) -> tuple[int, int, int, int]:
    """The frame's rectangle around everything a square (u0, v0, side) of the fisheye view shows."""
    u0, v0, side = view
    gu, gv = np.meshgrid(np.linspace(u0, u0 + side, 65) - n / 2, np.linspace(v0, v0 + side, 65) - n / 2)
    k = np.minimum(1.0, n / 2 / np.maximum(np.hypot(gu, gv), 1e-9))
    x, y = fisheye_to_equirect(gu * k + n / 2, gv * k + n / 2, n)
    x0, y0, x1, y1 = x.min() - 2, y.min() - 2, x.max() + 2, y.max() + 2
    if u0 <= n / 2 <= u0 + side:
        if v0 + side >= n:
            x0, x1, y1 = 0, n, n
        if v0 <= 0:
            x0, x1, y0 = 0, n, 0
    return (e0 + max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0),
            e0 + min(int(math.ceil(x1)), n), min(int(math.ceil(y1)), n))


def to_canvas(frame, view, size: int, n: int, e0: int = 0):
    import torch
    import torch.nn.functional as F

    u0, v0, side = view
    m = max(size, int(math.ceil(side)))
    dev = frame.device if frame.is_cuda or not torch.cuda.is_available() else torch.device("cuda")
    t = (torch.arange(m, device=dev, dtype=torch.float64) + 0.5) / m * side
    gv, gu = torch.meshgrid(v0 + t, u0 + t, indexing="ij")
    x, y = fisheye_to_equirect(gu, gv, n)
    x = x.clamp(0, n - 1e-3) + e0
    y = y.clamp(0, frame.shape[0] - 1e-3)
    bx0, by0 = max(int(x.min()) - 2, e0), max(int(y.min()) - 2, 0)
    bx1, by1 = min(int(x.max()) + 3, e0 + n), min(int(y.max()) + 3, frame.shape[0])
    src = frame[by0:by1, bx0:bx1].to(dev).permute(2, 0, 1)[None].float()
    h, w = by1 - by0, bx1 - bx0
    grid = torch.stack([(x - bx0) / w * 2 - 1, (y - by0) / h * 2 - 1], -1).float()
    out = F.grid_sample(src, grid[None], mode="bicubic", padding_mode="border", align_corners=False)
    if m != size:
        out = F.interpolate(out, size=(size, size), mode="area")
    return out[0].round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0)


def _rect_in_fisheye(rect, n: int, device):
    import torch

    e0 = (rect[0] // n) * n
    xs = torch.arange(rect[0], rect[2], device=device, dtype=torch.float64) + 0.5 - e0
    ys = torch.arange(rect[1], rect[3], device=device, dtype=torch.float64) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return equirect_to_fisheye(gx, gy, n)


def from_canvas(canvas, rect, view, n: int):
    """The canvas back in the frame's rect, and where the canvas covers it (1 x h x w)."""
    import torch
    import torch.nn.functional as F

    u0, v0, side = view
    u, v = _rect_in_fisheye(rect, n, canvas.device)
    grid = torch.stack([(u - u0) / side * 2 - 1, (v - v0) / side * 2 - 1], -1).float()
    src = canvas.permute(2, 0, 1)[None].float()
    out = F.grid_sample(src, grid[None], mode="bicubic", padding_mode="border", align_corners=False)[0]
    return out, (grid.abs().amax(-1) <= 1)[None].to(out.dtype)


def _soft_mask(track, i: int, n: int, e0: int):
    """A track's blend mask drawn in the fisheye view, where the mosaic's blocks are all the same size: the mask, its
    left and top edge and the size of its cells."""
    import cv2

    from kukkiri.geometry import BLEND_GRID, mosaic_block

    b = mosaic_block(n)
    f = max(1, b // BLEND_GRID)
    mask = track.masks.get(i)
    if mask is not None:
        mask = _eye_mask(mask, e0)
        box = _mask_box(mask, n)
        if box is None:
            return None
    else:
        box = track_box(track, i, n)
    reach = b + (n / mask.shape[1] / 2 if mask is not None else 0)  # the mask's edge is only known to half a cell
    pad = reach + 3 * f
    u0, v0 = box[0] - pad, box[1] - pad
    w, h = (int(math.ceil((box[k + 2] - box[k] + 2 * pad) / f)) for k in (0, 1))
    u, v = np.meshgrid(u0 + (np.arange(w) + 0.5) * f, v0 + (np.arange(h) + 0.5) * f)
    if mask is None:
        m = (u >= box[0]) & (u <= box[2]) & (v >= box[1]) & (v <= box[3])
    else:
        gh, gw = mask.shape
        x, y = fisheye_to_equirect(u, v, n)
        col, row = (x / n * gw).astype(int).clip(0, gw - 1), (y / n * gh).astype(int).clip(0, gh - 1)
        m = mask[row, col] & (np.hypot(u - n / 2, v - n / 2) <= n / 2)
        ys, xs = np.nonzero(mask)
        cu, cv = equirect_to_fisheye((xs + 0.5) * n / gw, (ys + 0.5) * n / gh, n)
        m[((cv - v0) / f).astype(int).clip(0, h - 1), ((cu - u0) / f).astype(int).clip(0, w - 1)] = True
    r = max(1, math.ceil(reach / f))
    m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / (b / f), 0.0, 1.0).astype(np.float32), u0, v0, f


def blend_alpha(track, i: int, rect, n: int, device):
    import torch
    import torch.nn.functional as F

    soft = _soft_mask(track, i, n, (rect[0] // n) * n)
    if soft is None:
        return torch.zeros((1, rect[3] - rect[1], rect[2] - rect[0]), device=device)
    a, u0, v0, f = soft
    u, v = _rect_in_fisheye(rect, n, device)
    grid = torch.stack([(u - u0) / (a.shape[1] * f) * 2 - 1, (v - v0) / (a.shape[0] * f) * 2 - 1], -1).float()
    a = torch.from_numpy(a).to(device)[None, None]
    return F.grid_sample(a, grid[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]

import numpy as np
import torch

from kukkiri import vr
from kukkiri.detector import Detection
from kukkiri.geometry import build_clip_canvas_gpu, build_fixed_canvas_gpu, clip_window, fisheye_clip_view, frame_window
from kukkiri.streaming import _accumulate_job_gpu, _blend_frame_gpu
from kukkiri.tracker import GappedTracker, merge_regions


def test_fisheye_round_trip():
    n = 2048
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, n, 500), rng.uniform(0, n, 500)
    u, v = vr.equirect_to_fisheye(x, y, n)
    x2, y2 = vr.fisheye_to_equirect(u, v, n)
    assert np.abs(x2 - x).max() < 1e-6 and np.abs(y2 - y).max() < 1e-6
    assert np.allclose(vr.equirect_to_fisheye(np.array([n / 2]), np.array([n / 2]), n), [[n / 2], [n / 2]])
    assert np.allclose(vr.equirect_to_fisheye(np.array([0.0]), np.array([n / 2]), n), [[0.0], [n / 2]])


class _Eyes:

    def detect_frames(self, frames, batch_size=32):
        out = []
        for f in frames:
            h, w = f.shape[:2]
            m = np.zeros((4, 4), bool)
            m[1:3, 1:3] = True
            out.append([Detection((w // 4, h // 4, 3 * w // 4, 3 * h // 4), 0.5, 0, m)])
        return out


def test_detect_eyes_books_right_eye_in_frame_coordinates():
    frames = [np.zeros((100, 200, 3), np.uint8)]
    (dets,) = vr.detect_eyes(_Eyes(), frames)
    left, right = sorted(dets, key=lambda d: d.box[0])
    assert left.box == (25, 25, 75, 75) and right.box == (125, 25, 175, 75)
    assert left.mask.shape == right.mask.shape == (4, 8)
    assert left.mask[:, :4].any() and not left.mask[:, 4:].any()
    assert right.mask[:, 4:].any() and not right.mask[:, :4].any()


class _Track:
    def __init__(self, boxes, bounds=None):
        self.boxes, self.start = boxes, min(boxes)
        if bounds:
            self.bounds = bounds


def test_windows_stay_in_their_eye():
    hw = (2048, 4096)
    near_seam = {0: (1950, 1000, 2040, 1100)}
    for tr in (_Track(near_seam, (0, 2048)),):
        assert clip_window(tr, [0], hw)[2] <= 2048
        assert frame_window(tr, 0, hw, 512)[2] <= 2048
    right = {0: (2060, 1000, 2150, 1100)}
    tr = _Track(right, vr.eye_bounds(right[0], 4096))
    assert tr.bounds == (2048, 4096)
    assert clip_window(tr, [0], hw)[0] >= 2048 and frame_window(tr, 0, hw, 512)[0] >= 2048


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BOX = (100, 600, 200, 700)


def test_the_more_confident_view_keeps_a_mosaic():
    m = np.ones((4, 8), bool)
    eye = Detection((100, 100, 200, 200), 0.3, 0, m)
    dets = [eye]
    vr._keep_stronger(dets, Detection((110, 105, 205, 210), 0.6, 0, m, BOX))
    assert len(dets) == 1 and dets[0].fisheye
    dets = [Detection((100, 100, 200, 200), 0.7, 0, m)]
    vr._keep_stronger(dets, Detection((110, 105, 205, 210), 0.6, 0, m, BOX))
    assert len(dets) == 1 and not dets[0].fisheye
    vr._keep_stronger(dets, Detection((500, 500, 600, 600), 0.2, 0, m, BOX))
    assert len(dets) == 2


def _strip_det(n, g, box):
    m = np.zeros((g, g), bool)
    x0, y0, x1, y1 = (v * g // (n // 2) for v in box)
    m[y0:y1, x0:x1] = True
    return Detection(box, 0.9, 0, m)


class _Strips:
    """Finds nothing in the eyes and one mosaic in the right eye's fisheye strip."""

    def __init__(self, n, g, box):
        self.det, self.calls = _strip_det(n, g, box), 0

    def detect_frames(self, frames, batch_size=32):
        self.calls += 1
        return [[self.det] if self.calls % 4 == 0 else [] for _ in frames]


def test_a_fisheye_mask_lands_on_its_mosaic():
    n, g = 1024, 128
    det = _strip_det(n, g, (64, 128, 192, 320))
    m = vr.strip_mask_to_eye(det.mask)
    assert m.shape == det.mask.shape
    x, y = np.meshgrid((np.arange(g) + 0.5) * n / g, (np.arange(g) + 0.5) * n / g)
    u, v = vr.equirect_to_fisheye(x, y, n)
    u, v = u - n // 4, v - n // 2
    well_in = (u > 76) & (u < 180) & (v > 140) & (v < 308)
    near = (u > 52) & (u < 204) & (v > 116) & (v < 332)
    assert well_in.any() and m[well_in].all() and not m[~near].any()
    x0, y0, x1, y1 = vr.strip_box_to_eye(det.box, n)
    ys, xs = np.nonzero(m)
    cell = n // g
    assert xs.min() * cell >= x0 - cell and (xs.max() + 1) * cell <= x1 + cell
    assert ys.min() * cell >= y0 - cell and (ys.max() + 1) * cell <= y1 + cell


def test_tiny_and_empty_fisheye_masks():
    m = np.zeros((64, 64), bool)
    assert vr.strip_mask_to_eye(m) is None and vr.strip_mask_to_eye(None) is None
    m[10, 30] = True
    assert vr.strip_mask_to_eye(m).any()


def _fisheye_track(n, g, box, count=3):
    frames = [torch.zeros((n, 2 * n, 3), dtype=torch.uint8)]
    det, tk = _Strips(n, g, box), GappedTracker()
    for fi in range(count):
        (dets,) = vr.detect_eyes(det, frames, fisheye=True)
        assert len(dets) == 1 and dets[0].fisheye and dets[0].mask.shape == (g, 2 * g)
        assert not dets[0].mask[:, :g].any()
        tk.push(fi, dets)
    (tr,) = tk.active
    assert vr.fisheye_share(tr) == 1.0
    tr.fisheye = n
    return tr


def test_merged_detections_are_fisheye_only_when_all_are():
    m = np.ones((4, 8), bool)
    a, b = Detection((0, 0, 50, 50), 0.5, 0, m, (0, 0, 9, 9)), Detection((5, 5, 50, 50), 0.6, 0, m)
    assert merge_regions([a, b])[0].fisheye is None
    b.fisheye = (5, 5, 12, 12)
    assert merge_regions([a, b])[0].fisheye == (0, 0, 12, 12)


def test_a_gap_fills_in_the_fisheye_box():
    tk = GappedTracker()
    for fi, x in ((0, 0), (2, 10)):
        tk.push(fi, [Detection((x, 0, x + 100, 100), 0.9, 0, None, (x, 50, x + 20, 70))])
    assert tk.active[0].fish_boxes[1] == (5, 50, 25, 70)


def test_a_mosaic_at_the_bottom_gets_a_window_of_its_own_size():
    n = 1024
    for box in ((206, 75, 306, 175), (75, 225, 175, 325), (206, 400, 306, 500)):
        view = fisheye_clip_view(_fisheye_track(n, 128, box), [0, 1, 2], n)
        assert view[2] == 100 + 4 * 28
        assert view[0] <= box[0] + n // 4 and view[0] + view[2] >= box[2] + n // 4
        assert view[1] <= box[1] + n // 2 and view[1] + view[2] >= box[3] + n // 2


def test_a_view_rect_holds_all_the_view_shows():
    n = 1024
    gy, gx = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    u, v = vr.equirect_to_fisheye(gx, gy, n)
    for u0, v0, side in ((400, 400, 200), (400, 824, 200), (0, 400, 200), (150, 700, 230), (600, 760, 240), (400, 0, 200)):
        x0, y0, x1, y1 = vr.view_rect((u0, v0, side), n, n)
        ys, xs = np.nonzero((u >= u0) & (u <= u0 + side) & (v >= v0) & (v <= v0 + side))
        assert x0 - n <= xs.min() and xs.max() < x1 - n and y0 <= ys.min() and ys.max() < y1


def _paste(tr, n, build, size, frame):
    cc = build(tr, [0, 1, 2], [frame] * 3, size)
    acc, out = {}, frame.clone()
    _accumulate_job_gpu(tr, [0, 1, 2], {0: 1.0, 1: 1.0, 2: 1.0}, cc, torch.full_like(cc.crops, 200), 1, acc)
    _blend_frame_gpu(1, [tr], acc, out, (n, 2 * n))
    return out


def test_only_the_mosaic_is_replaced_and_all_of_it():
    n, size = 1024, 256
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    u, v = vr.equirect_to_fisheye(x, y, n)
    frame = torch.full((n, 2 * n, 3), 50, dtype=torch.uint8, device=DEVICE)
    for box in ((206, 75, 306, 175), (75, 225, 175, 325), (206, 400, 306, 500)):
        tr = _fisheye_track(n, 128, box)
        x0, y0, x1, y1 = box[0] + n // 4, box[1] + n // 2, box[2] + n // 4, box[3] + n // 2
        for build in (build_clip_canvas_gpu, build_fixed_canvas_gpu):
            out = _paste(tr, n, build, size, frame).cpu().numpy()[..., 0]
            assert (out[:, :n] == 50).all()
            eye = out[:, n:]
            inside = (u > x0) & (u < x1) & (v > y0) & (v < y1)
            far = (u < x0 - 45) | (u > x1 + 45) | (v < y0 - 45) | (v > y1 + 45)
            assert (eye[inside] > 185).all() and (eye[far] == 50).all()
            step = ~inside & ~far
            assert ((eye[step] > 60) & (eye[step] < 190)).any()


def test_overlapping_clips_with_different_windows_blend_without_a_hole():
    n, size = 1024, 256
    tr = _fisheye_track(n, 128, (206, 400, 306, 500), 4)
    tr.fish_boxes[0], tr.fish_boxes[3] = (380, 850, 560, 1012), (440, 900, 640, 1012)
    frame = torch.full((n, 2 * n, 3), 50, dtype=torch.uint8, device=DEVICE)
    acc, out, rects = {}, frame.clone(), set()
    for sp, wt in (([0, 1, 2], 0.4), ([1, 2, 3], 0.6)):
        cc = build_fixed_canvas_gpu(tr, sp, [frame] * 4, size)
        rects.add(cc.fish[0])
        _accumulate_job_gpu(tr, sp, {i: wt for i in sp}, cc, torch.full_like(cc.crops, 200), 1, acc)
    assert len(rects) == 2
    _blend_frame_gpu(1, [tr], acc, out, (n, 2 * n))
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    u, v = vr.equirect_to_fisheye(x, y, n)
    inside = (u > 462) & (u < 562) & (v > 912) & (v < 1012)
    assert (out.cpu().numpy()[:, n:, 0][inside] > 185).all()


class _Flipping:
    """A track whose fisheye flag the detector clears right after the restorer has read it."""

    def __init__(self, tr, n):
        self._tr, self._reads = tr, iter([n])

    def __getattr__(self, name):
        return getattr(self._tr, name)

    @property
    def fisheye(self):
        return next(self._reads, None)


def test_the_fisheye_flag_may_change_while_a_clip_is_cut_out():
    n = 1024
    tr = _fisheye_track(n, 128, (206, 400, 306, 500))
    frame = torch.full((n, 2 * n, 3), 50, dtype=torch.uint8, device=DEVICE)
    for build in (build_clip_canvas_gpu, build_fixed_canvas_gpu):
        cc = build(_Flipping(tr, n), [0, 1, 2], [frame] * 3, 256)
        assert cc.eye == n and len(cc.fish) == 3

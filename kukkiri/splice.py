"""In-place, journaled replacement of IDR-aligned AVC samples in a flat MP4."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path

import av

LIMIT = 512 << 20
INDEX_LIMIT = 64 << 20


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(f, pos, size):
    f.seek(pos)
    data = f.read(size)
    check(len(data) == size, "short read")
    return data


def boxes(data):
    pos = 0
    while pos < len(data):
        n, tag = struct.unpack_from(">I4s", data, pos)
        check(8 <= n <= len(data) - pos, "unsupported box size")
        yield tag, data[pos + 8 : pos + n]
        pos += n


def child(data, name):
    items = [v for k, v in boxes(data) if k == name]
    check(len(items) == 1, "expected one " + name.decode())
    return items[0]


def box(tag, data):
    return struct.pack(">I4s", len(data) + 8, tag) + data


def table(data, fmt):
    width = struct.calcsize(">" + fmt)
    check(
        data[:4] == bytes(4) and len(data) == 8 + width * int.from_bytes(data[4:8], "big"),
        "unsupported sample table",
    )
    return list(struct.iter_unpack(">" + fmt, data[8:]))


def pack(fmt, rows):
    packer = struct.Struct(">" + fmt)
    return struct.pack(">II", 0, len(rows)) + b"".join(packer.pack(*row) for row in rows)


class Track:
    def __init__(self, trak):
        self.trak = trak
        self.mdia = child(trak, b"mdia")
        self.kind = child(self.mdia, b"hdlr")[8:12]
        self.minf = child(self.mdia, b"minf")
        self.stbl = child(self.minf, b"stbl")
        tags = [k for k, _ in boxes(self.stbl)]
        self.video = self.kind == b"vide"
        if self.video:
            check(
                set(tags) <= set(b"stsd stts stss stsc stsz stco co64 ctts".split()),
                "unsupported video table",
            )
        sample = child(self.stbl, b"stsd")
        check(
            sample[:8] == struct.pack(">II", 0, 1) and sample[12:16] == (b"avc3" if self.video else b"mp4a"),
            "need avc3 video and AAC",
        )
        self.offset_tag = b"co64" if b"co64" in tags else b"stco"
        self.fmt = "Q" if self.offset_tag == b"co64" else "I"
        check(tags.count(b"stco") + tags.count(b"co64") == 1, "ambiguous offsets")
        self.offsets = [x for (x,) in table(child(self.stbl, self.offset_tag), self.fmt)]
        stsz = child(self.stbl, b"stsz")
        check(stsz[:8] == bytes(8) and len(stsz) <= 8000012, "expected variable sample sizes")
        self.sizes = [x for (x,) in table(stsz[4:], "I")]
        check(self.sizes and min(self.sizes) > 0, "empty samples")
        runs = table(child(self.stbl, b"stsc"), "III")
        check(runs and runs[0][0] == 1, "invalid chunk map")
        self.chunks = []
        start = 0
        for (first, n, desc), (stop, _, _) in zip(runs, runs[1:] + [(len(self.offsets) + 1, 0, 0)]):
            check(0 < first < stop <= len(self.offsets) + 1 and n and desc == 1, "unsupported chunk map")
            for i in range(first - 1, stop - 1):
                end = start + n
                check(end <= len(self.sizes), "invalid sample count")
                self.chunks.append((start, end, sum(self.sizes[start:end])))
                start = end
        check(start == len(self.sizes), "incomplete sample map")
        if self.video:
            self.sync = {i - 1 for (i,) in table(child(self.stbl, b"stss"), "I")}
            self.ctts = []
            if b"ctts" in tags:
                for count, delta in table(child(self.stbl, b"ctts"), "II"):
                    check(count and count <= start - len(self.ctts), "invalid composition offsets")
                    self.ctts.extend([delta] * count)
                check(len(self.ctts) == start, "incomplete composition offsets")
            else:
                self.ctts = [0] * start
            self.positions = {}
            for pos, (a, b, _) in zip(self.offsets, self.chunks):
                for i in range(a, b):
                    self.positions[pos] = i
                    pos += self.sizes[i]

    def build(self):
        updates = {self.offset_tag: pack(self.fmt, [(i,) for i in self.offsets])}
        if self.video:
            updates[b"stsz"] = bytes(4) + pack("I", [(i,) for i in self.sizes])
            updates[b"stss"] = pack("I", [(i + 1,) for i in sorted(self.sync)])
            if any(self.ctts):
                updates[b"ctts"] = pack(
                    "II", [(sum(1 for _ in g), k) for k, g in itertools.groupby(self.ctts)]
                )
        data = b"".join(box(k, updates.pop(k, v)) for k, v in boxes(self.stbl))
        data += b"".join(box(k, v) for k, v in updates.items())
        for parent, key in [(self.minf, b"stbl"), (self.mdia, b"minf"), (self.trak, b"mdia")]:
            data = b"".join(box(k, data if k == key else v) for k, v in boxes(parent))
        return data


class Movie:
    def __init__(self, f):
        self.size = f.seek(0, 2)
        pos = 0
        seen = []
        while pos < self.size:
            n, k = struct.unpack(">I4s", read(f, pos, 8))
            wide = n == 1
            if wide:
                n = int.from_bytes(read(f, pos + 8, 8), "big")
            check(
                8 <= n <= self.size - pos and k in (b"ftyp", b"free", b"mdat", b"moov"),
                "unsupported MP4 layout",
            )
            seen.append(k)
            if k == b"mdat":
                self.header = pos
                self.wide = wide
                self.begin = pos + (16 if wide else 8)
                self.end = pos + n
            if k == b"moov":
                check(not wide and n <= INDEX_LIMIT, "unsupported movie index")
                self.moov = read(f, pos + 8, n - 8)
            pos += n
        check(
            seen[-2:] == [b"mdat", b"moov"] and seen.count(b"moov") == seen.count(b"mdat") == 1,
            "need one mdat followed by a final moov",
        )
        self.tracks = [Track(v) for k, v in boxes(self.moov) if k == b"trak"]
        check(sorted(t.kind for t in self.tracks) == [b"soun", b"vide"], "need one video and one audio track")
        self.v = next(t for t in self.tracks if t.video)
        self.layout = sorted(
            (p, p + n, i, j)
            for i, t in enumerate(self.tracks)
            for j, (p, (_, _, n)) in enumerate(zip(t.offsets, t.chunks))
        )
        prev = self.begin
        for p, end, _, _ in self.layout:
            check(prev <= p < end <= self.end, "overlapping or external chunks")
            prev = end

    def index(self):
        tracks = iter(self.tracks)
        return box(
            b"moov",
            b"".join(box(k, next(tracks).build() if k == b"trak" else v) for k, v in boxes(self.moov)),
        )


def window(path, start, duration, clip=False):
    video = []
    audio = {}
    with av.open(str(path)) as f:
        check(
            len(f.streams) == 2 and len(f.streams.video) == len(f.streams.audio) == 1,
            "expected one video and one audio stream",
        )
        v = f.streams.video[0]
        a = f.streams.audio[0]
        c = v.codec_context
        check(
            c.name == "h264"
            and c.codec_tag == "avc3"
            and c.extradata[4] & 3 == 3
            and a.codec_context.name == "aac",
            "expected AVC3/AAC",
        )
        signature = (c.extradata, c.width, c.height, v.time_base, a.codec_context.extradata, a.time_base)
        if not clip:
            f.seek(max(0, int((start - 8) / v.time_base)), stream=v)
        total = 0
        for q in f.demux():
            if not q.size:
                continue
            total += q.size
            check(total <= LIMIT, "selection too large")
            check(q.pts is not None and q.dts is not None, "missing timestamp")
            if q.stream.index == v.index:
                if not clip and q.dts * q.time_base > start + duration + 8:
                    break
                video.append(q)
            else:
                h = hashlib.sha256(memoryview(q)).digest()
                audio[h] = None if h in audio else q.pts * a.time_base
        return video, audio, signature


def independent(q):
    if not q.is_keyframe:
        return False
    data = memoryview(q)
    types = set()
    pos = 0
    while pos < len(data):
        n = int.from_bytes(data[pos : pos + 4], "big")
        pos += 4
        check(0 < n <= len(data) - pos, "invalid AVC sample")
        types.add(data[pos] & 31)
        pos += n
    return {5, 7, 8} <= types


def align(target, clip, start, duration):
    check(
        math.isfinite(start) and math.isfinite(duration) and start >= 0 and duration > 0, "invalid interval"
    )
    old, a, fmt = window(target, start, duration)
    new, b, other = window(clip, start, duration, True)
    check(fmt == other and old and new, "incompatible streams")
    offsets = [a[k] - b[k] for k in a.keys() & b.keys() if a[k] is not None and b[k] is not None]
    check(len(offsets) >= 16 and len(set(offsets)) == 1, "no unique audio alignment")
    tick = fmt[3]
    shift = round(offsets[0] / tick)
    # MP4 edit lists can round audio starts to the nearest millisecond.
    lookup = {q.dts: i for i, q in enumerate(old)}
    check(len(lookup) == len(old), "duplicate DTS")
    first = min(lookup, key=lambda t: abs(t - new[0].dts - shift))
    check(abs(first - new[0].dts - shift) <= max(1, math.ceil(0.001 / tick)), "audio/video mismatch")
    shift = first - new[0].dts
    pairs = []
    for i, q in enumerate(new):
        j = lookup.get(q.dts + shift)
        if j is not None and independent(q) and independent(old[j]):
            pairs.append((i, j))
    end = first + sum(q.duration for q in new)
    if end in lookup and independent(old[lookup[end]]):
        pairs.append((len(new), lookup[end]))
    lo = round(start / tick)
    hi = round((start + duration) / tick)
    bounds = [(i, j) for i, j in pairs if lo <= old[j].dts <= hi]
    check(len(bounds) >= 2, "no complete shared IDR interval")
    i, j = bounds[0]
    m, n = bounds[-1]
    check(m - i == n - j and n > j, "frame counts differ")
    before, after = old[j:n], new[i:m]
    check(
        all(x.dts == y.dts + shift and x.duration == y.duration for x, y in zip(before, after))
        and sorted(x.pts for x in before) == sorted(y.pts + shift for y in after),
        "timestamps differ",
    )
    return before, after, dict(start=float(old[j].dts * tick), end=float(old[n].dts * tick), frames=n - j)


def plan(f, movie, before, after):
    v = movie.v
    a = v.positions[before[0].pos]
    b = a + len(after)
    for i, (x, y) in enumerate(zip(before, after), a):
        check(v.positions[x.pos] == i and x.size == v.sizes[i], "sample index mismatch")
        v.sizes[i] = y.size
        v.ctts[i] = y.pts - y.dts
        v.sync.discard(i)
        if y.is_keyframe:
            v.sync.add(i)

    # Consolidate adjacent video chunks with the interleaved audio between them.
    # Previously appended overflow may live in a separate physical range.
    spans = []
    for idx, (pos, end, t, j) in enumerate(movie.layout):
        tr = movie.tracks[t]
        first, last, _ = tr.chunks[j]
        if tr is v and first < b and last > a:
            if (
                spans
                and pos - spans[-1][1] < 65536
                and all(not movie.tracks[z[2]].video for z in movie.layout[spans[-1][3] + 1 : idx])
            ):
                spans[-1][1] = end
                spans[-1][3] = idx
            else:
                spans.append([pos, end, idx, idx])
    check(spans and sum(end - pos for pos, end, _, _ in spans) <= LIMIT, "oversized replacement range")
    changes = []
    extra = bytearray()
    for pos, end, left, right in spans:
        original = read(f, pos, end - pos)
        data = bytearray()
        overflow = False
        for p, q, t, j in movie.layout[left : right + 1]:
            tr = movie.tracks[t]
            start, stop, _ = tr.chunks[j]
            if tr is v:
                group = []
                for i in range(start, stop):
                    offset = before[i - a].pos if a <= i < b else None
                    if offset is None:
                        offset = p + sum(tr.sizes[start : min(i, a)]) if i < a else q - sum(tr.sizes[i:stop])
                        group.append(original[offset - pos : offset - pos + tr.sizes[i]])
                    else:
                        check(
                            original[offset - pos : offset - pos + before[i - a].size]
                            == bytes(before[i - a]),
                            "target changed",
                        )
                        group.append(bytes(after[i - a]))
                payload = b"".join(group)
            else:
                payload = original[p - pos : q - pos]
            if not overflow and len(data) + len(payload) <= len(original):
                tr.offsets[j] = pos + len(data)
                data.extend(payload)
            else:
                overflow = True
                tr.offsets[j] = movie.end + len(extra)
                extra.extend(payload)
        # Unreferenced padding contains no retired sample bytes.
        data.extend(bytes(len(original) - len(data)))
        changes.append((pos, original, bytes(data)))
    if extra:
        n = movie.end - movie.header + len(extra)
        check(movie.wide or n < 2**32, "32-bit mdat would overflow")
        pos = movie.header + (8 if movie.wide else 0)
        h = n.to_bytes(8 if movie.wide else 4, "big")
        changes.append((pos, read(f, pos, len(h)), h))
    tail = movie.index()
    check(len(tail) <= INDEX_LIMIT, "oversized new index")
    changes.append((movie.end, box(b"moov", movie.moov), bytes(extra) + tail))
    return changes, len(extra)


def sync(f):
    f.flush()
    os.fsync(f.fileno())


def sync_dir(directory):
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def version(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


@contextmanager
def locked(path):
    with path.open("r+b", buffering=0) as f:
        if os.name == "nt":
            import msvcrt

            f.seek(1 << 50)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f


def journal_for(path, folder):
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return folder / (key + ".undo")


def backup(path, folder, changes):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal = journal_for(path, folder)
    check(not journal.exists(), "pending recovery")
    info = dict(path=str(path), version=version(path), ranges=[(pos, len(old)) for pos, old, _ in changes])
    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        name = Path(tmp.name)
        try:

            def append(data):
                h.update(data)
                tmp.write(data)

            append(json.dumps(info).encode() + b"\n")
            for _, old, _ in changes:
                append(old)
            tmp.write(h.digest())
            sync(tmp)
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, journal)
        sync_dir(folder)
    finally:
        name.unlink(missing_ok=True)
    return journal


def write_at(f, pos, data):
    f.seek(pos)
    check(f.write(data) == len(data), "short write")


def restore(f, path, journal):
    data = journal.read_bytes()
    check(hashlib.sha256(data[:-32]).digest() == data[-32:], "damaged recovery journal")
    line, body = data[:-32].split(b"\n", 1)
    info = json.loads(line)
    check(
        Path(info["path"]) == path
        and version(path)[:2] == info["version"][:2]
        and os.path.samestat(os.fstat(f.fileno()), path.stat()),
        "recovery file identity changed",
    )
    offset = 0
    for pos, n in info["ranges"]:
        check(offset + n <= len(body), "incomplete backup")
        write_at(f, pos, body[offset : offset + n])
        offset += n
    f.truncate(info["version"][2])
    sync(f)
    offset = 0
    for pos, n in info["ranges"]:
        check(read(f, pos, n) == body[offset : offset + n], "recovery verification failed")
        offset += n
    journal.unlink()
    sync_dir(journal.parent)


def recover(journal):
    with journal.open("rb") as log:
        path = Path(json.loads(log.readline())["path"])
    check(journal == journal_for(path, journal.parent), "unexpected journal name")
    with locked(path) as f:
        restore(f, path, journal)
    return path


def validate(path, after, result):
    with av.open(str(path)) as source:
        v = source.streams.video[0]
        v.codec_context.options = {"err_detect": "explode"}
        first = round(result["start"] / v.time_base)
        last = round(result["end"] / v.time_base)
        source.seek(first + after[0].pts - after[0].dts, stream=v)
        times = []
        count = 0
        for packet in source.demux(v):
            if packet.size:
                if packet.dts < first:
                    continue
                if packet.dts < last:
                    check(
                        count < len(after) and bytes(packet) == bytes(after[count]),
                        "replaced payload mismatch",
                    )
                    count += 1
                elif packet.dts > last and independent(packet):
                    break
            for frame in packet.decode():
                check(not frame.is_corrupt, "decoder reported a corrupt frame")
                times.append(frame.pts)
        shift = first - after[0].dts
        check(
            count == len(after) and times[:count] == sorted(p.pts + shift for p in after),
            "replacement decoding or timing failed",
        )


def splice(target, clip, start, duration, folder, *, apply=False, expected=None):
    target = Path(target).resolve(strict=True)
    clip = Path(clip).resolve(strict=True)
    check(not target.samefile(clip), "target must differ from clip")
    check(clip.stat().st_size <= LIMIT, "clip exceeds 512 MiB")
    stamp = [version(target), version(clip)]
    if expected is not None:
        check(stamp == expected, "files changed since preview")
    check(not journal_for(target, folder).exists(), "pending recovery")
    before, after, result = align(target, clip, start, duration)
    with locked(target) if apply else target.open("rb") as f:
        movie = Movie(f)
        changes, extra = plan(f, movie, before, after)
        result.update(versions=stamp, appended=extra, written=sum(len(new) for _, _, new in changes))
        check([version(target), version(clip)] == stamp, "file changed during scan")
        if not apply:
            return result
        check(os.path.samestat(os.fstat(f.fileno()), target.stat()), "target was replaced")
        journal = backup(target, folder, changes)
        try:
            for pos, _, new in changes:
                write_at(f, pos, new)
            f.truncate(changes[-1][0] + len(changes[-1][2]))
            sync(f)
            for pos, _, new in changes:
                check(read(f, pos, len(new)) == new, "write verification failed")
            validate(target, after, result)
        except BaseException:
            restore(f, target, journal)
            raise
        journal.unlink()
        sync_dir(folder)
    return result

"""Conservative, packet-preserving repair for the truncated-source retry."""

import logging
import time
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack

import av


def require(ok, why):
    if not ok:
        raise ValueError(why)


def headers(data):
    """Convert MP4 avcC parameter sets to length-prefixed NAL units."""
    require(
        data and data[0] == 1 and data[4] & 3 == 3,
        "expected four-byte AVC sample lengths",
    )
    pos = 5
    result = bytearray()
    for mask in (31, 255):
        count = data[pos] & mask
        pos += 1
        require(count, "missing AVC parameter sets")
        for _ in range(count):
            size = int.from_bytes(data[pos : pos + 2], "big")
            pos += 2
            require(size and pos + size <= len(data), "invalid AVC parameter set")
            result += size.to_bytes(4, "big") + data[pos : pos + size]
            pos += size
    return bytes(result)


def inspect_packet(packet):
    data = memoryview(packet)
    pos = 0
    independent = False
    while pos < len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        pos += 4
        if not size or pos + size > len(data) or data[pos] & 128:
            # Only conceal demonstrable zero-fill damage, not arbitrary bitstream errors.
            require(bytes(data).find(bytes(32)) >= 0, "not zero-filled")
            return False, True
        independent |= data[pos] & 31 == 5
        pos += size
    return packet.is_keyframe and independent, False


def silence(codec):
    enc = av.CodecContext.create("aac", "w")
    enc.sample_rate = codec.sample_rate
    enc.layout = codec.layout.name
    enc.format = "fltp"
    frame = av.AudioFrame(format="fltp", layout=enc.layout.name, samples=1024)
    frame.sample_rate = enc.sample_rate
    for plane in frame.planes:
        plane.update(bytes(plane.buffer_size))
    packets = enc.encode(frame) + enc.encode(None)
    return bytes(packets[-1])


def encode_group(video, group, damaged):
    # Decode in DTS order and feed x264 in presentation order. Only retain
    # decoder reorder frames, never an entire uncompressed GOP.
    times = sorted(p.pts for p in group)
    require(len(set(times)) == len(times), "duplicate group PTS")
    dec = av.CodecContext.create("h264", "r")
    dec.extradata = video.codec_context.extradata
    dec.thread_count = 1
    # A missing reference can fail strict input decoding. Verify the output strictly instead.
    concealed = 0
    buf = BytesIO()
    with av.open(buf, "w", format="mp4") as tmp:
        stream = tmp.add_stream("libx264", rate=video.average_rate)
        stream.width = video.codec_context.width
        stream.height = video.codec_context.height
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "crf": "15",
            "preset": "veryfast",
            "bf": "0",
            "g": str(len(group) + 1),
            "sc_threshold": "0",
        }
        last = None
        index = 0

        def write(frame):
            nonlocal index
            require(frame is not None, "no preceding frame")
            frame.pts = index
            frame.time_base = 1 / video.average_rate
            frame.pict_type = 0
            tmp.mux(stream.encode(frame))
            index += 1

        # Reference loss can make the decoder return a late B-frame after
        # the next reference frame. Keep a bounded PTS reorder buffer.
        missing = {group[i].pts for i in damaged}
        pending = {}
        for i, packet in enumerate([*group, None]):
            if i in damaged:
                continue
            for frame in dec.decode(packet):
                require(frame.pts not in pending, "duplicate decoded PTS")
                pending[frame.pts] = frame
            while index < len(times):
                pts = times[index]
                if pts not in pending and pts not in missing and packet is not None:
                    break
                frame = pending.pop(pts, None)
                if frame is None or frame.is_corrupt:
                    write(last)
                    concealed += 1
                else:
                    write(frame)
                    last = frame
            require(len(pending) <= 32, "excessive frame reordering")
        require(not pending and index == len(times), "missing frames")
        tmp.mux(stream.encode(None))
    buf.seek(0)
    with av.open(buf) as repaired:
        v = repaired.streams.video[0]
        prefix = headers(v.codec_context.extradata)
        payloads = [bytes(p) for p in repaired.demux(v) if p.size]
    require(len(payloads) == len(group), "encoded frame count mismatch")
    payloads[0] = prefix + payloads[0]
    return payloads, times, concealed


def stamp(digest, packet):
    digest.update(pack(">qq", packet.pts, packet.dts))


def replace(packet, data, key, pts):
    new = av.Packet(data)
    new.time_base = packet.time_base
    new.pts, new.dts, new.duration = pts, packet.dts, packet.duration
    new.is_keyframe = key
    return new


def repair(src, dst):
    stats = Counter()
    with av.open(str(src)) as source, av.open(str(dst), "w", format="mp4") as out:
        require(
            len(source.streams.video) == 1
            and len(source.streams) == 1 + len(source.streams.audio),
            "unsupported tracks",
        )
        v = source.streams.video[0]
        require(
            v.average_rate
            and v.frames
            and v.time_base
            and v.codec_context.pix_fmt == "yuv420p"
            and v.codec_context.color_trc not in (16, 18)
            and v.codec_context.color_range != 2
            and (not v.sample_aspect_ratio or v.sample_aspect_ratio == 1),
            "unsupported video format",
        )
        original = headers(v.codec_context.extradata)
        require(v.codec_context.name == "h264", "expected H.264")
        tracks = {}
        digests = {}
        bases = {}
        for s in source.streams:
            c = s.codec_context
            if s.type == "audio":
                require(
                    c.name == "aac"
                    and c.profile == "LC"
                    and c.layout.name in ("mono", "stereo"),
                    "expected mono or stereo AAC-LC",
                )
            track = out.add_stream_from_template(s)
            track.metadata.update(s.metadata)
            track.disposition = s.disposition
            track.time_base = s.time_base
            tracks[s.index] = track
            bases[s.index] = s.time_base
            digests[s.index] = sha256()
        tracks[v.index].codec_context.codec_tag = "avc3"
        group, damaged, quiet = [], set(), {}
        restore_headers = False

        def emit(packet, idx):
            require(packet.pts >= packet.dts, "invalid packet timestamps")
            stamp(digests[idx], packet)
            packet.stream = tracks[idx]
            out.mux(packet)

        def flush():
            nonlocal restore_headers
            if not group:
                return
            if damaged:
                payloads, times, concealed = encode_group(v, group, damaged)
                stats.update(groups=1, encoded=len(group), concealed=concealed)
            for i, packet in enumerate(group):
                if damaged:
                    packet = replace(packet, payloads[i], i == 0, times[i])
                elif i == 0 and restore_headers:
                    packet = replace(packet, original + bytes(packet), True, packet.pts)
                emit(packet, v.index)
            restore_headers = bool(damaged)
            group.clear()
            damaged.clear()

        for packet in source.demux():
            if not packet.size:
                continue
            idx = packet.stream.index
            if idx != v.index:
                if not any(memoryview(packet)):
                    c = packet.stream.codec_context
                    if idx not in quiet:
                        quiet[idx] = silence(c)
                    packet = replace(packet, quiet[idx], packet.is_keyframe, packet.pts)
                    stats["silenced"] += 1
                emit(packet, idx)
                continue
            independent, bad = inspect_packet(packet)
            if independent:
                flush()
            require(independent or group, "missing initial IDR")
            require(len(group) < 1800, "too many frames between IDRs")
            if bad:
                damaged.add(len(group))
            group.append(packet)
        flush()
        require(stats["groups"], "no repairable damage")
        expected = v.frames

    # Do not hand a partially repaired or retimed file to the GPU retry.
    with av.open(str(dst)) as result:
        actual = {s.index: sha256() for s in result.streams}
        frames = 0
        for s in result.streams:
            require(s.time_base == bases[s.index], "time base changed")
            s.codec_context.options = {"err_detect": "explode"}
        for packet in result.demux():
            if packet.size:
                stamp(actual[packet.stream.index], packet)
            for frame in packet.decode():
                require(not frame.is_corrupt, "corrupt decoded frame")
                frames += packet.stream.type == "video"
        require(
            frames == expected
            and actual.keys() == digests.keys()
            and all(actual[i].digest() == h.digest() for i, h in digests.items()),
            "frame count or timestamps changed",
        )
    return stats


def retry(video: Path, out_dir: Path) -> Path | None:
    """Leave unsupported sources on the existing FFmpeg repair path."""
    path = out_dir / "local-repair.mp4"
    logger = logging.getLogger(__name__)
    start = time.monotonic()
    try:
        stats = repair(video, path)
    except Exception as exc:
        path.unlink(missing_ok=True)
        logger.info("local repair unavailable (%s), trying FFmpeg", exc)
        return None
    logger.warning(
        "re-encoded %d groups, held %d frames and silenced %d audio packets in %.1f s",
        stats["groups"],
        stats["concealed"],
        stats["silenced"],
        time.monotonic() - start,
    )
    return path

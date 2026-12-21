"""Copy unchanged IDR groups, encoding only groups that contain a restored frame."""

import logging
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def require(ok, why):
    if not ok:
        raise ValueError("smart render - " + why)


def headers(codec, data):
    """Read the parameter sets from avcC or hvcC, using 4-byte sample lengths."""
    hevc = codec == "hevc"
    require(
        data and data[0] == 1 and data[21 if hevc else 4] & 3 == 3,
        "unsupported sample format",
    )
    pos = 23 if hevc else 5
    result = bytearray()
    for group in range(data[22] if hevc else 2):
        if hevc:
            keep = data[pos] & 63 in (32, 33, 34)
            count = int.from_bytes(data[pos + 1 : pos + 3], "big")
            pos += 3
        else:
            keep = True
            count = data[pos] & (255 if group else 31)
            pos += 1
        for _ in range(count):
            size = int.from_bytes(data[pos : pos + 2], "big")
            pos += 2
            require(size and pos + size <= len(data), "invalid parameter set")
            if keep:
                result += size.to_bytes(4, "big") + data[pos : pos + size]
            pos += size
    require(result, "missing parameter sets")
    return bytes(result)


def idr(codec, p):
    if not p.is_keyframe:
        return False
    data = bytes(p)
    i = 0
    while i + 4 < len(data):
        size = int.from_bytes(data[i : i + 4], "big")
        require(size and i + 4 + size <= len(data), "invalid video packet")
        kind = data[i + 4]
        if kind & 31 == 5 if codec == "h264" else (kind >> 1) & 63 in (19, 20):
            return True
        i += 4 + size
    return False


def check(v):
    c = v.codec_context
    require(
        c.name in ("h264", "hevc") and c.pix_fmt == "yuv420p",
        "expected 8-bit AVC or HEVC 4:2:0",
    )
    require(v.average_rate and v.frames and v.time_base, "missing frame count or rate")
    require(
        not v.sample_aspect_ratio or v.sample_aspect_ratio == 1,
        "expected square pixels",
    )
    require(
        c.color_trc not in (16, 18) and c.color_range != 2,
        "unsupported HDR or full-range video",
    )
    return headers(c.name, c.extradata)


class SmartOutput:
    def __init__(
        self,
        src,
        dst,
        fps,
        duration_s,
        *,
        ffmpeg="ffmpeg",
        size=None,
        rotation=0,
        live_dir=None,
        subtitles=None,
        text_subtitle_codecs=("mov_text",),
        **kwargs,
    ):
        import av

        self.av = av
        self.ffmpeg = ffmpeg
        self.dst = Path(dst)
        require(Path(src).resolve() != self.dst.resolve(), "output must differ from input")
        with ExitStack() as files:
            self.tmp = (
                Path(files.enter_context(TemporaryDirectory(prefix="smart-")))
                / "group.mp4"
            )
            self.src = files.enter_context(av.open(str(src)))
            require(
                len(self.src.streams.video) == 1 and not rotation and not live_dir,
                "expected a single unrotated video without live playback",
            )
            v = self.v = self.src.streams.video[0]
            self.original = check(v)
            self.codec = v.codec_context.name
            self.rate = v.average_rate
            require(
                size == (v.codec_context.width, v.codec_context.height),
                "cannot resize during smart render",
            )
            self.subtitle_input, tracks = (None, ())
            if subtitles:
                self.subtitle_input, tracks = self.prepare_subtitles(
                    files, src, subtitles, text_subtitle_codecs
                )
            staging = files.enter_context(TemporaryDirectory(prefix="smart-out-", dir=self.dst.parent))
            self.partial = Path(staging) / "output.mp4"
            self.out = files.enter_context(av.open(str(self.partial), "w", format="mp4"))
            if kwargs.get("comment"):
                self.out.metadata["comment"] = kwargs["comment"]
            self.vo = self.out.add_stream_from_template(v)
            self.vo.codec_context.codec_tag = "avc3" if self.codec == "h264" else "hev1"
            self.vo.time_base = v.time_base
            self.audio = {
                s.index: self.out.add_stream_from_template(s)
                for s in self.src.streams.audio
            }
            self.subtitles = {}
            for source, template in tracks:
                track = self.out.add_stream_from_template(template)
                track.time_base = template.time_base
                track.metadata.update(source.metadata)
                track.disposition = source.disposition
                self.subtitles[template.index] = track
            self.files = files.pop_all()
        self.encoder = None
        self.expected = v.frames
        self.groups = self.read_groups()
        self.group = None
        self.last_pts = self.last_dts = None
        self.changed = set()
        self.n = self.copied = self.encoded = 0
        self.restore_headers = False
        self.closed = False
        self.quality = "same"

    def prepare_subtitles(self, files, src, subtitles, text_subtitle_codecs):
        source = (
            self.src
            if Path(subtitles) == Path(src)
            else files.enter_context(self.av.open(str(subtitles)))
        )
        tracks = [
            s
            for s in source.streams.subtitles
            if s.codec_context
            and s.codec_context.codec.canonical_name in text_subtitle_codecs
        ]
        converters = [
            i for i, s in enumerate(tracks) if s.codec_context.name != "mov_text"
        ]
        if not converters:
            return source, zip(tracks, tracks)

        # Convert only the selected subtitle streams. Video and audio keep their
        # original packets and clocks in the main muxer.
        directory = files.enter_context(
            TemporaryDirectory(prefix="smart-subtitles-", dir=self.dst.parent)
        )
        staging = Path(directory) / "subtitles.mp4"
        cmd = [self.ffmpeg, "-nostdin", "-v", "error", "-copyts", "-i", str(subtitles)]
        for track in tracks:
            cmd += ["-map", f"0:{track.index}"]
        cmd += ["-c:s", "copy", "-disposition:s", "+0"]
        for i in converters:
            cmd += [f"-c:s:{i}", "mov_text"]
        subprocess.run(
            [*cmd, "-avoid_negative_ts", "disabled", str(staging)], check=True
        )
        converted = files.enter_context(self.av.open(str(staging)))
        require(
            len(converted.streams.subtitles) == len(tracks), "subtitle count changed"
        )
        return converted, zip(tracks, converted.streams.subtitles)

    def read_groups(self):
        packets = []
        source = self.src.demux()
        if self.subtitles and self.subtitle_input is not self.src:
            from heapq import merge

            subtitles = (
                p
                for p in self.subtitle_input.demux()
                if p.size and p.stream.index in self.subtitles
            )

            def decode_time(p):
                return (p.dts if p.dts is not None else (p.pts or 0)) * p.time_base

            source = merge((p for p in source if p.size), subtitles, key=decode_time)
        for p in source:
            if not p.size:
                continue
            if (
                p.stream.container is self.subtitle_input
                and p.stream.index in self.subtitles
            ):
                p.stream = self.subtitles[p.stream.index]
                self.out.mux(p)
            elif p.stream.index in self.audio:
                p.stream = self.audio[p.stream.index]
                self.out.mux(p)
            elif p.stream.index == self.v.index:
                if idr(self.codec, p):
                    if packets:
                        yield packets
                    packets = []
                require(packets or idr(self.codec, p), "missing initial IDR")
                require(p.pts is not None and p.dts is not None, "missing timestamps")
                packets.append(p)
                require(len(packets) <= 1800, "more than 1800 frames between IDRs")
        if packets:
            yield packets

    def start_group(self):
        self.group = next(self.groups, None)
        require(self.group, "unexpected frame count")
        self.times = sorted(p.pts for p in self.group)
        # Decode order supplies DTS. Display order supplies PTS, including ties
        # and gaps. Never derive full-file timestamps from the mean frame rate.
        require(
            self.last_pts is None or self.times[0] >= self.last_pts,
            "presentation time moves backwards between groups",
        )
        for i, p in enumerate(self.group):
            require(
                self.last_dts is None or p.dts > self.last_dts,
                "non-increasing video DTS",
            )
            self.last_dts = p.dts
        self.last_pts = self.times[-1]
        self.i = 0

    def begin_encode(self):
        v = self.v
        h264 = self.codec == "h264"
        crf = {"higher": "14", "same": "17", "smaller": "21"}[self.quality]
        args = [
            self.ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{v.codec_context.width}x{v.codec_context.height}",
            "-framerate",
            str(self.rate),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264" if h264 else "libx265",
            "-preset",
            "veryfast",
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-g",
            str(len(self.group) + 1),
        ]
        if not h264:
            args += ["-x265-params", "log-level=error:open-gop=0:bframes=0"]
        self.encoder = subprocess.Popen([*args, str(self.tmp)], stdin=subprocess.PIPE)
        if self.i:
            decoder = self.av.CodecContext.create(self.codec, "r")
            decoder.extradata = v.codec_context.extradata
            written = 0
            for p in [*self.group, None]:
                for f in decoder.decode(p):
                    require(f.pts == self.times[written], "invalid group decode order")
                    self.encoder.stdin.write(f.to_ndarray(format="bgr24").tobytes())
                    written += 1
                    if written == self.i:
                        return
            require(False, "missing prefix frames")

    def write(self, frame):
        if self.group is None:
            self.start_group()
        if self.n in self.changed and self.encoder is None:
            self.begin_encode()
        if self.encoder:
            shape = (self.v.codec_context.height, self.v.codec_context.width, 3)

            if hasattr(frame, "detach"):
                frame = frame.detach().cpu().numpy()
            require(
                frame.shape == shape and str(frame.dtype) == "uint8",
                "expected uint8 BGR",
            )
            self.encoder.stdin.write(frame.tobytes())
        self.i += 1
        self.n += 1
        if self.i == len(self.group):
            self.finish_group()

    def finish_group(self):
        cached = None
        if self.encoder:
            self.encoder.stdin.close()
            require(self.encoder.wait() == 0, "group encoding failed")
            self.encoder = None
            cached = self.tmp
        if cached is not None:
            with self.av.open(str(cached)) as encoded:
                s = encoded.streams.video[0]
                head = headers(self.codec, s.codec_context.extradata)
                packets = [p for p in encoded.demux(s) if p.size]
                require(
                    len(packets) == len(self.group) and idr(self.codec, packets[0]),
                    "invalid encoded group length or initial frame",
                )
                require(all(p.pts == p.dts for p in packets), "unexpected B frames")
                for i, p in enumerate(packets):
                    self.emit(p, self.group[i], self.times[i], head if not i else b"")
            self.encoded += len(self.group)
            self.restore_headers = True
        else:
            for i, p in enumerate(self.group):
                self.emit(
                    p,
                    p,
                    p.pts,
                    self.original if not i and self.restore_headers else b"",
                )
            self.copied += len(self.group)
            self.restore_headers = False

        if cached is not None:
            self.tmp.unlink()
        self.group = None

    def emit(self, p, timing, pts, prefix):
        require(pts >= timing.dts, "presentation precedes decoding")
        out = self.av.Packet(prefix + bytes(p)) if prefix else p
        out.is_keyframe = p.is_keyframe
        out.pts = pts
        out.dts = timing.dts
        out.duration = timing.duration
        out.time_base = self.v.time_base
        out.stream = self.vo
        self.out.mux(out)

    def close(self):
        if self.closed:
            return
        require(
            not self.group
            and self.n == self.expected
            and next(self.groups, None) is None,
            "frame count mismatch",
        )
        self.out.close()
        self.partial.replace(self.dst)
        self.files.close()
        self.closed = True
        logging.getLogger(__name__).info(
            "smart render copied %d and encoded %d frames", self.copied, self.encoded
        )

    def kill(self):
        if self.encoder:
            self.encoder.kill()
            self.encoder.wait()
            self.encoder.stdin.close()
        self.files.close()

    def failure(self):
        return None

    def new_files(self):
        return []

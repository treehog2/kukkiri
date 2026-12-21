import subprocess as sp
import tempfile
import unittest
from pathlib import Path

from kukkiri import smart_render as smart


class Smart(unittest.TestCase):
    def render(self, codec):
        import av

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "source.mp4"
            dst = Path(d) / "out.mp4"
            opts = (
                ["-x265-params", "log-level=error:open-gop=0"]
                if codec == "hevc"
                else []
            )
            sp.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x180:rate=24",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=300",
                    "-t",
                    "4",
                    "-c:v",
                    "libx265" if codec == "hevc" else "libx264",
                    "-g",
                    "24",
                    *opts,
                    "-c:a",
                    "aac",
                    str(src),
                ],
                check=True,
            )
            output = smart.SmartOutput(src, dst, 24, 4, size=(320, 180))
            with av.open(str(src)) as c:
                for i, f in enumerate(c.decode(video=0)):
                    b = f.to_ndarray(format="bgr24")
                    if i == 36:
                        output.changed.add(i)
                        b[:100, :100] = 240
                    output.write(b)
            output.close()
            self.assertEqual((output.copied, output.encoded), (72, 24))

            def read(file):
                with av.open(str(file)) as c:
                    return [
                        (f.pts * f.time_base, f.to_ndarray().tobytes())
                        for f in c.decode(video=0)
                    ]

            a, b = read(src), read(dst)
            self.assertEqual(len(a), len(b))
            self.assertEqual([x[0] for x in a], [x[0] for x in b])
            self.assertNotEqual(a[36][1], b[36][1])
            for i in list(range(24)) + list(range(48, 96)):
                self.assertTrue(a[i] == b[i], i)

            def packets(file, kind):
                with av.open(str(file)) as c:
                    return [
                        (p.pts * p.time_base, bytes(p))
                        for p in c.demux(getattr(c.streams, kind)[0])
                        if p.size
                    ]

            self.assertTrue(packets(src, "audio") == packets(dst, "audio"))
            x, y = packets(src, "video"), packets(dst, "video")
            for i in list(range(24)) + list(range(48, 96)):
                self.assertTrue(y[i][1].endswith(x[i][1]), i)

    def test_avc(self):
        self.render("h264")

    def test_hevc(self):
        self.render("hevc")


class SubtitleTracks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / "video.mp4"
        self.cues = [
            "1\n00:00:00,321 --> 00:00:00,764\nHello\n\n2\n00:00:01,211 --> 00:00:01,444\nWorld",
            "1\n00:00:00,532 --> 00:00:00,811\nこんにちは\n\n2\n00:00:01,413 --> 00:00:01,798\n世界",
        ]
        self.files = [self.root / "english.srt", self.root / "japanese.srt"]
        for path, cue in zip(self.files, self.cues):
            path.write_text(cue + "\n", encoding="utf-8")
        self.ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=24:duration=2",
            "-c:v",
            "libx264",
            "-g",
            "24",
            self.video,
        )

    def ffmpeg(self, *args):
        return sp.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", *map(str, args)], encoding="utf-8"
        )

    def render(self, src, dst, **kwargs):
        import av

        output = smart.SmartOutput(src, dst, 24, 2, size=(96, 64), **kwargs)
        output.changed.add(31)
        with av.open(src) as inp:
            for i, frame in enumerate(inp.decode(video=0)):
                pix = frame.to_ndarray(format="bgr24")
                if i == 31:
                    pix[:20, :20] = 240
                output.write(pix)
        output.close()

    def verify_tracks(self, path):
        import av

        with av.open(path) as movie:
            tracks = movie.streams.subtitles
            self.assertEqual(
                [s.codec_context.name for s in tracks], ["mov_text", "mov_text"]
            )
            self.assertEqual([s.metadata["language"] for s in tracks], ["eng", "jpn"])
            self.assertEqual(
                [bool(s.disposition & s.disposition.default) for s in tracks],
                [False, True],
            )
        for i, cue in enumerate(self.cues):
            self.assertEqual(
                self.ffmpeg("-i", path, "-map", f"0:s:{i}", "-f", "srt", "-").strip(),
                cue,
            )

    def test_embedded_tracks_are_preserved_without_changing_video(self):
        import av

        source, result, plain = [
            self.root / name for name in ("source.mp4", "result.mp4", "plain.mp4")
        ]
        self.ffmpeg(
            "-i",
            self.video,
            "-i",
            self.files[0],
            "-i",
            self.files[1],
            "-map",
            "0:v",
            "-map",
            "1:s",
            "-map",
            "2:s",
            "-c:v",
            "copy",
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:s:1",
            "language=jpn",
            "-disposition:s:0",
            "0",
            "-disposition:s:1",
            "default",
            source,
        )
        self.render(source, result, subtitles=source)
        self.render(source, plain)
        self.verify_tracks(result)

        def video(path):
            with av.open(path) as movie:
                return [
                    (f.pts * f.time_base, f.to_ndarray().tobytes())
                    for f in movie.decode(video=0)
                ]

        self.assertEqual(video(result), video(plain))

    def test_convert_text_tracks_and_skip_graphic_track(self):
        import struct

        import av

        pattern = self.root / "graphics.sup"

        def segment(pts, kind, body):
            return b"PG" + struct.pack(">IIBH", pts, 0, kind, len(body)) + body

        composition = struct.pack(">HHBHBBBB", 96, 64, 0x10, 0, 0x80, 0, 0, 0)
        pattern.write_bytes(
            segment(54000, 0x16, composition) + segment(54000, 0x80, b"")
        )
        subtitles = self.root / "source.mkv"
        result = self.root / "result.mp4"
        self.ffmpeg(
            "-i",
            self.files[0],
            "-i",
            self.files[1],
            "-i",
            pattern,
            "-map",
            "0:s",
            "-map",
            "1:s",
            "-map",
            "2:s",
            "-c:s",
            "copy",
            "-c:s:1",
            "ass",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:s:1",
            "language=jpn",
            "-disposition:s:0",
            "0",
            "-disposition:s:1",
            "default",
            "-disposition:s:2",
            "0",
            subtitles,
        )
        with av.open(subtitles) as movie:
            self.assertEqual(
                [s.codec_context.codec.canonical_name for s in movie.streams.subtitles],
                ["subrip", "ass", "hdmv_pgs_subtitle"],
            )
        self.render(
            self.video,
            result,
            subtitles=subtitles,
            text_subtitle_codecs={"mov_text", "subrip", "ass"},
        )
        self.verify_tracks(result)


class SourceTiming(unittest.TestCase):
    def test_original_clock(self):
        from fractions import Fraction

        import av

        with tempfile.TemporaryDirectory() as d:
            base, src, dst = [
                Path(d) / (s + ".mp4") for s in ("base", "source", "result")
            ]
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=96x64:rate=30",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=300",
                    "-t",
                    "2",
                    "-c:v",
                    "libx264",
                    "-g",
                    "20",
                    "-bf",
                    "0",
                    "-video_track_timescale",
                    "90000",
                    "-c:a",
                    "aac",
                    str(base),
                ],
                check=True,
            )
            with av.open(str(base)) as inp, av.open(str(src), "w") as out:
                streams = {
                    s.index: out.add_stream_from_template(s) for s in inp.streams
                }
                i = 0
                for p in inp.demux():
                    if not p.size:
                        continue
                    if p.stream.type == "video":
                        p.dts = i * 3000 + (13170 if i >= 30 else 0)
                        p.pts = p.dts + (
                            0 if i == 59 else 3000 if i == 58 else 2970 + 90 * (i % 2)
                        )
                        i += 1
                    p.stream = streams[p.stream.index]
                    out.mux(p)
            with av.open(str(src)) as c:
                v = c.streams.video[0]
                self.assertEqual(v.start_time * v.time_base, Fraction(33, 1000))
                self.assertNotAlmostEqual(float(v.average_rate), 30, places=2)
                result = smart.SmartOutput(src, dst, 30, 2, size=(96, 64))
                result.changed.update([26, 41])
                for f in c.decode(video=0):
                    result.write(f.to_ndarray(format="bgr24"))
                result.close()
                self.assertEqual((result.copied, result.encoded), (20, 40))

            def clock(path, kind):
                with av.open(str(path)) as c:
                    return [
                        (
                            p.pts * p.time_base,
                            p.dts * p.time_base,
                            p.duration * p.time_base,
                            bytes(p) if kind == "audio" else None,
                        )
                        for p in c.demux(getattr(c.streams, kind)[0])
                        if p.size
                    ]

            video = clock(src, "video")
            self.assertEqual(video[-2][0], video[-1][0])
            self.assertGreater(video[30][0] - video[29][0], 0.17)
            self.assertEqual(video, clock(dst, "video"))
            self.assertEqual(clock(src, "audio"), clock(dst, "audio"))

    def test_invalid_order(self):
        from types import SimpleNamespace as Packet

        for pts, dts in [(99, 91), (101, 90)]:
            out = smart.SmartOutput.__new__(smart.SmartOutput)
            out.n = 1
            out.last_pts, out.last_dts = 100, 90
            out.groups = iter([[Packet(pts=pts, dts=dts)]])
            with self.assertRaises(ValueError):
                out.start_group()

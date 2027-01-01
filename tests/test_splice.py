import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av

from kukkiri import splice


def fixtures(root):
    for name, crf in [("full", 32), ("high", 17), ("low", 43)]:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=12",
                "-f",
                "lavfi",
                "-i",
                "anoisesrc=duration=12:sample_rate=48000:seed=7",
                "-c:v",
                "libx264",
                "-tag:v",
                "avc3",
                "-crf",
                str(crf),
                "-x264-params",
                "repeat-headers=1:keyint=60:min-keyint=60:scenecut=0:bframes=0",
                "-c:a",
                "aac",
                str(root / (name + ".mp4")),
            ],
            check=True,
        )
        if name == "full":
            continue
        with (
            av.open(str(root / "full.mp4")) as template,
            av.open(str(root / (name + ".mp4"))) as src,
            av.open(str(root / (name + "-clip.mp4")), "w") as out,
        ):
            tracks = [out.add_stream_from_template(s) for s in template.streams]
            tracks[0].codec_context.codec_tag = "avc3"
            for q in src.demux():
                if not q.size or not 2 <= q.dts * q.time_base < 8:
                    continue
                q.dts -= int(2 / q.time_base)
                q.pts -= int(2 / q.time_base)
                q.stream = tracks[q.stream.index]
                out.mux(q)


def contents(path):
    with av.open(str(path)) as f:
        streams = [[], []]
        for q in f.demux():
            if q.size:
                streams[q.stream.index].append((q.pts, q.dts, q.duration, bytes(q)))
        return streams


class Replace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        fixtures(cls.root)
        cls.original = cls.root / "full.mp4"

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.file = self.root / "target.mp4"
        shutil.copyfile(self.original, self.file)
        self.high = self.root / "high-clip.mp4"
        self.low = self.root / "low-clip.mp4"

    def run_edit(self, clip, **kwargs):
        return splice.splice(self.file, clip, 4, 4, self.root, apply=True, **kwargs)

    def test_growth_and_reuse(self):
        old, audio = contents(self.file)
        for clip in (self.high, self.low):
            stats = self.run_edit(clip)
            self.assertEqual(stats["frames"], 120)
            if clip == self.high:
                self.assertGreater(stats["appended"], 0)
            new, sound = contents(self.file)
            self.assertEqual(sound, audio)
            self.assertEqual(old[:120] + old[240:], new[:120] + new[240:])
            self.assertEqual([x[3] for x in new[120:240]], [x[3] for x in contents(clip)[0][60:180]])
            self.assertFalse(list(self.root.glob("*.undo")))
            subprocess.run(
                ["ffmpeg", "-v", "error", "-xerror", "-i", str(self.file), "-f", "null", "-"], check=True
            )

    def test_rollback(self):
        with patch.object(splice, "validate", side_effect=ValueError("forced")):
            with self.assertRaisesRegex(ValueError, "forced"):
                self.run_edit(self.high)
        self.assertEqual(self.file.read_bytes(), self.original.read_bytes())

    def test_crash(self):
        script = """import os,sys
from kukkiri import splice
from pathlib import Path
splice.validate=lambda *args:os._exit(23)
splice.splice(sys.argv[1],sys.argv[2],4,4,Path(sys.argv[3]),apply=True)"""
        child = subprocess.run([sys.executable, "-B", "-c", script, self.file, self.high, self.root])
        self.assertEqual(child.returncode, 23)
        splice.recover(next(self.root.glob("*.undo")))
        self.assertEqual(self.file.read_bytes(), self.original.read_bytes())

    def test_stale_preview(self):
        result = splice.splice(self.file, self.high, 4, 4, self.root)
        self.file.touch()
        with self.assertRaisesRegex(ValueError, "files changed"):
            self.run_edit(self.high, expected=result["versions"])
        self.assertEqual(self.file.read_bytes(), self.original.read_bytes())

    def test_cli_preview_and_apply(self):
        args = [sys.executable, "-B", "-m", "kukkiri", "splice", self.file, self.high,
                "--start", "00:04", "--duration", "4"]
        preview = subprocess.check_output(args, text=True)
        self.assertIn("120 frames", preview)
        self.assertEqual(self.file.read_bytes(), self.original.read_bytes())
        subprocess.run([*args, "--apply"], check=True)
        self.assertNotEqual(self.file.read_bytes(), self.original.read_bytes())

    def test_non_aligned_selection_is_trimmed_inwards(self):
        result = splice.splice(self.file, self.high, 3, 4, self.root)
        self.assertEqual((result["start"], result["end"]), (4, 6))
        with self.assertRaisesRegex(ValueError, "no complete"):
            splice.splice(self.file, self.high, 3, 0.5, self.root)
        self.assertEqual(self.file.read_bytes(), self.original.read_bytes())

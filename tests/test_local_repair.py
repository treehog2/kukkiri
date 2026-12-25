import subprocess
import tempfile
import unittest
from pathlib import Path

import av

from kukkiri import local_repair


def packets(path, kind):
    with av.open(str(path)) as source:
        track = getattr(source.streams, kind)[0]
        return [(p.pts, p.dts, bytes(p)) for p in source.demux(track) if p.size]


class LocalRepair(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.src = self.root / "input.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=24",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440",
                "-t",
                "6",
                "-c:v",
                "libx264",
                "-g",
                "24",
                "-sc_threshold",
                "0",
                "-bf",
                "0",
                "-c:a",
                "aac",
                str(self.src),
            ],
            check=True,
        )

    def test_two_regions_and_damaged_keyframe(self):
        offsets = []
        with av.open(str(self.src)) as source:
            for p in source.demux():
                if not p.size:
                    continue
                if (
                    p.stream.type == "video"
                    and p.dts * p.time_base * 24 in (46, 47, 48, 99)
                    or p.stream.type == "audio"
                    and p.pts == 102400
                ):
                    offsets.append((p.pos, p.size))
        self.assertEqual(len(offsets), 5)
        with self.src.open("r+b") as stream:
            for offset, size in offsets:
                stream.seek(offset)
                stream.write(bytes(size))
        before = self.src.read_bytes()
        dst = self.root / "repaired.mp4"
        stats = local_repair.repair(self.src, dst)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["encoded"], 72)
        self.assertEqual(stats["silenced"], 1)
        self.assertEqual(self.src.read_bytes(), before)
        for kind in ("video", "audio"):
            old, new = packets(self.src, kind), packets(dst, kind)
            self.assertEqual(len(old), len(new))
            for i, (a, b) in enumerate(zip(old, new)):
                self.assertEqual(a[:2], b[:2])
                if kind == "audio" and a[0] != 102400:
                    self.assertEqual(a, b)
                if kind == "video" and i // 24 in (0, 3, 5):
                    self.assertTrue(b[2].endswith(a[2]))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(dst), "-f", "null", "-"],
            check=True,
        )

    def test_no_identified_damage_uses_original_retry(self):
        self.assertIsNone(local_repair.retry(self.src, self.root))
        self.assertFalse((self.root / "local-repair.mp4").exists())

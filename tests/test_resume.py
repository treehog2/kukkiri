import pytest

from kukkiri import cli


@pytest.fixture(autouse=True)
def parts_available(monkeypatch):
    monkeypatch.delenv("KUKKIRI_SPLIT", raising=False)
    monkeypatch.setattr("kukkiri.device.nv_video", lambda: True)


def _args(resume: bool):
    return type("A", (), {"gpu": 0, "resume": resume, "patch": False, "gpus": None})()


def _cfg():
    return type("C", (), {"ltx": False, "full_frame": False})()


def test_resume_gives_a_short_video_parts_too(monkeypatch, tmp_path):
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 600})
    assert cli._split_gpus(_args(True), tmp_path / "a.mp4", tmp_path / "o.mp4", _cfg()) == [0]


def test_without_resume_a_short_video_runs_in_one_pass(monkeypatch, tmp_path):
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 600})
    assert cli._split_gpus(_args(False), tmp_path / "a.mp4", tmp_path / "o.mp4", _cfg()) is None


def test_resume_minutes_clamp(monkeypatch):
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 1200})
    assert cli._resume_minutes(None, 45) == 5
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 36000})
    assert cli._resume_minutes(None, 45) == 45
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 0})
    assert cli._resume_minutes(None, 45) == 45
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 3600})
    assert cli._resume_minutes(None, 45, (300, 600)) == 2.5, "a section gets parts of the section"
    monkeypatch.setattr("kukkiri.video_io.probe", lambda p: {"duration": 600})
    assert cli._resume_minutes(None, 45, (300, None)) == 1.25, "a section to the end of a short film is small"
    assert cli._resume_minutes(None, 1, (300, None)) == 1, "the clamp floor holds"


def test_queue_round_trip():
    gui = pytest.importorskip("kukkiri.gui")

    class J:
        src, start, duration = "a.mp4", "1:00", "0:30"

    assert gui._queue_load(gui._queue_dump([J()])) == [["a.mp4", "1:00", "0:30"]]
    assert gui._queue_load("") == []
    assert gui._queue_load("not json") == []

import pytest

torch = pytest.importorskip("torch")

from kukkiri import ltx


@pytest.fixture(autouse=True)
def _simulated_cuda_build(monkeypatch):
    # Keep the simulated backend independent of the host device and PyTorch build.
    monkeypatch.setenv("KUKKIRI_DEVICE", "cuda")
    monkeypatch.setattr(torch.version, "hip", None)


def test_compiled_option_detects_rocm_build_without_override(monkeypatch):
    for k in ("KUKKIRI_ROCM", "KUKKIRI_LTX_VAE_TILES", "KUKKIRI_LTX_VAE_DYNAMIC"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert not ltx._compiled_option(torch.device("cuda"), "KUKKIRI_LTX_VAE_DYNAMIC")


@pytest.mark.parametrize(
    "dev, env, want",
    [
        ("cuda", {}, True),
        ("cuda", {"KUKKIRI_LTX_VAE_DYNAMIC": "1"}, True),
        ("cuda", {"KUKKIRI_LTX_VAE_DYNAMIC": "0"}, False),
        ("cpu", {}, False),
        ("cuda", {"KUKKIRI_ROCM": "1"}, False),
        ("cuda", {"KUKKIRI_LTX_VAE_TILES": "1"}, False),
        ("cuda", {"KUKKIRI_LTX_VAE_TILES": "0"}, True),
    ],
)
def test_compiled_option_respects_device_rocm_tiles_and_toggle(monkeypatch, dev, env, want):
    for k in ("KUKKIRI_LTX_VAE_DYNAMIC", "KUKKIRI_ROCM", "KUKKIRI_LTX_VAE_TILES"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert ltx._compiled_option(torch.device(dev), "KUKKIRI_LTX_VAE_DYNAMIC") is want


def test_dynamic_vae_marks_time_axis_above_one_and_runs_single_frame_eager(monkeypatch):
    compiled_wraps = []
    marked = []
    calls = []

    def fake_compile(fn):
        compiled_wraps.append(fn)

        def run(sample, *args, **kwargs):
            calls.append(("compiled", sample.shape[2], args, kwargs))
            return ("compiled_out", sample.shape[2], args, kwargs)

        return run

    def raw_fn(sample, *args, **kwargs):
        calls.append(("eager", sample.shape[2], args, kwargs))
        return ("eager_out", sample.shape[2], args, kwargs)

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch._dynamo, "mark_dynamic", lambda t, dim: marked.append((t.shape[2], dim)))

    wrapped = ltx._compile_dynamic_vae(raw_fn)
    assert compiled_wraps == [raw_fn]

    one = torch.zeros(1, 3, 1, 8, 8)
    assert wrapped(one, "pos", causal=True) == ("eager_out", 1, ("pos",), {"causal": True})
    assert marked == []
    assert calls == [("eager", 1, ("pos",), {"causal": True})]

    calls.clear()
    for t in (2, 9, 13, 73, 97):
        x = torch.zeros(1, 3, t, 8, 8)
        got = wrapped(x, t, scale=0.5)
        assert got == ("compiled_out", t, (t,), {"scale": 0.5})

    assert len(compiled_wraps) == 1
    assert marked == [(2, 2), (9, 2), (13, 2), (73, 2), (97, 2)]
    assert [c[:2] for c in calls] == [("compiled", t) for t in (2, 9, 13, 73, 97)]


@pytest.mark.parametrize(
    "compiled, dev, env, want_calls",
    [
        (True, "cuda", {}, 1),
        (True, "cuda", {"KUKKIRI_LTX_SINGLE_WARM": "1"}, 1),
        (True, "cuda", {"KUKKIRI_LTX_SINGLE_WARM": "0"}, 2),
        (True, "cuda", {"KUKKIRI_ROCM": "1"}, 2),
        (True, "cuda", {"KUKKIRI_LTX_VAE_TILES": "1"}, 2),
        (False, "cuda", {}, 2),
        (True, "cpu", {}, 2),
    ],
)
def test_warm_clips_runs_one_lead_clip_only_on_compiled_untiled_cuda(monkeypatch, compiled, dev, env, want_calls):
    import numpy as np
    from kukkiri.geometry import LEAD

    for k in ("KUKKIRI_LTX_SINGLE_WARM", "KUKKIRI_ROCM", "KUKKIRI_LTX_VAE_TILES"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r.compiled = compiled
    r.device = torch.device(dev)
    r.canvas = 16
    seen = []

    def fake_restore(crops, lead=None):
        assert crops.dtype == np.uint8 and not crops.any()
        if lead is not None:
            assert lead.dtype == np.uint8 and not lead.any()
        seen.append((crops.shape, None if lead is None else lead.shape))
        return crops

    r.restore_canvas = fake_restore
    r._warm_clips(24)

    if want_calls == 1:
        assert seen == [((24, 16, 16, 3), (LEAD, 16, 16, 3))]
    else:
        assert seen == [((24, 16, 16, 3), None), ((24, 16, 16, 3), (LEAD, 16, 16, 3))]

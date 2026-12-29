import math
import sys
import types

import numpy as np
import pytest
from conftest import make_candidate, write_shard

from frost_tools import analytics
from frost_tools.schema import CutoutFile


def cut_of(tmp_path, cand, span, **options):
    return CutoutFile(
        write_shard(tmp_path / "c.h5", [cand], span=span, **options)
    ).read(0)


def smeared_top_hat(sweep, width):
    """S/N left in a window as wide as a top-hat pulse whose channels are
    spread evenly over `sweep`, by adding them up."""
    offsets = np.abs(np.linspace(-0.5, 0.5, 20001) * sweep)
    return np.clip(1.0 - (offsets / width), 0.0, None).mean()


def test_zeta_against_a_top_hat():
    ratios = np.array([0.01, 0.3, 1.0, 2.0, 4.0, 10.0, 60.0])
    truth = np.array([smeared_top_hat(x, 1.0) for x in ratios])
    ours = analytics.snr_loss(ratios, 1.0)
    np.testing.assert_allclose(ours, truth, atol=0.07)
    # Half a sweep per width, the other scaling in use, is far off.
    zeta = 0.5 * ratios
    other = 0.5 * math.sqrt(math.pi) * np.vectorize(math.erf)(zeta) / zeta
    assert np.abs(other - truth).max() > 0.2


def test_zeta_against_a_gaussian():
    """Exact for a Gaussian of that FWHM, seen at its centre."""
    x = np.linspace(-0.5, 0.5, 20001)
    for sweep in (0.5, 2.0, 8.0):
        truth = np.exp(-4 * math.log(2) * (x * sweep) ** 2).mean()
        assert analytics.snr_loss(sweep, 1.0) == pytest.approx(truth, rel=1e-3)
    assert analytics.snr_loss(0.0, 1.0) == 1.0


@pytest.mark.core
@pytest.mark.parametrize("span", ["zoomed", "fetch"])
@pytest.mark.parametrize("dm, width", [(56.8, 64), (300.0, 12)])
def test_ridge_and_curve(tmp_path, rng, span, dm, width):
    cand = make_candidate(
        rng, dm=dm, width=width, level=1, span=span, amplitude=400.0
    )
    cut = cut_of(tmp_path, cand, span)
    ridge = analytics.ridge_bins(cut)
    assert ridge[cut.dm_row] == cut.time_bin
    if span == "zoomed":
        # Linear-frequency median sits slightly above the 1/f^2 midpoint pivot.
        assert abs(ridge[cut.dm_row] - cut.time_bin) < 1e-6
    else:
        # Late below the candidate's DM, early above it.
        assert ridge[0] > cut.time_bin > ridge[-1]
    curve = analytics.dm_curve(cut)
    theory = analytics.theory_curve(cut, curve)
    peak = curve[cut.dm_row]
    # In units of the plane, whose noise estimate such a bright pulse raises.
    # Time bins take up to a quarter off a pulse only two bins wide.
    scale = analytics.robust_sigma(cut.dmt[::4])
    ideal = 400.0 * math.sqrt(width / cut.tfactor_dmt)
    assert 0.7 * ideal < peak * scale < 1.1 * ideal
    seen = np.isfinite(curve)
    assert seen[108:149].all()
    difference = np.abs(curve[seen] - theory[seen]) / peak
    assert difference.max() < 0.25


def test_ridge_follows_the_pulse(tmp_path, rng):
    """The centre of light of every row of a leaning bow-tie."""
    cand = make_candidate(
        rng, dm=30.0, width=16, level=0, span="fetch", amplitude=500.0
    )
    cut = cut_of(tmp_path, cand, "fetch")
    rows = slice(64, 193)
    light = np.clip(cut.dmt[rows] - 6.0, 0.0, None)
    centre = (light * np.arange(256)).sum(axis=1) / light.sum(axis=1)
    # Channel-median 1/f^2 sits within ~0.5 bin of the centre of light on
    # L-band while avoiding the low-frequency pull of 0.5 * (f_lo^-2 + f_hi^-2).
    np.testing.assert_allclose(
        analytics.ridge_bins(cut)[rows], centre, atol=1.0
    )


def test_ridge_tracks_wide_uwl_band(rng):
    """On an ultra-wide linear-frequency band (UWL 704-4032 MHz), the ridge
    tracks the median channel frequency rather than the 1/f^2 midpoint."""
    from pathlib import Path

    from frost_tools.schema import Cutout

    cand = make_candidate(
        rng,
        dm=411.0,
        width=8,
        level=0,
        span="zoomed",
        amplitude=500.0,
        band=(704.0, 4032.0),
    )
    cut = Cutout(
        path=Path("uwl.h5"),
        row=0,
        cand_id="uwl",
        ft=cand["ft"],
        dmt=cand["dmt"],
        full=None,
        zerodm=None,
        meta={"dm_best": 411.0, "snr_best": 50.0, "width_best": 8},
        beam={},
        attrs={},
        band=(704.0, 4032.0),
        full_band=(704.0, 4032.0),
        dm_axis=(cand["dm_min"], cand["dm_max"]),
        dm_pivot_mhz=cand["pivot"],
        tsamp_raw=1e-4,
        tsamp_ft=cand["tfactor_ft"] * 1e-4,
        tsamp_dmt=cand["tfactor_dmt"] * 1e-4,
    )
    ridge = analytics.ridge_bins(cut)
    rows = slice(112, 145)
    peak = np.argmax(cut.dmt[rows], axis=1)
    assert float(np.median(np.abs(ridge[rows] - peak))) < 3.5


def test_capped_plane(tmp_path, rng):
    cand = make_candidate(rng, dm=2000.0, width=2, level=0, span="fetch")
    cut = cut_of(tmp_path, cand, "fetch")
    assert cut.coarse_dmt
    assert cut.tfactor_dmt > cut.tfactor_ft == 1
    curve = analytics.dm_curve(cut)
    # The curve stays inside the plane near the candidate's DM.
    assert np.isfinite(curve[100:157]).all()


def test_on_pulse_window():
    assert analytics.on_pulse_half_bins(1, 1) == 2
    assert analytics.on_pulse_half_bins(16, 4) == 3
    assert analytics.on_pulse_half_bins(1000, 1) == 32


@pytest.mark.core
def test_diagnose(tmp_path, rng):
    cand = make_candidate(rng, dm=100.0, width=16, level=0, span="zoomed")
    cand["ft"][:, 10:20] = 0.0  # masked rows
    cand["ft"][:, 100] += 5.0  # a line that is always on
    cand["ft"][:5] = 0.0  # before the start of the input
    cut = cut_of(tmp_path, cand, "zoomed", zerodm=True)
    d = analytics.diagnose(cut)
    assert abs(int(np.nanargmax(d.profile)) - 128) <= 2
    assert np.nanmax(d.profile) > 20
    assert np.isnan(d.profile[:5]).all()
    assert d.zerodm.shape == (256,)
    assert np.isnan(d.spectrum_on[10:20]).all()
    assert np.nanmedian(d.spectrum_on) > 0.7
    # The line shows in the off-pulse spectrum.
    assert d.spectrum_off[100] > 5 > np.nanmedian(np.abs(d.spectrum_off))


def test_clip_limits():
    image = np.random.default_rng(0).standard_normal((200, 200))
    image[:50] = 0.0
    image[60, 60] = 1e6  # one hot pixel
    low, high = analytics.clip_limits(image)
    assert low == pytest.approx(-2.33, abs=0.1)
    assert high == pytest.approx(2.58, abs=0.1)
    low, high = analytics.clip_limits(image, sigma=(-2, 5))
    assert (low, high) == pytest.approx((-2, 5), abs=0.1)
    assert analytics.clip_limits(np.zeros((4, 4))) == (0.0, 1.0)


def test_sexagesimal():
    assert analytics.sexagesimal(63636.0) == "06:36:36.0"
    assert analytics.sexagesimal(-3015.5, signed=True) == "-00:30:15.5"
    assert analytics.sexagesimal(51602.04, signed=True) == "+05:16:02.0"
    assert analytics.sexagesimal(125959.96) == "13:00:00.0"
    assert analytics.sexagesimal(math.nan) == "-"


def test_mjd_to_utc():
    assert analytics.mjd_to_utc(51544.5) == "2000-01-01 12:00:00.000"
    assert analytics.mjd_to_utc(60000.99999999999) == "2023-02-26 00:00:00.000"
    assert analytics.mjd_to_utc(math.nan) == "-"


def test_facts(tmp_path, shard, monkeypatch):
    cut = CutoutFile(shard).read(3)
    monkeypatch.setitem(sys.modules, "pygedm", None)  # not installed
    analytics.galactic_dm.cache_clear()
    facts = dict(analytics.describe(cut, {"probs": {"a": 0.5}, "votes": 1}))
    assert facts["Beam"] == "2 / 2"
    assert facts["RA, Dec"] == "24:00:00.0  -00:30:15.5"
    assert facts["DM"] == "56.800  (wide 57.800) pc/cc"
    assert facts["S/N"] == "47.00  (wide 37.00)"
    assert facts["Width"] == "64 smp  6.400 ms"
    assert facts["Clipped"] == "3 samples"
    assert facts["Votes"] == "1 of 1"
    assert "DM Galaxy" not in facts

    fake = types.SimpleNamespace(dist_to_dm=lambda *a, **k: (28.4, 0.0))
    monkeypatch.setitem(sys.modules, "pygedm", fake)
    analytics.galactic_dm.cache_clear()
    facts = dict(analytics.describe(cut))
    assert facts["DM Galaxy"] == "28.4  (ratio 2.00)"
    analytics.galactic_dm.cache_clear()


def test_plane_of_few_time_bins(tmp_path, rng):
    cand = make_candidate(rng, dm=100.0, width=1, level=0, span="zoomed")
    cut = cut_of(tmp_path, cand, "zoomed")
    cut.ft, cut.time_bin = cut.ft[120:136], 8
    d = analytics.diagnose(cut)
    assert int(np.nanargmax(d.profile)) == 8
    assert np.isfinite(d.spectrum_off).all()


def test_robust_sigma_skips_pixels_without_a_number():
    values = np.random.default_rng(0).standard_normal(1000)
    expected = analytics.robust_sigma(values)
    padded = np.append(values, [np.nan, np.inf, 0.0])
    assert analytics.robust_sigma(padded) == expected

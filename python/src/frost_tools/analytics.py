"""What the plots and the viewer show besides the planes themselves."""

from __future__ import annotations

import datetime
import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from frost_tools.schema import Cutout

# Cordes & McLaughlin (2003) write the exponent for a Gaussian pulse of a
# given FWHM; a top-hat of the same width differs by at most 0.07 in relative
# S/N (test_analytics.py).
ZETA_PER_SWEEP = math.sqrt(math.log(2.0))
CLIP_PERCENTILES = (1.0, 99.5)


# ---------------------------------------------------------------------------
# Curves


def on_pulse_half_bins(width: int, tfactor: int) -> int:
    """Half the shaded on-pulse window, in time bins."""
    return max(2, min(32, math.ceil(0.75 * width / tfactor)))


def dispersion_sweep(ddm, band, disp_const) -> np.ndarray:
    """Seconds of delay across `band` (MHz) for a DM offset."""
    return disp_const * np.abs(ddm) * (band[0] ** -2 - band[1] ** -2)


def snr_loss(sweep, width) -> np.ndarray:
    """S/N left of a pulse of `width` smeared by `sweep` (same units).

    Cordes & McLaughlin (2003): sqrt(pi)/2 erf(zeta)/zeta.
    """
    zeta = ZETA_PER_SWEEP * np.asarray(sweep, dtype=np.float64) / width
    small = zeta < 1e-6
    safe = np.where(small, 1.0, zeta)
    return np.where(small, 1.0, 0.5 * math.sqrt(math.pi) * erf(safe) / safe)


def _effective_inv_f2(cut: Cutout) -> float:
    """Inverse-square frequency of the median active channel in `cut.band`.

    frost's DM-time plane sums linear-frequency channels weighted by channel
    count (`sum / sqrt(count)`), so channel density in 1/f^2 scales as f^3.
    The median active channel frequency tracks the DM-time ridge on both
    narrow and ultra-wide bands (such as Parkes UWL 704-4032 MHz), where
    0.5 * (f_low^-2 + f_high^-2) lies near the bottom edge of the band.
    """
    low, high = cut.band
    if cut.mask is not None and cut.mask.size > 0:
        weights = np.clip(1.0 - np.asarray(cut.mask, dtype=np.float64), 0.0, 1.0)
        total = float(weights.sum())
        if total > 0.0:
            # cut.mask runs top of band first (high -> low).
            nrows = weights.size
            edges = np.linspace(high, low, nrows + 1)
            centres = 0.5 * (edges[:-1] + edges[1:])
            cdf = np.cumsum(weights)
            idx = int(np.searchsorted(cdf, 0.5 * total))
            idx = min(max(idx, 0), nrows - 1)
            return float(centres[idx] ** -2)
    return float((0.5 * (low + high)) ** -2)


def ridge_bins(cut: Cutout) -> np.ndarray:
    """Time bin of the pulse centre in every row of the DM-time plane.

    Rows line up at the pivot frequency. The pulse of a row above the
    candidate's DM is corrected by too much, so it comes early wherever the
    pivot lies above the median active channel frequency.
    """
    ref_inv = _effective_inv_f2(cut)
    per_dm = cut.disp_const * (ref_inv - cut.dm_pivot_mhz**-2) / cut.tsamp_dmt
    return cut.time_bin - (per_dm * (cut.dms() - cut.dms()[cut.dm_row]))


def dm_curve(cut: Cutout) -> np.ndarray:
    """S/N of the pulse against DM, measured along its ridge.

    The window is as wide as the pulse, and at least a time bin. Rows whose
    window leaves the plane are NaN.
    """
    plane = cut.dmt
    nrows, ntime = plane.shape
    window = max(1.0, cut.width / cut.tfactor_dmt)
    centre = ridge_bins(cut) + 0.5  # bin edges
    lo, hi = centre - (0.5 * window), centre + (0.5 * window)
    total = np.zeros((nrows, ntime + 1), dtype=np.float32)
    np.cumsum(plane, axis=1, out=total[:, 1:])

    def upto(edge):
        at = np.clip(np.nan_to_num(edge), 0.0, ntime)
        left = np.minimum(at.astype(np.int64), ntime - 1)
        rows = np.arange(nrows)
        below = total[rows, left]
        return below + ((at - left) * (total[rows, left + 1] - below))

    valid = (lo >= 0.0) & (hi <= ntime)
    curve = (upto(hi) - upto(lo)) / math.sqrt(window)
    # Neighbouring rows hold nearly the same noise: a quarter will do.
    return np.where(valid, curve / robust_sigma(plane[::4]), np.nan)


def theory_curve(cut: Cutout, curve: np.ndarray) -> np.ndarray:
    """The curve expected of a dispersed pulse, scaled to `curve` at the
    candidate's DM."""
    dms = cut.dms()
    ddm = dms - dms[cut.dm_row]
    width = math.hypot(cut.width_s, cut.tsamp_dmt)
    sweep = dispersion_sweep(ddm, cut.band, cut.disp_const)
    return curve[cut.dm_row] * snr_loss(sweep, width)


def robust_sigma(values: np.ndarray) -> float:
    """Standard deviation of the noise, from the median absolute deviation of
    the pixels that have data."""
    values = values[np.isfinite(values) & (values != 0.0)]
    if values.size == 0:
        return 1.0
    sigma = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    if sigma <= 0.0:
        sigma = float(values.std())
    return sigma if sigma > 0.0 else 1.0


@dataclass
class Diagnostics:
    """Curves of one candidate, each along an axis of its planes."""

    half_bins: int  # on-pulse window: time_bin +- half_bins
    profile: np.ndarray  # S/N against time, NaN without data
    zerodm: np.ndarray | None
    spectrum_on: np.ndarray  # top of the band first; NaN where masked
    spectrum_off: np.ndarray
    spectrum_sigma: np.ndarray
    dm_curve: np.ndarray
    dm_theory: np.ndarray


def _normalised(series: np.ndarray, off: np.ndarray) -> np.ndarray:
    """In units of the off-pulse noise; NaN where there are no data."""
    valid = series != 0.0
    use = valid & off
    if use.sum() < 8:
        use = valid
    if not use.any():
        return np.full(series.shape, np.nan, dtype=np.float32)
    middle = np.median(series[use])
    out = (series - middle) / robust_sigma(series[use] - middle)
    return np.where(valid, out, np.nan).astype(np.float32)


def diagnose(cut: Cutout) -> Diagnostics:
    ntime = cut.ft.shape[0]
    half = on_pulse_half_bins(cut.width, cut.tfactor_ft)
    distance = np.abs(np.arange(ntime) - cut.time_bin)
    on, off = distance <= half, distance > max(12, 3 * half)
    if not off.any():  # a plane of few time bins
        off = ~on

    # Spectra in units of the noise of the on-pulse mean.
    spec_on = cut.ft[on].mean(axis=0)
    outside = cut.ft[off]
    middle = np.median(outside, axis=0)
    sigma = outside.std(axis=0) / math.sqrt(on.sum())
    empty = ~cut.ft.any(axis=0)
    unit = np.median(sigma[~empty]) if not empty.all() else 1.0
    unit = unit if unit > 0.0 else 1.0
    for values in (spec_on, middle, sigma):
        values[empty] = np.nan
        values /= unit

    curve = dm_curve(cut)
    zerodm = cut.zerodm
    return Diagnostics(
        half_bins=half,
        profile=_normalised(cut.ft.sum(axis=1), off),
        zerodm=None if zerodm is None else _normalised(zerodm, off),
        spectrum_on=spec_on,
        spectrum_off=middle,
        spectrum_sigma=sigma,
        dm_curve=curve,
        dm_theory=theory_curve(cut, curve),
    )


def clip_limits(
    image: np.ndarray,
    percentiles=CLIP_PERCENTILES,
    sigma: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Colour limits from the pixels that have data: percentiles, or the
    median less and plus so many noise sigma."""
    values = image[np.isfinite(image) & (image != 0.0)]
    if values.size == 0:
        return 0.0, 1.0
    if sigma is not None:
        middle, unit = float(np.median(values)), robust_sigma(values)
        low, high = middle + (sigma[0] * unit), middle + (sigma[1] * unit)
    else:
        low, high = map(float, np.percentile(values, percentiles))
    return (low, high) if high > low else (low - 0.5, low + 0.5)


# ---------------------------------------------------------------------------
# Text


def sexagesimal(value: float, *, signed: bool = False) -> str:
    """HHMMSS.s or DDMMSS.s of a SIGPROC header as HH:MM:SS.s."""
    if not math.isfinite(value):
        return "-"
    tenths = round(abs(value) * 10.0)
    seconds, tenth = divmod(tenths, 10)
    big, seconds = divmod(seconds, 100)
    big, minutes = divmod(big, 100)
    # Rounding may have made 60 seconds.
    minutes, seconds = minutes + (seconds // 60), seconds % 60
    big, minutes = big + (minutes // 60), minutes % 60
    sign = ("-" if value < 0 else "+") if signed else ""
    return f"{sign}{big:02d}:{minutes:02d}:{seconds:02d}.{tenth}"


def mjd_to_utc(mjd: float) -> str:
    """ISO date and time to a millisecond."""
    if not math.isfinite(mjd) or not -678575 <= mjd < 2973483:
        return "-"
    day = math.floor(mjd)
    start = datetime.datetime(1858, 11, 17) + datetime.timedelta(days=day)
    when = start + datetime.timedelta(
        milliseconds=round((mjd - day) * 86400e3)
    )
    return when.isoformat(sep=" ", timespec="milliseconds")


@functools.lru_cache(maxsize=256)
def galactic_dm(gl_deg: float, gb_deg: float) -> float | None:
    """Milky Way DM (YMW16) in a direction, when pygedm is installed."""
    try:
        import pygedm
    except ImportError:
        return None
    dm, _ = pygedm.dist_to_dm(gl_deg, gb_deg, 30000, method="ymw16")
    return float(getattr(dm, "value", dm))


def describe(cut: Cutout, scores: dict | None = None) -> list[tuple[str, str]]:
    """What is known of a candidate, as (name, value) lines. Lines whose
    values the file does not have are left out."""
    meta, beam, attrs = cut.meta, cut.beam, cut.attrs
    out: list[tuple[str, str]] = []

    def number(source, key):
        try:
            return float(source[key])
        except (KeyError, TypeError, ValueError):
            return math.nan

    def add(name, value, *needs):
        if all(math.isfinite(x) for x in needs):
            out.append((name, value))

    add("Source", str(beam.get("source_name") or "-"))
    telescope = str(attrs.get("telescope") or "-")
    machine = attrs.get("machine_id")
    if machine is not None:
        telescope += f" (machine {int(machine)})"
    add("Telescope", telescope)
    beam_id = number(meta, "beam_id")
    if math.isfinite(beam_id):
        nbeams = attrs.get("nbeams")
        of = f" / {int(nbeams)}" if nbeams is not None else ""
        add("Beam", f"{beam_id:.0f}{of}")
    ra, dec = number(beam, "src_raj"), number(beam, "src_dej")
    if math.isfinite(ra) and math.isfinite(dec):
        at = f"{sexagesimal(ra)}  {sexagesimal(dec, signed=True)}"
        add("RA, Dec", at)
    gl, gb = number(beam, "gl_deg"), number(beam, "gb_deg")
    add("Gl, Gb", f"{gl:.3f}  {gb:+.3f} deg", gl, gb)
    mjd = number(meta, "mjd_top")
    add("MJD top", f"{mjd:.9f}", mjd)
    add("UTC", mjd_to_utc(mjd), mjd)

    dm = f"{cut.dm:.3f}"
    wide = number(meta, "dm")
    if math.isfinite(wide) and abs(wide - cut.dm) > 0.01:
        dm += f"  (wide {wide:.3f})"
    add("DM", f"{dm} pc/cc")
    if math.isfinite(gl) and math.isfinite(gb):
        galaxy = galactic_dm(gl, gb)
        if galaxy:
            add("DM Galaxy", f"{galaxy:.1f}  (ratio {cut.dm / galaxy:.2f})")
    snr = f"{cut.snr:.2f}"
    wide = number(meta, "snr")
    add("S/N", snr if not math.isfinite(wide) else f"{snr}  (wide {wide:.2f})")
    add("Width", f"{cut.width} smp  {cut.width_s * 1e3:.3f} ms")
    add(
        "Time bin",
        f"{cut.tfactor_ft} smp"
        + (f", DM-time {cut.tfactor_dmt}" if cut.coarse_dmt else "")
        + f"  ({cut.tsamp_ft * 1e3:.3f} ms)",
    )
    low, high = cut.band
    add("Band", f"{low:.1f} - {high:.1f} MHz")
    parts = []
    level = number(meta, "subband_level")
    if math.isfinite(level):
        parts.append(f"level {level:.0f}" if level < 255 else "level ?")
    for key, name in (("n_extents", "extents"), ("members", "members")):
        value = number(meta, key)
        if math.isfinite(value):
            parts.append(f"{value:.0f} {name}")
    if parts:
        add("Cluster", ", ".join(parts))
    masked = number(meta, "masked_frac")
    add("Masked", f"{100.0 * masked:.1f} %", masked)
    clipped = number(meta, "saturated_samples")
    if clipped > 0:
        add("Clipped", f"{clipped:.0f} samples")
    add("DM pivot", f"{cut.dm_pivot_mhz:.1f} MHz")
    if scores:
        out.extend(describe_scores(scores))
    if cut.assumed:
        add("Assumed", ", ".join(cut.assumed) + " (not in file)")
    return out


def describe_scores(scores: dict) -> list[tuple[str, str]]:
    out = []
    probs = scores.get("probs") or {}
    if probs:
        text = "  ".join(f"{m} {p:.3f}" for m, p in sorted(probs.items()))
        out.append(("FETCH", text))
    if scores.get("votes") is not None and probs:
        out.append(("Votes", f"{scores['votes']} of {len(probs)}"))
    return out

"""Cutout files as frost writes them (lib/output/cutout_hdf5.cpp), of made-up
pulses whose shape in every plane follows from the dispersion law."""

import math
from pathlib import Path

import h5py
import numpy as np
import pytest

K = 4149.377593360996
NCHANS = 512
F_LOW, F_HIGH = 1200.0, 1600.0  # band edges, MHz
STEP = (F_HIGH - F_LOW) / NCHANS
TSAMP = 1e-4
N = 256


def coarse_factor(dm, band, factor, span):
    """frost's rule for the DM-time plane's time bin."""
    if span != "fetch":
        return factor
    reach = K * dm * (band[0] ** -2 - band[1] ** -2) / TSAMP
    while 2.0 * reach / factor > 1024:
        factor *= 2
    return factor


def make_candidate(
    rng, *, dm, width, level, span, amplitude=12.0, band=None
):
    """Planes and columns of a top-hat pulse `width` samples wide. Without
    `band`, a sub-band is the upper half."""
    if band is None:
        band = (F_LOW, F_HIGH) if level == 0 else (1400.0, F_HIGH)
    factor = 1
    while 4 * factor <= width:
        factor *= 2
    dmt_factor = coarse_factor(dm, band, factor, span)
    inv = np.array([band[0] ** -2, band[1] ** -2])
    if span == "zoomed":
        half = 128 * factor * TSAMP / (K * (inv[0] - inv[1]))
        pivot = 0.5 * inv.sum()
    else:
        half, pivot = dm, inv[1]
    offsets = (np.arange(N) - 128) * (half / 128)

    def top_hat(centres, bins):
        """Share of every time bin that the pulse fills."""
        edges = np.arange(N + 1) - 128.5
        lo, hi = centres - (0.5 * bins), centres + (0.5 * bins)
        return np.clip(
            np.minimum(hi[..., None], edges[1:])
            - np.maximum(lo[..., None], edges[:-1]),
            0.0,
            None,
        )

    ft = rng.standard_normal((N, N)).astype(np.float32)
    pulse = top_hat(np.zeros(N), width / factor)
    ft += (0.1 * amplitude * pulse.T).astype(np.float32)
    # Rows of higher DM read lower frequencies later: the pulse comes early.
    # Channels are evenly spaced in linear frequency, matching frost's cutout
    # engine (sum over channels weighted by channel count).
    freqs = band[0] + ((np.arange(256) + 0.5) / 256 * (band[1] - band[0]))
    subs = freqs**-2
    shift = K * offsets[:, None] * (subs - pivot) / (TSAMP * dmt_factor)
    dmt = np.zeros((N, N), dtype=np.float32)
    for r in range(N):
        dmt[r] = top_hat(-shift[r], width / dmt_factor).mean(axis=0)
    dmt = (amplitude * dmt) + rng.standard_normal((N, N)).astype(np.float32)
    first, last = (round((f - F_LOW) / STEP) for f in band)
    return {
        "ft": ft,
        "dmt": dmt.astype(np.float32),
        "full": rng.standard_normal((N, N)).astype(np.float32),
        "zerodm": rng.standard_normal(N).astype(np.float32),
        "dm": dm,
        "width": width,
        "level": level,
        "band": band,
        "channels": (first, last - 1),  # ascending, inclusive
        "tfactor_ft": factor,
        "tfactor_dmt": dmt_factor,
        "dm_min": dm + offsets[0],
        "dm_max": dm + offsets[-1],
        "pivot": 1.0 / math.sqrt(pivot),
        "extrapolated": (4 if dmt_factor != factor else 0)
        | (1 if dm + offsets[0] < 0 else 0),
    }


def _common(span, mode):
    return {
        "subband_mode": mode,
        "dmt_span_mode": span,
        "dmt_statistic": "snr_z",
        "cand_dm_row": np.uint32(128),
        "cand_time_bin": np.uint32(128),
        "telescope": "Effelsberg",
        "telescope_id": 8,
        "machine_id": 11,
        "barycentric": 0,
        "pulsarcentric": 0,
        "nbeams": 2,
        "frost_version": "0.3.0",
        "frost_revision": "test",
        "schema_version": "frost-cutouts-1.0",
    }


def cand_id(i, cand, beam):
    return (
        f"cand_tstart_60000.500000000_tcand_{i + 1}.000000"
        f"_dm_{cand['dm']:.3f}_snr_{50 - i}.000_b{beam:02d}_{i:07d}"
    )


# What gulps mask, in ascending channels: beam, epoch, channels.
MASKS = [
    (1, 0, range(500, 512)),
    (1, 1, range(0)),
    (2, 0, range(256)),
    (2, 1, range(256)),
    (1, 2, range(300, 330)),
]
STATIC = range(256, 260)


def write_shard(
    path,
    cands,
    *,
    span="zoomed",
    mode="best-full",
    dtype=np.float32,
    ascending=False,
    full=True,
    zerodm=False,
    uid0=0,
):
    """A consolidated file; candidates alternate between beams 1 and 2."""
    n = len(cands)
    fch1 = F_LOW + (STEP / 2) if ascending else F_HIGH - (STEP / 2)
    foff = STEP if ascending else -STEP

    def stored(lo, hi):
        return (lo, hi) if ascending else (NCHANS - 1 - hi, NCHANS - 1 - lo)

    def mask_of(channels):
        mask = np.zeros(NCHANS, dtype=np.uint8)
        mask[list(channels)] = 1
        return mask if ascending else mask[::-1]

    beams = [1 + (i % 2) for i in range(n)]
    with h5py.File(path, "w") as f:
        f.attrs.update(_common(span, mode))
        f.attrs.update(
            {
                "layout": "consolidated",
                "fch1_raw_mhz": fch1,
                "foff_raw_mhz": foff,
                "fch1_mhz": F_HIGH - (STEP / 2),
                "foff_mhz": -STEP,
                "nchans_raw": np.uint32(NCHANS),
                "tsamp_raw_s": TSAMP,
                "coherent_dm": 0.0,
                "disp_const": K,
                "n_valid": np.uint64(n),
            }
        )

        def plane(name, key):
            data = np.stack([c[key] for c in cands]).astype(dtype)
            f.create_dataset(name, data=data, chunks=(1, *data.shape[1:]))

        plane("data_freq_time", "ft")
        plane("data_dm_time", "dmt")
        if full:
            plane("data_freq_time_full", "full")
        if zerodm:
            f["data_zerodm_time"] = np.stack([c["zerodm"] for c in cands])

        best = [stored(*c["channels"]) for c in cands]
        columns = {
            "cand_uid": np.arange(uid0, uid0 + n, dtype=np.uint64),
            "source_row_idx": np.arange(n, dtype=np.uint64),
            "cand_id": np.array(
                [
                    cand_id(uid0 + i, c, b).encode()
                    for i, (c, b) in enumerate(zip(cands, beams, strict=True))
                ],
                dtype="S96",
            ),
            "beam_id": np.array(beams, dtype=np.int32),
            "snr": np.array([40.0 - uid0 - i for i in range(n)], np.float32),
            "snr_best": np.array(
                [50.0 - uid0 - i for i in range(n)], np.float32
            ),
            "samp_idx": np.arange(n, dtype=np.uint64),
            "samp_idx_best": np.arange(n, dtype=np.uint64),
            "time_s": np.arange(n) * 1.0,
            "time_best_s": np.arange(n) * 1.0,
            "filter_idx": np.zeros(n, np.uint32),
            "dm_idx": np.zeros(n, np.uint32),
            "dm": np.array([c["dm"] + 1.0 for c in cands]),
            "dm_best": np.array([c["dm"] for c in cands]),
            "members": np.full(n, 7, np.uint32),
            "begin": np.zeros(n, np.uint64),
            "end": np.zeros(n, np.uint64),
            "f_low": np.full(n, F_LOW),
            "f_high": np.full(n, F_HIGH),
            "chan_begin": np.zeros(n, np.uint32),
            "chan_end": np.full(n, NCHANS - 1, np.uint32),
            "chan_begin_best": np.array([b[0] for b in best], np.uint32),
            "chan_end_best": np.array([b[1] for b in best], np.uint32),
            "n_extents": np.full(n, 3, np.uint32),
            "width_best": np.array([c["width"] for c in cands], np.uint32),
            "f_low_best": np.array([c["band"][0] for c in cands]),
            "f_high_best": np.array([c["band"][1] for c in cands]),
            "subband_level": np.array([c["level"] for c in cands], np.uint8),
            "tcand_s": np.arange(n) + 1.0,
            "mjd_top": 60000.5 + ((np.arange(n) + 1.0) / 86400.0),
            "tfactor_ft": np.array([c["tfactor_ft"] for c in cands], "u4"),
            "tfactor_dmt": np.array([c["tfactor_dmt"] for c in cands], "u4"),
            "tsamp_ft_out_s": np.array(
                [c["tfactor_ft"] * TSAMP for c in cands]
            ),
            "tsamp_dmt_out_s": np.array(
                [c["tfactor_dmt"] * TSAMP for c in cands]
            ),
            "dm_min": np.array([c["dm_min"] for c in cands]),
            "dm_max": np.array([c["dm_max"] for c in cands]),
            "dm_pivot_mhz": np.array([c["pivot"] for c in cands]),
            "dmt_extrapolated": np.array(
                [c["extrapolated"] for c in cands], np.uint8
            ),
            "masked_frac": np.full(n, 0.125, np.float32),
            "saturated_samples": np.arange(n, dtype=np.uint32),
            "mask_epoch_begin": np.zeros(n, np.uint32),
            "mask_epoch_end": np.ones(n, np.uint32),
        }
        for name, values in columns.items():
            f[f"candidates/{name}"] = values
        for name, values in {
            "beam_id": np.array([1, 2], np.int32),
            "source_name": np.array([b"J0000+0000", b"FRB"], dtype="S10"),
            "rawdatafile": np.array([b"/data/a.fil", b"/data/b.fil"]),
            "tstart_mjd": np.array([60000.5, 60000.5]),
            "src_raj": np.array([63636.0, 235959.96]),
            "src_dej": np.array([51602.0, -3015.5]),
            "ra_deg": np.array([99.15, 359.99]),
            "dec_deg": np.array([5.27, -0.5]),
            "gl_deg": np.array([206.55, 10.0]),
            "gb_deg": np.array([-0.89, 45.0]),
            "az_start": np.zeros(2),
            "za_start": np.zeros(2),
        }.items():
            f[f"beams/{name}"] = values
        f["geometry/chan_freqs_mhz"] = fch1 + (np.arange(NCHANS) * foff)
        f["geometry/static_kill_mask"] = mask_of(STATIC)
        f["masks/dynamic_masks"] = np.stack(
            [np.packbits(mask_of(m)) for _, _, m in MASKS]
        )
        f["masks/gulp_beam_id"] = np.array([m[0] for m in MASKS], np.int32)
        f["masks/gulp_epoch"] = np.array([m[1] for m in MASKS], np.uint32)
        f["masks/gulp_start_sample"] = np.zeros(len(MASKS), np.uint64)
        f["masks/gulp_mask_id"] = np.arange(len(MASKS), dtype=np.uint32)
    return Path(path)


def write_per_candidate(path, cand, *, span="zoomed", beam=1, bare=False):
    """A file of `--cutout-layout per-candidate`, or with `bare` one with only
    the attributes that FETCH and `your` know."""
    first, last = cand["channels"]
    with h5py.File(path, "w") as f:
        f["data_freq_time"], f["data_dm_time"] = cand["ft"], cand["dmt"]
        f.attrs.update(
            {
                "cand_id": Path(path).stem,
                "fch1": cand["band"][1] - (STEP / 2),
                "foff": -STEP,
                "nchans": np.int64(last - first + 1),
                "tsamp": TSAMP,
                "tstart": 60000.5,
                "tcand": 1.0,
                "dm": cand["dm"],
                "dm_opt": -1.0,
                "snr": 33.0,
                "snr_opt": -1.0,
                "width": np.int64(cand["width"]),
            }
        )
        if bare:
            return Path(path)
        f["data_freq_time_full"] = cand["full"]
        f.attrs.update(_common(span, "best-full"))
        f.attrs.update(
            {
                "layout": "per-candidate",
                "ibeam": beam,
                "source_name": "FRB",
                "rawdatafile": "/data/b.fil",
                "src_raj": 63636.0,
                "src_dej": -51602.0,
                "mjd_top": 60000.6,
                "samp_idx_best": np.uint64(3),
                "source_row_idx": np.uint64(0),
                "tsamp_ft_out_s": TSAMP * cand["tfactor_ft"],
                "tsamp_dmt_out_s": TSAMP * cand["tfactor_dmt"],
                "dm_min": cand["dm_min"],
                "dm_max": cand["dm_max"],
                "dm_pivot_mhz": cand["pivot"],
                "dmt_extrapolated": np.uint8(cand["extrapolated"]),
                "masked_frac": np.float32(0.25),
            }
        )
        f["geometry/chan_freqs_mhz"] = F_HIGH - (
            (np.arange(NCHANS) + 0.5) * STEP
        )
        f["geometry/static_kill_mask"] = np.zeros(NCHANS, np.uint8)
    return Path(path)


@pytest.fixture
def rng():
    return np.random.default_rng(1)


@pytest.fixture
def cands(rng):
    """Four candidates: sub-band and full band, narrow and wide."""
    specs = [(300.0, 12, 1), (300.0, 12, 0), (50.0, 1, 1), (56.8, 64, 0)]
    return [
        make_candidate(rng, dm=d, width=w, level=v, span="zoomed")
        for d, w, v in specs
    ]


@pytest.fixture
def shard(tmp_path, cands):
    return write_shard(tmp_path / "run_cutouts_0000.h5", cands)


@pytest.fixture
def run(tmp_path, cands):
    """A run of two consolidated files with its manifest, and a stray third
    file from an earlier run."""
    folder = tmp_path / "run"
    folder.mkdir()
    write_shard(folder / "c_cutouts_0000.h5", cands[:3])
    write_shard(folder / "c_cutouts_0001.h5", cands[3:], uid0=3)
    write_shard(folder / "c_cutouts_0002.h5", cands[:1], uid0=90)
    (folder / "c_cutouts.manifest").write_text(
        "# file\tcandidates\nc_cutouts_0000.h5\t3\n\nc_cutouts_0001.h5\t1\n"
    )
    return folder

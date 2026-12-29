"""Read the cutout files of frost.

`CutoutFile` reads one HDF5 file of either layout, `CutoutStore` any mixture
of them: manifests, consolidated files, directories of per-candidate files
and CSV catalogues that point to either. Both hand out `Cutout` objects, so
nothing else needs to know how a candidate was stored.

Frequency always falls along the display axis: index 0 is the top of the band.
"""

from __future__ import annotations

import csv
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

DISP_CONST = 4149.377593360996  # MHz^2 s per pc cm^-3, as frost's

# Names of a per-candidate file's attributes in the candidates group.
_ATTRIBUTE_OF = {
    "dm_best": "dm",
    "snr_best": "snr",
    "width_best": "width",
    "beam_id": "ibeam",
}
_BEAM_COLUMNS = (
    "source_name",
    "rawdatafile",
    "tstart_mjd",
    "src_raj",
    "src_dej",
    "ra_deg",
    "dec_deg",
    "gl_deg",
    "gb_deg",
    "az_start",
    "za_start",
)
# The candidate columns every store has (NaN where a file lacks one).
_INDEX_COLUMNS = (
    "cand_uid",
    "beam_id",
    "snr_best",
    "dm_best",
    "width_best",
    "width_ms",
    "mjd_top",
    "tcand_s",
    "members",
    "subband_level",
    # Edges (MHz) of the whole band, for files that do not record them.
    "full_f_low",
    "full_f_high",
)
_MAX_COARSE_BINS = 1024  # frost coarsens a DM-time plane that sweeps more


def text(value) -> str:
    """A string attribute or fixed-length column entry, without padding."""
    if isinstance(value, bytes):
        return value.rstrip(b"\x00").decode("utf-8", errors="replace")
    return str(value).rstrip("\x00")


def cand_key(name: str) -> str:
    """The candidate id in a file name or path, as classifiers write them."""
    name = re.split(r"[\\/]", name.strip())[-1]
    return re.sub(r"\.(h5|hdf5|png)$", "", name)


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def time_factor(width: int) -> int:
    """Samples per time bin frost chooses for a pulse `width` samples wide."""
    factor = 1
    while 4 * factor <= width:
        factor *= 2
    return factor


def rebin_fraction(values: np.ndarray, nrows: int) -> np.ndarray:
    """Average channels into `nrows` rows, as frost fills a plane's rows.

    With fewer channels than rows, a row takes the channels it overlaps.
    """
    n = len(values)
    if n == 0:
        return np.zeros(nrows, dtype=np.float32)
    edges = np.arange(nrows + 1) * (n / nrows)
    total = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    at = np.interp(edges, np.arange(n + 1), total)
    return (np.diff(at) * (nrows / n)).clip(0.0, 1.0).astype(np.float32)


@dataclass
class Cutout:
    """One candidate: its planes, axes and everything known about it."""

    path: Path
    row: int
    cand_id: str
    ft: np.ndarray  # (time, frequency)
    dmt: np.ndarray  # (dm, time)
    full: np.ndarray | None  # (time, frequency) of the whole band
    zerodm: np.ndarray | None  # (time,)
    meta: dict  # candidate columns
    beam: dict
    attrs: dict  # what the whole file shares
    band: tuple[float, float]  # MHz edges (low, high) of ft and dmt
    full_band: tuple[float, float] | None
    dm_axis: tuple[float, float]  # DM of the first and last row
    dm_pivot_mhz: float
    tsamp_raw: float
    tsamp_ft: float
    tsamp_dmt: float
    disp_const: float = DISP_CONST
    time_bin: int = 128
    dm_row: int = 128
    # Masked share of each frequency row, top of the band first.
    mask: np.ndarray | None = None
    mask_full: np.ndarray | None = None
    assumed: tuple[str, ...] = ()  # what the file does not record

    @property
    def dm(self) -> float:
        return float(self.meta["dm_best"])

    @property
    def snr(self) -> float:
        return float(self.meta["snr_best"])

    @property
    def width(self) -> int:
        """Boxcar width in input samples."""
        return max(1, int(self.meta["width_best"]))

    @property
    def width_s(self) -> float:
        return self.width * self.tsamp_raw

    @property
    def tfactor_ft(self) -> int:
        return max(1, round(self.tsamp_ft / self.tsamp_raw))

    @property
    def tfactor_dmt(self) -> int:
        return max(1, round(self.tsamp_dmt / self.tsamp_raw))

    @property
    def coarse_dmt(self) -> bool:
        """The DM-time plane has a longer time bin than the other planes."""
        return self.tfactor_dmt != self.tfactor_ft

    @property
    def is_full_band(self) -> bool:
        if self.full_band is None:
            return self.full is None
        tol = 1e-3 * (self.full_band[1] - self.full_band[0])
        return all(
            abs(a - b) <= tol
            for a, b in zip(self.band, self.full_band, strict=True)
        )

    def dms(self) -> np.ndarray:
        """DM of every row; the candidate's own is exactly on `dm_row`."""
        return np.linspace(*self.dm_axis, self.dmt.shape[0])


class CutoutFile:
    """One open HDF5 file of cutouts, consolidated or per candidate."""

    def __init__(self, path):
        self.path = Path(path)
        # No cache for whole chunks: a row is read straight from the file.
        self._h5 = h5py.File(self.path, "r", rdcc_nbytes=0, locking=False)
        try:
            self.attrs = {
                k: text(v) if isinstance(v, (bytes, str)) else v
                for k, v in self._h5.attrs.items()
            }
            if not {"data_freq_time", "data_dm_time"} <= set(self._h5):
                raise ValueError(f"{self.path}: not a cutout file")
            self.planes = {
                name: self._h5[name]
                for name in (
                    "data_freq_time",
                    "data_dm_time",
                    "data_freq_time_full",
                    "data_zerodm_time",
                )
                if name in self._h5
            }
            self.consolidated = "candidates" in self._h5
            self._geometry = self._read_geometry()
            if self.consolidated:
                self._open_shard()
            else:
                self.n = 1
                self._columns = None
        except KeyError as error:
            self.close()
            raise ValueError(
                f"{self.path}: incomplete cutout file ({error})"
            ) from error
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> CutoutFile:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __len__(self) -> int:
        return self.n

    # -- opening -----------------------------------------------------------

    def _read_geometry(self) -> dict | None:
        """The channels, with frequency falling, and the static mask."""
        if "geometry" not in self._h5:
            return None
        freqs = self._h5["geometry/chan_freqs_mhz"][:].astype(np.float64)
        static = self._h5["geometry/static_kill_mask"][:] != 0
        if len(freqs) > 1:
            step = float(abs(freqs[-1] - freqs[0])) / (len(freqs) - 1)
        else:
            step = abs(float(self.attrs.get("foff_raw_mhz", 1.0)))
        ascending = len(freqs) > 1 and freqs[1] > freqs[0]
        return {
            "freqs": freqs,
            "stored_static": self._h5["geometry/static_kill_mask"][:],
            "nchans": len(freqs),
            "step": step,
            "low": float(freqs.min() - (0.5 * step)),
            "high": float(freqs.max() + (0.5 * step)),
            "ascending": ascending,
            "static": static[::-1] if ascending else static,
        }

    def _open_shard(self) -> None:
        group = self._h5["candidates"]
        stored = self.planes["data_freq_time"].shape[0]
        self.n = min(stored, int(self.attrs.get("n_valid", stored)))
        if self.n == 0:  # of a run that stopped early: no columns yet
            self._columns = {"cand_id": np.empty(0, dtype=object)}
            return
        columns = {name: group[name][: self.n] for name in group}
        if any(len(values) != self.n for values in columns.values()):
            raise ValueError(f"{self.path}: columns of different lengths")
        # The names become file names: no directories in them.
        columns["cand_id"] = np.array(
            [cand_key(text(x)) for x in columns["cand_id"].tolist()],
            dtype=object,
        )
        tsamp = float(self.attrs["tsamp_raw_s"])
        columns["width_ms"] = columns["width_best"] * tsamp * 1e3
        self._columns = columns
        beams = self._h5["beams"]
        table = {
            name: beams[name][:].tolist()
            for name in ("beam_id", *_BEAM_COLUMNS)
            if name in beams
        }
        self._beams = {
            int(beam): {
                name: text(col[i]) if isinstance(col[i], bytes) else col[i]
                for name, col in table.items()
            }
            for i, beam in enumerate(table["beam_id"])
        }
        self._masks = None
        if "masks" in self._h5:
            self._masks = {
                name: self._h5["masks"][name][:]
                for name in (
                    "dynamic_masks",
                    "gulp_beam_id",
                    "gulp_epoch",
                    "gulp_mask_id",
                )
            }

    # -- the index ---------------------------------------------------------

    def columns(self) -> dict[str, np.ndarray]:
        """Candidate columns; those of a per-candidate file have one row."""
        if self._columns is None:
            meta = self._attribute_meta()
            raw = self._per_candidate_times(meta)[0]
            meta["width_ms"] = meta["width_best"] * raw * 1e3
            ids = np.array([self._own_id()], dtype=object)
            self._columns = {k: np.array([v]) for k, v in meta.items()}
            self._columns["cand_id"] = ids
        return self._columns

    def _own_id(self) -> str:
        return cand_key(str(self.attrs.get("cand_id", self.path.stem)))

    def _attribute_meta(self) -> dict:
        """The attributes of a per-candidate file as candidate columns."""
        meta = {
            k: v
            for k, v in self.attrs.items()
            if np.isscalar(v) and not isinstance(v, str)
        }
        for column, name in _ATTRIBUTE_OF.items():
            if name in self.attrs:
                meta[column] = meta.pop(name)
        # In a consolidated file, `dm` and `snr` are the widest member's.
        for column, name in (("dm", "dm_wide"), ("snr", "snr_wide")):
            if name in meta:
                meta[column] = meta.pop(name)
        for column in ("dm_best", "snr_best", "width_best"):
            if column not in meta:
                raise ValueError(
                    f"{self.path}: no attribute '{_ATTRIBUTE_OF[column]}'"
                )
        if "tcand_s" not in meta:
            meta["tcand_s"] = self._top_seconds(meta)
        return meta

    def _band_edges(self) -> tuple[float, float]:
        """Edges (MHz) of the band that a per-candidate file covers."""
        a = self.attrs
        fch1, foff = as_float(a.get("fch1")), as_float(a.get("foff"))
        edge = fch1 - (0.5 * foff)
        span = as_float(a.get("nchans", 0)) * foff
        return min(edge, edge + span), max(edge, edge + span)

    def _top_seconds(self, meta: dict) -> float:
        """Pulse centre at the top of the whole band. `tcand` is at the top
        of the file's own, but in an export already at that of the whole."""
        tcand = as_float(meta.get("tcand"))
        top = self._band_edges()[1]
        if self._geometry is None or self._is_export() or not top > 0:
            return tcand
        disp_const = float(self.attrs.get("disp_const", DISP_CONST))
        lag = top**-2 - self._geometry["high"] ** -2
        return tcand - (disp_const * float(meta["dm_best"]) * lag)

    # -- masks -------------------------------------------------------------

    def _masked_channels(self, meta: dict) -> np.ndarray | None:
        """Masked share of every channel over the candidate's gulps,
        frequency falling."""
        geometry = self._geometry
        if geometry is None:
            return None
        static = geometry["static"].astype(np.float32)
        if not self.consolidated or self._masks is None:
            return static
        m = self._masks
        used = (
            (m["gulp_beam_id"] == meta["beam_id"])
            & (m["gulp_epoch"] >= meta["mask_epoch_begin"])
            & (m["gulp_epoch"] <= meta["mask_epoch_end"])
        )
        if not used.any():
            return static
        bits = np.unpackbits(
            m["dynamic_masks"][m["gulp_mask_id"][used]],
            axis=1,
            bitorder="big",
        )[:, : geometry["nchans"]]
        share = bits.mean(axis=0, dtype=np.float32)
        if geometry["ascending"]:
            share = share[::-1]
        return np.maximum(share, static)

    def _mask_rows(self, meta, band, nrows):
        """The masks as rows of the band's plane and of the full plane."""
        channels = self._masked_channels(meta)
        if channels is None:
            return None, None
        g = self._geometry
        first = round((g["high"] - band[1]) / g["step"])
        last = round((g["high"] - band[0]) / g["step"])
        first = min(max(first, 0), g["nchans"] - 1)
        last = min(max(last, first + 1), g["nchans"])
        return (
            rebin_fraction(channels[first:last], nrows),
            rebin_fraction(channels, nrows),
        )

    def channels(self) -> dict | None:
        """Frequencies, step and static mask of the channels, as stored."""
        g = self._geometry
        if g is None:
            return None
        return {
            "freqs": g["freqs"],
            "step": g["step"],
            "static": g["stored_static"],
        }

    # -- reading -----------------------------------------------------------

    def _plane(self, name: str, row: int) -> np.ndarray | None:
        data = self.planes.get(name)
        if data is None:
            return None
        values = data[row] if self.consolidated else data[()]
        return np.nan_to_num(np.asarray(values, dtype=np.float32), copy=False)

    def read(self, row: int = 0, known: dict | None = None) -> Cutout:
        """The candidate at `row`. `known` fills in values that the file does
        not have, for example from a catalogue."""
        if not 0 <= row < self.n:
            raise IndexError(f"{self.path}: no candidate {row} of {self.n}")
        planes = {
            "ft": self._plane("data_freq_time", row),
            "dmt": self._plane("data_dm_time", row),
            "full": self._plane("data_freq_time_full", row),
            "zerodm": self._plane("data_zerodm_time", row),
        }
        if self.consolidated:
            return self._read_row(row, planes)
        return self._read_per_candidate(planes, known or {})

    def _read_row(self, row: int, planes: dict) -> Cutout:
        meta = {
            k: v[row].item() if isinstance(v[row], np.generic) else v[row]
            for k, v in self._columns.items()
        }
        a, g = self.attrs, self._geometry
        whole = (g["low"], g["high"])
        band = whole
        if a.get("subband_mode") != "full":
            # Inclusive channels in stored order.
            lo, hi = meta["chan_begin_best"], meta["chan_end_best"]
            if not g["ascending"]:
                lo, hi = g["nchans"] - 1 - hi, g["nchans"] - 1 - lo
            band = (
                g["low"] + (lo * g["step"]),
                g["low"] + ((hi + 1) * g["step"]),
            )
        mask, mask_full = self._mask_rows(meta, band, planes["ft"].shape[1])
        return Cutout(
            path=self.path,
            row=row,
            cand_id=meta["cand_id"],
            **planes,
            meta=meta,
            beam=self._beams.get(int(meta["beam_id"]), {}),
            attrs=a,
            band=band,
            full_band=whole,
            dm_axis=(meta["dm_min"], meta["dm_max"]),
            dm_pivot_mhz=meta["dm_pivot_mhz"],
            tsamp_raw=float(a["tsamp_raw_s"]),
            tsamp_ft=meta["tsamp_ft_out_s"],
            tsamp_dmt=meta["tsamp_dmt_out_s"],
            disp_const=float(a.get("disp_const", DISP_CONST)),
            time_bin=int(a.get("cand_time_bin", planes["ft"].shape[0] // 2)),
            dm_row=int(a.get("cand_dm_row", planes["dmt"].shape[0] // 2)),
            mask=mask,
            mask_full=mask_full,
        )

    def _per_candidate_times(self, meta: dict) -> tuple[float, float, list]:
        """Seconds per input sample and per frequency-time bin."""
        tsamp = as_float(self.attrs.get("tsamp"))
        if not (math.isfinite(tsamp) and tsamp > 0):
            raise ValueError(f"{self.path}: no usable tsamp")
        width = max(1, int(meta["width_best"]))
        if "tsamp_ft_out_s" in meta:
            return tsamp, float(meta["tsamp_ft_out_s"]), []
        if self._is_export():
            return tsamp / time_factor(width), tsamp, []
        # `your` averages time by half the width.
        return tsamp, tsamp * max(1, width // 2), ["time bin"]

    def _is_export(self) -> bool:
        """A candidate copied out of a consolidated file with FETCH's
        attributes only; its `tsamp` is that of the plane."""
        return "schema_version" not in self.attrs and "mjd_top" in self.attrs

    def _read_per_candidate(self, planes: dict, known: dict) -> Cutout:
        a = self.attrs
        meta = {**known, **self._attribute_meta()}
        disp_const = float(a.get("disp_const", DISP_CONST))
        raw, tsamp_ft, assumed = self._per_candidate_times(meta)
        meta["width_ms"] = meta["width_best"] * raw * 1e3

        band = self._band_edges()
        if not (band[0] > 0 and band[1] > band[0]):
            raise ValueError(f"{self.path}: no usable fch1, foff and nchans")
        g = self._geometry
        whole = (g["low"], g["high"]) if g else None
        if whole is None and "full_f_low" in meta and "full_f_high" in meta:
            whole = (float(meta["full_f_low"]), float(meta["full_f_high"]))

        dm = float(meta["dm_best"])
        if "dm_min" in meta and "dm_max" in meta:
            dm_axis = (float(meta["dm_min"]), float(meta["dm_max"]))
            pivot = float(meta["dm_pivot_mhz"])
            tsamp_dmt = float(meta["tsamp_dmt_out_s"])
        else:
            # FETCH's axis: 0 to twice the DM, lined up at the band's top.
            nrows = planes["dmt"].shape[0]
            dm_axis = (0.0, dm * (nrows - 1) / (nrows // 2))
            pivot = band[1]
            tsamp_dmt = tsamp_ft
            assumed.append("DM axis")
            if self._is_export():
                sweep = disp_const * dm * (band[0] ** -2 - band[1] ** -2)
                while 2.0 * sweep / tsamp_dmt > _MAX_COARSE_BINS:
                    tsamp_dmt *= 2.0
        mask, mask_full = self._mask_rows(meta, band, planes["ft"].shape[1])
        beam = {name: a[name] for name in _BEAM_COLUMNS if name in a}
        beam.setdefault("tstart_mjd", as_float(a.get("tstart")))
        return Cutout(
            path=self.path,
            row=0,
            cand_id=self._own_id(),
            **planes,
            meta=meta,
            beam=beam,
            attrs=a,
            band=band,
            full_band=whole,
            dm_axis=dm_axis,
            dm_pivot_mhz=pivot,
            tsamp_raw=raw,
            tsamp_ft=tsamp_ft,
            tsamp_dmt=tsamp_dmt,
            disp_const=disp_const,
            time_bin=int(a.get("cand_time_bin", planes["ft"].shape[0] // 2)),
            dm_row=int(a.get("cand_dm_row", planes["dmt"].shape[0] // 2)),
            mask=mask,
            mask_full=mask_full,
            assumed=tuple(assumed),
        )


class FileCache:
    """Keeps the files read last open, for one process."""

    def __init__(self, limit: int = 64):
        self._limit = limit
        self._files: OrderedDict[Path, CutoutFile] = OrderedDict()

    def get(self, path) -> CutoutFile:
        path = Path(path)
        file = self._files.get(path)
        if file is None:
            file = self._files[path] = CutoutFile(path)
            while len(self._files) > self._limit:
                self._files.popitem(last=False)[1].close()
        self._files.move_to_end(path)
        return file

    def close(self) -> None:
        while self._files:
            self._files.popitem()[1].close()


# ---------------------------------------------------------------------------
# Inputs


def read_manifest(path) -> list[tuple[Path, int | None]]:
    """The files a manifest lists, with their candidate counts."""
    path = Path(path)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        count = int(fields[1]) if len(fields) > 1 else None
        out.append((path.parent / fields[0], count))
    return out


def _files_in(directory: Path, recursive: bool) -> list[Path]:
    """The cutout files of a directory. A manifest has the last word on the
    consolidated files beside it: others are left over from earlier runs."""
    glob = directory.rglob if recursive else directory.glob
    listed: dict[Path, list[Path]] = {}
    for manifest in sorted(glob("*.manifest")):
        listed.setdefault(manifest.parent, []).extend(
            p for p, _ in read_manifest(manifest)
        )
    out = [p for paths in listed.values() for p in paths]
    out += [p for p in sorted(glob("*.h5")) if p.parent not in listed]
    return out


@dataclass
class _Catalogue:
    """The candidates a CSV file points to, one per row."""

    paths: list[Path] = field(default_factory=list)
    rows: list[int] = field(default_factory=list)
    values: list[dict] = field(default_factory=list)


def _read_catalogue(path: Path) -> _Catalogue:
    out = _Catalogue()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        names = set(reader.fieldnames or ())
        exists: dict[Path, bool] = {}

        def find(*candidates):
            for candidate in candidates:
                if candidate not in exists:
                    exists[candidate] = candidate.is_file()
                if exists[candidate]:
                    return candidate
            return None

        for number, line in enumerate(reader, start=2):
            where, row = None, 0
            for column in ("h5_path", "path"):
                if line.get(column):
                    where = where or find(path.parent / line[column])
            index = line.get("shard_idx") or line.get("row_idx")
            if where is None and line.get("shard") and index:
                where, row = find(path.parent / line["shard"]), int(index)
            if where is None and line.get("candidate"):
                name = Path(line["candidate"])
                where = find(
                    path.parent / name, path.parent / "accepted_h5" / name.name
                )
                row = 0
            if where is None:
                raise FileNotFoundError(
                    f"{path}:{number}: the cutout of this row is missing "
                    f"(columns: {', '.join(sorted(names))})"
                )
            out.paths.append(where)
            out.rows.append(row)
            out.values.append(line)
    return out


class CutoutStore:
    """Every candidate of one or more inputs, numbered from 0.

    An input is a `.manifest`, a consolidated or per-candidate `.h5` file, a
    directory of them or a CSV catalogue. `columns` holds one array per
    candidate column for sorting and filtering, and `scores` whatever
    classifier results a catalogue has.
    """

    def __init__(self, inputs, *, recursive: bool = False):
        if isinstance(inputs, (str, Path)):
            inputs = [inputs]
        self._lock = threading.Lock()
        self._closed = False
        self._cache = FileCache()
        self.paths: list[Path] = []
        self._path_index: dict[Path, int] = {}
        self._added: dict[int, set[int]] = {}  # rows by file
        self._blocks: list[tuple[int, np.ndarray, dict]] = []
        self.scores: list[dict] = []
        try:
            for item in inputs:
                self._add_input(Path(item), recursive)
        except BaseException:
            self.close()
            raise
        self._finish()

    def _add_input(self, path: Path, recursive: bool) -> None:
        if path.is_dir():
            files = _files_in(path, recursive)
            if not files:
                hint = "" if recursive else " (try --recursive)"
                raise FileNotFoundError(f"No cutout files in {path}{hint}")
        elif not path.is_file():
            raise FileNotFoundError(f"No such file or directory: {path}")
        elif path.suffix == ".manifest":
            files = [p for p, count in read_manifest(path) if count != 0]
        elif path.suffix == ".csv":
            self._add_catalogue(_read_catalogue(path))
            return
        else:
            files = [path]
        for file in files:
            self._add_file(file)

    def _index_of(self, path: Path) -> int:
        real = path.resolve()
        if real not in self._path_index:
            self._path_index[real] = len(self.paths)
            self.paths.append(path)
        return self._path_index[real]

    def _add_file(self, path: Path) -> None:
        index = self._index_of(path)
        added = self._added.setdefault(index, set())
        file = self._cache.get(path)
        rows = np.array([i for i in range(file.n) if i not in added], int)
        added.update(rows.tolist())
        columns = {k: v[rows] for k, v in file.columns().items()}
        self._blocks.append((index, rows, columns))

    def _add_catalogue(self, catalogue: _Catalogue) -> None:
        sizes: dict[Path, int] = {}
        for path, row, line in zip(
            catalogue.paths, catalogue.rows, catalogue.values, strict=True
        ):
            index = self._index_of(path)
            # Row 0 may be of one of many per-candidate files: not opened.
            if row != 0:
                if path not in sizes:
                    sizes[path] = len(self._cache.get(path))
                if not 0 <= row < sizes[path]:
                    raise ValueError(
                        f"{path}: no candidate {row} of {sizes[path]}"
                    )
            wanted = ("dm_best", "snr_best", "width_best")
            name = line.get("cand_id") or line.get("candidate")
            if name and all(line.get(k) for k in wanted):
                columns = {
                    k: np.array([as_float(line[k])])
                    for k in _INDEX_COLUMNS
                    if line.get(k)
                }
                columns["cand_id"] = np.array([cand_key(name)], dtype=object)
            else:
                file = self._cache.get(path)
                if len(file) == 0:
                    raise ValueError(f"{path}: no candidates")
                every = file.columns()
                columns = {k: v[row : row + 1] for k, v in every.items()}
            self._blocks.append((index, np.array([row]), columns))
            self._added.setdefault(index, set()).add(row)
            self.scores.append(line)

    def _finish(self) -> None:
        blocks = self._blocks
        sizes = [len(rows) for _, rows, _ in blocks]
        self.file_of = np.repeat(
            np.array([i for i, _, _ in blocks], dtype=np.int64), sizes
        )
        self.row_of = np.concatenate(
            [rows for _, rows, _ in blocks] or [np.empty(0, np.int64)]
        ).astype(np.int64)
        self.columns = {}
        for name in _INDEX_COLUMNS:
            parts = [
                np.asarray(columns[name], dtype=np.float64)
                if name in columns
                else np.full(size, np.nan)
                for (_, _, columns), size in zip(blocks, sizes, strict=True)
            ]
            self.columns[name] = np.concatenate(parts or [np.empty(0)])
        self.cand_ids = [
            name for _, _, columns in blocks for name in columns["cand_id"]
        ]
        # Scores belong to rows only when every input was a catalogue.
        if len(self.scores) != len(self):
            keyed = {
                cand_key(s.get("cand_id") or s.get("candidate") or ""): s
                for s in self.scores
            }
            self.scores = (
                [keyed.get(name, {}) for name in self.cand_ids]
                if keyed
                else []
            )
        self._blocks = []

    def __len__(self) -> int:
        return len(self.row_of)

    def locate(self, index: int) -> tuple[Path, int]:
        """File and row of candidate `index`."""
        return self.paths[self.file_of[index]], int(self.row_of[index])

    def known(self, index: int) -> dict:
        """What the index has on a candidate, to fill gaps in its file."""
        return {
            k: v[index].item()
            for k, v in self.columns.items()
            if not math.isnan(v[index])
        }

    def _open(self, path: Path) -> CutoutFile:
        """Call with the lock held."""
        if self._closed:
            raise ValueError("the cutout files are closed")
        return self._cache.get(path)

    def read(self, index: int) -> Cutout:
        if not 0 <= index < len(self):
            raise IndexError(f"No candidate {index} of {len(self)}")
        path, row = self.locate(index)
        with self._lock:
            return self._open(path).read(row, self.known(index))

    def planes(self, indices: range):
        """Raw frequency-time and DM-time planes of consecutive candidates,
        reading rows that lie together at once."""
        first = indices.start
        while first < indices.stop:
            path, row = self.locate(first)
            last = first + 1
            while last < indices.stop and self.locate(last) == (
                path,
                row + last - first,
            ):
                last += 1
            with self._lock:
                file = self._open(path)
                blocks = [
                    data[row : row + last - first]
                    if file.consolidated
                    else data[()][None]
                    for data in (
                        file.planes["data_freq_time"],
                        file.planes["data_dm_time"],
                    )
                ]
            yield from zip(*blocks, strict=True)
            first = last

    def channels(self, index: int) -> dict | None:
        """`CutoutFile.channels` of a candidate's file, if consolidated."""
        with self._lock:
            file = self._open(self.locate(index)[0])
            return file.channels() if file.consolidated else None

    def per_candidate_file(self) -> Path | None:
        """The first file that is not consolidated, if there is one."""
        with self._lock:
            for path in self.paths:
                if not self._open(path).consolidated:
                    return path
        return None

    def attrs(self) -> dict:
        """The attributes of the first file."""
        with self._lock:
            return self._open(self.paths[0]).attrs if self.paths else {}

    def beams(self) -> list[int]:
        ids = self.columns["beam_id"]
        return sorted({int(x) for x in ids[~np.isnan(ids)]})

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cache.close()

    def __enter__(self) -> CutoutStore:
        return self

    def __exit__(self, *_) -> None:
        self.close()

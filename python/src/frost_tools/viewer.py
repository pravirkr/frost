"""The server behind frost-view.

It listens on this machine only, reads candidates straight from the cutout
files, and keeps the labels in an SQLite file. The page is
`static/index.html`.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import matplotlib
import numpy as np

from frost_tools.analytics import describe, diagnose, mjd_to_utc
from frost_tools.catalog import (
    LABELS,
    LabelStore,
    Scores,
    Selection,
    join_scores,
)
from frost_tools.plotter import Style, save_plot, warnings_of
from frost_tools.schema import CutoutStore, as_float, cand_key

EXPORT_COLUMNS = (
    "cand_uid",
    "cand_id",
    "shard",
    "row_idx",
    "beam_id",
    "dm_best",
    "snr_best",
    "width_best",
    "mjd_top",
    "fetch_prob",
    "label",
    "note",
    "updated_utc",
)
NO_DATA = -32768  # code of a pixel without data
_MAX_BODY = 1 << 16


class NotFoundError(LookupError):
    """A candidate or a page that does not exist."""


def _finite(value, digits=6):
    """A number JSON can hold, or None."""
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _whole(value) -> int | None:
    return int(value) if math.isfinite(value) else None


def _base64(values: np.ndarray) -> str:
    return base64.b64encode(values).decode("ascii")


def encode_plane(plane: np.ndarray) -> dict:
    """A plane as 16-bit codes: value = offset + scale * code. Zeros, which
    frost writes where there are no data, get a code of their own."""
    values = plane.astype(np.float64)  # a narrow range far from 0 needs it
    low, high = float(values.min()), float(values.max())
    scale = (high - low) / 65534.0 or 1.0
    offset = 0.5 * (low + high)
    codes = np.rint((values - offset) / scale).clip(-32767, 32767)
    codes = codes.astype("<i2")
    codes[plane == 0.0] = NO_DATA
    return {
        "shape": plane.shape,
        "scale": scale,
        "offset": offset,
        "data": _base64(np.ascontiguousarray(codes)),
    }


def _curve(values: np.ndarray | None) -> str | None:
    """float32 values, so that NaN survives."""
    if values is None:
        return None
    return _base64(np.ascontiguousarray(values, dtype="<f4"))


class CutoutSource:
    """Candidates read from cutout files."""

    kind = "cutouts"

    def __init__(self, inputs, fetch_csv=(), *, recursive=False):
        self.store = CutoutStore(inputs, recursive=recursive)
        self.scores, self.models = join_scores(self.store, fetch_csv)
        self.ids = self.store.cand_ids
        self.columns = self.store.columns

    def summary(self) -> dict:
        store = self.store
        beam = store.read(0).beam
        return {
            "source": beam.get("source_name"),
            "telescope": store.attrs().get("telescope"),
            "start_utc": mjd_to_utc(as_float(beam.get("tstart_mjd"))),
            "files": len(store.paths),
            "beams": store.beams(),
        }

    def locate(self, index: int) -> tuple[str, int]:
        path, row = self.store.locate(index)
        return str(path.resolve()), row

    def candidate(self, index: int) -> dict:
        cut = self.store.read(index)
        diag = diagnose(cut)
        full = None if cut.full is None or cut.is_full_band else cut.full
        planes = {
            "ft": encode_plane(cut.ft.T),
            "dmt": encode_plane(cut.dmt),
        }
        if full is not None:
            planes["full"] = encode_plane(full.T)
        return {
            "facts": describe(cut),
            "warnings": warnings_of(cut),
            "planes": planes,
            "axes": {
                "time_bin": cut.time_bin,
                "tsamp_ft_ms": cut.tsamp_ft * 1e3,
                "tsamp_dmt_ms": cut.tsamp_dmt * 1e3,
                "coarse_dmt": cut.coarse_dmt,
                "band": cut.band,
                "full_band": cut.full_band,
                "wide_band": [
                    _finite(cut.meta.get("f_low")),
                    _finite(cut.meta.get("f_high")),
                ],
                "dm_axis": cut.dm_axis,
                "dm": cut.dm,
                "half_bins": diag.half_bins,
            },
            "curves": {
                "profile": _curve(diag.profile),
                "zerodm": _curve(diag.zerodm),
                "spectrum_on": _curve(diag.spectrum_on),
                "spectrum_off": _curve(diag.spectrum_off),
                "spectrum_sigma": _curve(diag.spectrum_sigma),
                "dm_curve": _curve(diag.dm_curve),
                "dm_theory": _curve(diag.dm_theory),
                "mask": _curve(cut.mask),
                "mask_full": _curve(cut.mask_full),
            },
        }

    def save_png(self, index: int, path: Path, label: str, cmap: str) -> None:
        cut = self.store.read(index)
        save_plot(cut, path, Style(cmap=cmap), self.scores[index], label)

    def close(self) -> None:
        self.store.close()


class PngSource:
    """Candidates that exist only as plots of any program."""

    kind = "png"

    def __init__(self, directory, fetch_csv=(), *, recursive=False):
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"No such directory: {directory}")
        glob = directory.rglob if recursive else directory.glob
        self.paths = sorted(glob("*.png"))
        if not self.paths:
            raise FileNotFoundError(f"No PNG files in {directory}")
        self.ids = [cand_key(p.name) for p in self.paths]
        scores = Scores()
        for path in fetch_csv or ():
            scores.read(path)
        self.scores = [scores.of(name) for name in self.ids]
        self.models = sorted(scores.models)

        # frost's own names say this much.
        def named(pattern):
            found = [re.search(pattern, name) for name in self.ids]
            return np.array([float(m[1]) if m else math.nan for m in found])

        number = r"(\d+(?:\.\d+)?)"
        unknown = np.full(len(self.paths), math.nan)
        self.columns = {
            "cand_uid": unknown,
            "beam_id": named(r"_b(\d+)(?:_|$)"),
            "snr_best": named(rf"_snr_{number}"),
            "dm_best": named(rf"_dm_{number}"),
            "width_best": unknown,
            "width_ms": unknown,
            "mjd_top": unknown,
            "tcand_s": named(rf"_tcand_{number}"),
            "members": unknown,
            "subband_level": unknown,
        }

    def summary(self) -> dict:
        beams = self.columns["beam_id"]
        return {
            "source": None,
            "telescope": None,
            "start_utc": "-",
            "files": len(self.paths),
            "beams": sorted({int(b) for b in beams[~np.isnan(beams)]}),
        }

    def locate(self, index: int) -> tuple[str, int]:
        return str(self.paths[index].resolve()), 0

    def candidate(self, index: int) -> dict:
        # The address changes with the file, so browsers may keep the image.
        stat = self.paths[index].stat()
        version = f"{stat.st_ino:x}-{stat.st_mtime_ns:x}-{stat.st_size:x}"
        return {"png": f"/api/png/{index}?v={version}"}

    def png(self, index: int) -> bytes:
        return self.paths[index].read_bytes()

    def close(self) -> None:
        pass


class Viewer:
    """What the pages ask for, apart from HTTP."""

    def __init__(self, source, labels: LabelStore, png_dir=None):
        self.source = source
        self.labels = labels
        self.png_dir = Path(png_dir) if png_dir else None
        self._lock = threading.Lock()
        self._index_of = {name: i for i, name in enumerate(source.ids)}
        self._labelled = {
            name: row
            for name, row in labels.all().items()
            if name in self._index_of
        }

    def __len__(self) -> int:
        return len(self.source.ids)

    def _check(self, index: int) -> None:
        if not 0 <= index < len(self):
            raise NotFoundError(f"No candidate {index} of {len(self)}")

    def _label(self, name: str) -> tuple[str, str]:
        """Label and note. Call with the lock held."""
        row = self._labelled.get(name) or {}
        return row.get("label") or "", row.get("note") or ""

    def counts(self) -> dict:
        with self._lock:
            # A candidate can be there twice, cut out in two ways.
            given = [self._label(name)[0] for name in self.source.ids]
        counts = {name: given.count(name) for name in LABELS}
        counts["unlabeled"] = len(self) - sum(counts.values())
        return counts

    def summary(self) -> dict:
        return {
            **self.source.summary(),
            "kind": self.source.kind,
            "total": len(self),
            "models": self.source.models,
            "labels_file": str(self.labels.path),
            "png_dir": str(self.png_dir.resolve()) if self.png_dir else None,
            "can_save_png": self.png_dir is not None
            and self.source.kind == "cutouts",
            "counts": self.counts(),
        }

    def listing(self, query: dict[str, str]) -> dict:
        def number(name, kind=float):
            value = query.get(name, "")
            return kind(value) if value != "" else None

        source = self.source
        label = query.get("label", "")
        with self._lock:
            labels = [self._label(name)[0] for name in source.ids]
        chosen = Selection(
            snr_min=number("snr_min"),
            dm_min=number("dm_min"),
            dm_max=number("dm_max"),
            beam=number("beam", int),
            prob_min=number("fetch_min"),
            min_votes=number("votes_min", int),
            labels=tuple(label.split(",")) if label else None,
        ).apply(source.columns, source.scores, labels)

        key = query.get("sort") or "snr_best"
        if key == "index":
            values = np.arange(len(self), dtype=np.float64)
        elif key in ("fetch_prob", "votes"):
            name = "prob" if key == "fetch_prob" else key
            values = np.array(
                [s.get(name, math.nan) for s in source.scores], dtype=float
            )
        elif key in source.columns:
            values = source.columns[key]
        else:
            raise ValueError(f"Cannot sort by '{key}'")
        order = query.get("order") or "desc"
        if order not in ("asc", "desc"):
            raise ValueError("order is asc or desc")
        values = values[chosen]
        # Those without a value come last either way.
        ranked = np.argsort(
            values if order == "asc" else -values, kind="stable"
        )
        columns = source.columns
        rows = []
        for i in chosen[ranked].tolist():
            score = source.scores[i]
            rows.append(
                {
                    "idx": i,
                    "cand_uid": _whole(columns["cand_uid"][i]),
                    "cand_id": source.ids[i],
                    "beam_id": _whole(columns["beam_id"][i]),
                    "snr_best": _finite(columns["snr_best"][i], 2),
                    "dm_best": _finite(columns["dm_best"][i], 3),
                    "width_ms": _finite(columns["width_ms"][i], 3),
                    "fetch_prob": _finite(score.get("prob"), 4),
                    "votes": score.get("votes"),
                    "label": labels[i],
                }
            )
        return {"total": len(self), "candidates": rows}

    def candidate(self, index: int) -> dict:
        self._check(index)
        name = self.source.ids[index]
        with self._lock:
            label, note = self._label(name)
        score = self.source.scores[index]
        return {
            "idx": index,
            "cand_id": name,
            "label": label,
            "note": note,
            "probs": score.get("probs", {}),
            "votes": score.get("votes"),
            **self.source.candidate(index),
        }

    def set_label(self, body: dict) -> dict:
        index = body.get("idx")
        label, note = body.get("label", ""), body.get("note")
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError("idx is not an integer")
        if not isinstance(label, str) or not isinstance(
            note, (str, type(None))
        ):
            raise ValueError("label and note are text")
        self._check(index)
        name = self.source.ids[index]
        shard, row = self.source.locate(index)
        uid = _whole(self.source.columns["cand_uid"][index])
        with self._lock:
            if note is None:
                note = self._label(name)[1]
            self.labels.set(
                name,
                label,
                note,
                cand_uid=uid,
                shard=shard,
                row_idx=row,
            )
            if label or note:
                self._labelled[name] = {"label": label, "note": note}
            else:
                self._labelled.pop(name, None)
        return {
            "idx": index,
            "label": label,
            "note": note,
            "counts": self.counts(),
        }

    def save_png(self, index: int, values: dict) -> dict:
        self._check(index)
        if self.png_dir is None or self.source.kind != "cutouts":
            raise ValueError("this viewer does not save plots")
        cmap = values.get("cmap", Style.cmap)
        if not isinstance(cmap, str) or cmap not in matplotlib.colormaps:
            raise ValueError(f"no colour map {cmap!r}")
        name = self.source.ids[index]
        self.png_dir.mkdir(parents=True, exist_ok=True)
        path = self.png_dir / f"{name}.png"
        with self._lock:
            label = self._label(name)[0]
        self.source.save_png(index, path, label, cmap)
        return {"path": str(path)}

    def png(self, index: int) -> bytes:
        self._check(index)
        if self.source.kind != "png":
            raise NotFoundError("no such page")
        return self.source.png(index)

    def export_csv(self) -> str:
        """Every labelled candidate; a CSV catalogue for the other tools."""
        out = io.StringIO()
        writer = csv.DictWriter(out, EXPORT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        columns = self.source.columns
        for name, row in sorted(
            self.labels.all().items(),
            key=lambda item: self._index_of.get(item[0], len(self)),
        ):
            index = self._index_of.get(name)
            if index is None or not row["label"]:
                continue
            shard, row_idx = self.source.locate(index)
            values = {
                k: _finite(columns[k][index], 9)
                for k in ("dm_best", "snr_best", "mjd_top")
            }
            for k in ("cand_uid", "beam_id", "width_best"):
                values[k] = _whole(columns[k][index])
            writer.writerow(
                {
                    **values,
                    "cand_id": name,
                    "shard": shard,
                    "row_idx": row_idx,
                    "fetch_prob": _finite(
                        self.source.scores[index].get("prob")
                    ),
                    "label": row["label"],
                    "note": row["note"],
                    "updated_utc": row["updated_utc"],
                }
            )
        return out.getvalue()

    def close(self) -> None:
        self.source.close()
        self.labels.close()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Headers and body leave in one packet, without waiting for the client.
    wbufsize = -1
    disable_nagle_algorithm = True

    def log_message(self, *_args) -> None:
        pass

    @property
    def viewer(self) -> Viewer:
        return self.server.viewer

    def _send(
        self,
        body,
        content="application/json",
        status=HTTPStatus.OK,
        cache="no-store",
        **headers,
    ):
        if not isinstance(body, bytes):
            if content == "application/json":
                body = json.dumps(body, allow_nan=False)
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.close_connection:
            self.send_header("Connection", "close")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _local(self) -> bool:
        """Refuse other names for this machine, and pages from elsewhere: they
        could reach the viewer through the browser."""
        here = ("localhost", "127.0.0.1")
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
        origin = self.headers.get("Origin")
        if host in here and (
            origin is None or urlsplit(origin).hostname in here
        ):
            return True
        self.close_connection = True
        self._send({"error": "use localhost"}, status=HTTPStatus.FORBIDDEN)
        return False

    def _answer(self, respond) -> None:
        if not self._local():
            return
        try:
            respond()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except NotFoundError as error:
            self._send({"error": str(error)}, status=HTTPStatus.NOT_FOUND)
        except ValueError as error:
            self._send({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as error:
            print(f"frost-view: {self.path}: {error}", file=sys.stderr)
            self._send(
                {"error": str(error)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    @staticmethod
    def _index(path: str, prefix: str) -> int | None:
        rest = path.removeprefix(prefix)
        return int(rest) if rest != path and rest.isdecimal() else None

    def _get(self) -> None:
        url = urlsplit(self.path)
        viewer = self.viewer
        if url.path == "/":
            self._send(self.server.page, "text/html; charset=utf-8")
        elif url.path == "/api/summary":
            self._send(viewer.summary())
        elif url.path == "/api/list":
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            self._send(viewer.listing(query))
        elif url.path == "/api/export.csv":
            self._send(
                viewer.export_csv(),
                "text/csv; charset=utf-8",
                Content_Disposition='attachment; filename="frost_labels.csv"',
            )
        elif (i := self._index(url.path, "/api/candidate/")) is not None:
            self._send(viewer.candidate(i))
        elif (i := self._index(url.path, "/api/png/")) is not None:
            self._send(
                viewer.png(i), "image/png", cache="private, max-age=86400"
            )
        else:
            raise NotFoundError("no such page")

    def _post(self) -> None:
        # A body of unknown length would be read as the next request.
        length = self.headers.get("Content-Length") or "0"
        if "Transfer-Encoding" in self.headers or not re.fullmatch(
            "[0-9]+", length
        ):
            self.close_connection = True
            raise ValueError("send a Content-Length")
        if int(length) > _MAX_BODY:
            self.close_connection = True
            raise ValueError("request too long")
        body = self.rfile.read(int(length))
        # Forms of other sites cannot send this type.
        kind = (self.headers.get("Content-Type") or "").split(";")[0]
        if kind.strip().lower() != "application/json":
            raise ValueError("send application/json")
        url = urlsplit(self.path)
        values = json.loads(body)
        if not isinstance(values, dict):
            raise ValueError("send an object")
        if url.path == "/api/label":
            self._send(self.viewer.set_label(values))
        elif (i := self._index(url.path, "/api/save_png/")) is not None:
            self._send(self.viewer.save_png(i, values))
        else:
            raise NotFoundError("no such page")


class Server(ThreadingHTTPServer):
    """Serves one viewer on this machine's loopback address only."""

    daemon_threads = True

    def __init__(self, viewer: Viewer, port: int = 8765):
        self.viewer = viewer
        self.page = (
            resources.files("frost_tools")
            .joinpath("static/index.html")
            .read_bytes()
        )
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def port(self) -> int:
        return self.server_address[1]

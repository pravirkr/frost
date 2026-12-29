"""Classifier scores and labels, and the choice of candidates by them."""

from __future__ import annotations

import csv
import datetime
import math
import re
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from frost_tools.schema import CutoutStore, as_float, cand_key

LABELS = ("real", "rfi", "ambiguous")
_LABEL_COLUMNS = (
    "cand_uid",
    "cand_id",
    "shard",
    "row_idx",
    "label",
    "note",
    "updated_utc",
)


# ---------------------------------------------------------------------------
# FETCH


class Scores:
    """Probabilities per model, and votes, by candidate id.

    Reads FETCH's `results_<model>.csv`, one model each, and tables with
    `prob_<model>` columns such as `fetch_summary.csv`.
    """

    def __init__(self, threshold: float = 0.5):
        self._threshold = threshold
        self._probs: dict[str, dict[str, float]] = {}
        self._votes: dict[str, int] = {}
        self.models: list[str] = []

    def read(self, path) -> None:
        path = Path(path)
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            names = reader.fieldnames or []
            single = "probability" in names
            if not single and not any(n.startswith("prob_") for n in names):
                raise ValueError(
                    f"{path}: no 'probability' or 'prob_<model>' column"
                )
            model = re.sub(r"^results_", "", path.stem)
            for line in reader:
                if single:
                    line[f"prob_{model}"] = line["probability"]
                self.add(line)

    def add(self, line: dict) -> None:
        """One row of a table with `prob_<model>` columns."""
        name = cand_key(line.get("cand_id") or line.get("candidate") or "")
        probs = self._probs.setdefault(name, {})
        for column, value in line.items():
            if column and column.startswith("prob_"):
                model, prob = column.removeprefix("prob_"), as_float(value)
                if not math.isfinite(prob):  # not scored
                    continue
                probs[model] = prob
                if model not in self.models:
                    self.models.append(model)
        votes = as_float(line.get("votes") or None)
        if math.isfinite(votes):
            self._votes[name] = int(votes)

    def of(self, name: str) -> dict:
        """`probs` by model, their mean `prob` and `votes`; empty for a
        candidate without scores."""
        probs = self._probs.get(name)
        if not probs:
            return {}
        votes = self._votes.get(name)
        if votes is None:
            votes = sum(p >= self._threshold for p in probs.values())
        return {
            "probs": probs,
            "prob": sum(probs.values()) / len(probs),
            "votes": votes,
        }


def join_scores(
    store: CutoutStore, paths=(), threshold: float = 0.5
) -> tuple[list[dict], list[str]]:
    """Scores of every candidate of a store, from its own catalogue and from
    score files, and the names of the models."""
    scores = Scores(threshold)
    for line in store.scores:
        if line:
            scores.add(line)
    for path in paths or ():
        scores.read(path)
    return [scores.of(name) for name in store.cand_ids], sorted(scores.models)


# ---------------------------------------------------------------------------
# Labels


def utc_now() -> str:
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    return now.isoformat(timespec="seconds").replace("+00:00", "Z")


class LabelStore:
    """Labels in an SQLite file, one row per candidate id."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        try:
            self._db = sqlite3.connect(
                self.path, timeout=30.0, check_same_thread=False
            )
        except sqlite3.OperationalError as error:
            raise OSError(
                f"Cannot write labels to {self.path} ({error}); "
                "choose another file with --labels-db"
            ) from error
        try:
            self._create()
        except sqlite3.DatabaseError as error:
            self._db.close()
            raise OSError(
                f"Cannot use {self.path} for labels ({error}); "
                "choose another file with --labels-db"
            ) from error

    def _create(self) -> None:
        # Write-ahead logging needs shared memory, which some network file
        # systems lack: SQLite then keeps, or is given, its older journal.
        try:
            self._db.execute("PRAGMA journal_mode=WAL").fetchone()
            self._db.execute("SELECT count(*) FROM sqlite_master").fetchone()
        except sqlite3.OperationalError:
            self._db.execute("PRAGMA journal_mode=DELETE").fetchone()
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS labels("
                "cand_uid INTEGER, cand_id TEXT PRIMARY KEY, shard TEXT, "
                "row_idx INTEGER, label TEXT, note TEXT, updated_utc TEXT)"
            )

    def set(
        self,
        cand_id: str,
        label: str,
        note: str = "",
        *,
        cand_uid: int | None = None,
        shard: str = "",
        row_idx: int = 0,
    ) -> None:
        """Label a candidate. An empty label with a note keeps the note; with
        neither, the candidate is forgotten."""
        if label and label not in LABELS:
            raise ValueError(f"Unknown label '{label}'")
        with self._lock, self._db:
            if not label and not note:
                self._db.execute(
                    "DELETE FROM labels WHERE cand_id = ?", (cand_id,)
                )
                return
            self._db.execute(
                "INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(cand_id) DO UPDATE SET "
                "cand_uid = excluded.cand_uid, shard = excluded.shard, "
                "row_idx = excluded.row_idx, label = excluded.label, "
                "note = excluded.note, updated_utc = excluded.updated_utc",
                (cand_uid, cand_id, shard, row_idx, label, note, utc_now()),
            )

    def all(self) -> dict[str, dict]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(_LABEL_COLUMNS)} FROM labels"
            ).fetchall()
        return {r[1]: dict(zip(_LABEL_COLUMNS, r, strict=True)) for r in rows}

    def close(self) -> None:
        with self._lock:
            self._db.close()


def read_labels(path) -> dict[str, str]:
    """Labels by candidate id, from a label database or its CSV export."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such label file: {path}")
    try:
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as f:
                return {
                    cand_key(line["cand_id"] or ""): line["label"] or ""
                    for line in csv.DictReader(f)
                }
        uri = f"{path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return dict(db.execute("SELECT cand_id, label FROM labels"))
    except KeyError as error:
        raise ValueError(f"{path}: no column {error}") from error
    except (csv.Error, sqlite3.DatabaseError) as error:
        raise ValueError(f"{path}: not a label file ({error})") from error


def parse_labels(text: str) -> tuple[str, ...]:
    """The labels of a comma-separated list, "unlabeled" among them."""
    wanted = tuple(x.strip() for x in text.split(",") if x.strip())
    unknown = set(wanted) - {*LABELS, "unlabeled"}
    if unknown:
        raise ValueError(f"--labels: unknown {', '.join(sorted(unknown))}")
    return wanted


# ---------------------------------------------------------------------------
# Choice


@dataclass
class Selection:
    """Conditions on candidates; those left at None do not apply.

    A candidate without the value a condition needs does not meet it.
    """

    snr_min: float | None = None
    dm_min: float | None = None
    dm_max: float | None = None
    beam: int | None = None
    subband_only: bool = False
    prob_min: float | None = None
    min_votes: int | None = None
    labels: tuple[str, ...] | None = None  # "unlabeled" for those without
    repeat_dm: float | None = None
    dm_tol: float = 0.05  # relative
    top: int | None = None

    def apply(
        self,
        columns: dict[str, np.ndarray],
        scores: list[dict] | None = None,
        labels: list[str] | None = None,
    ) -> np.ndarray:
        """Indices of the candidates that meet all conditions, in order. With
        `top`, those of highest S/N."""
        snr, dm = columns["snr_best"], columns["dm_best"]
        keep = np.ones(len(snr), dtype=bool)
        if self.snr_min is not None:
            keep &= snr >= self.snr_min
        if self.dm_min is not None:
            keep &= dm >= self.dm_min
        if self.dm_max is not None:
            keep &= dm <= self.dm_max
        if self.beam is not None:
            keep &= columns["beam_id"] == self.beam
        if self.subband_only:
            keep &= columns["subband_level"] > 0
        if self.repeat_dm is not None:
            keep &= np.abs(dm - self.repeat_dm) <= self.dm_tol * self.repeat_dm
        for limit, key in (
            (self.prob_min, "prob"),
            (self.min_votes, "votes"),
        ):
            if limit is not None:
                keep &= np.array(
                    [s.get(key, math.nan) >= limit for s in scores or ()]
                    or np.zeros(len(snr)),
                    dtype=bool,
                )
        if self.labels is not None:
            wanted = {"" if x == "unlabeled" else x for x in self.labels}
            keep &= np.array(
                [x in wanted for x in labels or [""] * len(snr)], dtype=bool
            )
        out = np.flatnonzero(keep)
        if self.top is not None and len(out) > self.top:
            order = np.argsort(-snr[out], kind="stable")[: self.top]
            out = np.sort(out[order])
        return out

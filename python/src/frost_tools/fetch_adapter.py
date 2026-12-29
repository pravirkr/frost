"""frost-fetch: FETCH on whole cutout files.

FETCH reads one file per candidate. `ConsolidatedFetchSequence` gives its
models the same arrays straight from consolidated files, and `frost-fetch
unpack` writes per-candidate files for tools that need them.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import detrend

from frost_tools.catalog import (
    Selection,
    join_scores,
    parse_labels,
    read_labels,
)
from frost_tools.schema import Cutout, CutoutStore

MODELS = "abcdefghijk"
_SUMMARY_COLUMNS = (
    "beam_id",
    "tcand_s",
    "mjd_top",
    "dm_best",
    "snr_best",
    "width_best",
    "width_ms",
    "members",
    "subband_level",
)
_WHOLE_NUMBERS = (
    "cand_uid",
    "beam_id",
    "width_best",
    "members",
    "subband_level",
)


# ---------------------------------------------------------------------------
# What the models read


def preprocess(freq_time: np.ndarray, dm_time: np.ndarray):
    """The planes of one candidate as FETCH's own DataGenerator makes them,
    step for step: (frequency, time) and (dm, time)."""
    ft = detrend(np.nan_to_num(np.asarray(freq_time, dtype=np.float32).T))
    dt = np.nan_to_num(np.array(dm_time, dtype=np.float32))
    # An empty plane divides by zero, and the NaN then become 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        ft /= np.std(ft)
        ft -= np.median(ft)
        dt /= np.std(dt)
        dt -= np.median(dt)
    ft[np.isnan(ft)] = 0.0
    dt[np.isnan(dt)] = 0.0
    return ft, dt


class ConsolidatedFetchSequence:
    """Batches of model input, in the order of the candidates.

    `sequence[i]` is a dict of `data_freq_time` and `data_dm_time`, each of
    shape (batch, 256, 256, 1). `inputs` is anything `CutoutStore` reads, or
    one that is open already.
    """

    def __init__(self, inputs, batch_size: int = 64):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._own = not isinstance(inputs, CutoutStore)
        self.store = CutoutStore(inputs) if self._own else inputs
        self.batch_size = batch_size

    def __len__(self) -> int:
        return -(-len(self.store) // self.batch_size)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        first = index * self.batch_size
        last = min(first + self.batch_size, len(self.store))
        planes = [
            preprocess(ft, dt)
            for ft, dt in self.store.planes(range(first, last))
        ]
        return {
            "data_freq_time": np.stack([ft for ft, _ in planes])[..., None],
            "data_dm_time": np.stack([dt for _, dt in planes])[..., None],
        }

    def close(self) -> None:
        if self._own:
            self.store.close()


# ---------------------------------------------------------------------------
# Per-candidate files


def write_candidate(cut: Cutout, path, channels: dict) -> None:
    """Write one candidate as frost's per-candidate files are, with what else
    is known of it as further attributes. `channels` is that of
    `CutoutStore.channels`. The channel masks of its gulps stay behind; only
    the static mask goes along."""
    path = Path(path)
    meta, beam = cut.meta, cut.beam
    low, high = cut.band
    top = (cut.full_band or cut.band)[1]
    delay = cut.disp_const * cut.dm * (high**-2 - top**-2)
    attrs = {
        k: v
        for k, v in cut.attrs.items()
        if k not in ("n_valid", "tsamp_raw_s", "nchans_raw")
        and not k.endswith("_mhz")
    }
    step = channels["step"]
    attrs |= {k: v for k, v in beam.items() if k != "tstart_mjd"}
    attrs |= {
        k: v
        for k, v in meta.items()
        if k not in ("cand_id", "dm", "snr") and v is not None
    }
    attrs |= {
        "layout": "per-candidate",
        "cand_id": cut.cand_id,
        "fch1": high - (0.5 * step),
        "foff": -step,
        "nchans": round((high - low) / step),
        "tsamp": cut.tsamp_raw,
        "tstart": float(beam.get("tstart_mjd", np.nan)),
        "tcand": meta["tcand_s"] + delay,
        "dm": cut.dm,
        "dm_opt": -1.0,
        "dm_wide": meta["dm"],
        "snr": cut.snr,
        "snr_opt": -1.0,
        "snr_wide": meta["snr"],
        "width": cut.width,
        "ibeam": int(meta["beam_id"]),
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        _write_file(tmp, cut, attrs, channels)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_file(path: Path, cut: Cutout, attrs: dict, channels: dict) -> None:
    with h5py.File(path, "w", locking=False) as f:
        f.attrs.update(attrs)
        planes = {
            "data_freq_time": (cut.ft, ("time", "frequency")),
            "data_dm_time": (cut.dmt, ("dm", "time")),
            "data_freq_time_full": (cut.full, ("time", "frequency")),
            "data_zerodm_time": (cut.zerodm, ("time",)),
        }
        for name, (plane, axes) in planes.items():
            if plane is not None:
                f[name] = plane
                for i, axis in enumerate(axes):
                    f[name].dims[i].label = axis
        f["geometry/chan_freqs_mhz"] = channels["freqs"]
        f["geometry/static_kill_mask"] = channels["static"]


def unpack(store: CutoutStore, indices, out_dir) -> int:
    """Write candidates of consolidated files to `<cand_id>.h5` each."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for index in indices:
        channels = store.channels(index)
        if channels is None:
            raise ValueError(
                f"{store.locate(index)[0]} is a per-candidate file already"
            )
        cut = store.read(index)
        write_candidate(cut, out_dir / f"{cut.cand_id}.h5", channels)
        count += 1
    return count


# ---------------------------------------------------------------------------
# Scoring


def load_models(names, gpu_id: str | None = None) -> dict:
    """FETCH models by letter. The visible GPUs stay as they are, unless
    `gpu_id` names others ("-1": none)."""
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu_id == "-1" else gpu_id
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
        from fetch.utils import get_model
    except ImportError as error:
        raise OSError(
            f"FETCH does not run in this Python environment: {error}"
        ) from error
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    return {name: get_model(name) for name in names}


def score(store: CutoutStore, models: dict, batch_size=64, chunk_size=256):
    """Probability of an astrophysical pulse, per model, for every candidate.
    The files are read and prepared once for all models."""
    chunks = ConsolidatedFetchSequence(store, chunk_size)
    out = {name: np.empty(len(store)) for name in models}
    for i in range(len(chunks)):
        inputs, first = chunks[i], i * chunk_size
        for name, model in models.items():
            p = np.asarray(
                model.predict(inputs, batch_size=batch_size, verbose=0)
            )
            out[name][first : first + len(p)] = p[:, 1]
    return out


def write_results(store: CutoutStore, probs: dict, threshold, out_dir):
    """`results_<model>.csv` as FETCH writes them, and `fetch_summary.csv`,
    which has one row per candidate, best first. Returns the votes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    votes = np.zeros(len(store), dtype=np.int64)
    for name, p in probs.items():
        accepted = p >= threshold
        votes += accepted
        path = out_dir / f"results_{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["", "candidate", "probability", "label"])
            for i, cand_id in enumerate(store.cand_ids):
                row = [i, f"{cand_id}.h5", float(p[i]), float(accepted[i])]
                writer.writerow(row)

    def value(column, i):
        x = store.columns[column][i].item()
        if x != x:
            return ""
        return int(x) if column in _WHOLE_NUMBERS else x

    order = np.lexsort((-store.columns["snr_best"], -votes))
    path = out_dir / "fetch_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["cand_uid", "cand_id", "shard", "shard_idx", *_SUMMARY_COLUMNS]
            + [f"prob_{name}" for name in probs]
            + ["votes"]
        )
        for i in order.tolist():
            shard, row = store.locate(i)
            writer.writerow(
                [value("cand_uid", i), store.cand_ids[i], shard.resolve(), row]
                + [value(column, i) for column in _SUMMARY_COLUMNS]
                + [float(p[i]) for p in probs.values()]
                + [int(votes[i])]
            )
    return votes


# ---------------------------------------------------------------------------
# Command line


def _predict(args) -> int:
    names = list(dict.fromkeys(args.models))
    needed = min(2, len(names)) if args.min_votes is None else args.min_votes
    if needed > len(names):
        raise ValueError(f"--min-votes {needed} with {len(names)} model(s)")
    with CutoutStore(args.input, recursive=args.recursive) as store:
        if len(store) == 0:
            raise ValueError("there are no candidates in the input")
        if args.export_accepted and (path := store.per_candidate_file()):
            raise ValueError(
                f"--export-accepted: {path} is a per-candidate file already"
            )
        models = load_models(names, args.gpu_id)
        start = time.monotonic()
        probs = score(store, models, args.batch_size, args.chunk_size)
        seconds = time.monotonic() - start
        votes = write_results(store, probs, args.prob_thresh, args.out_dir)
        accepted = np.flatnonzero(votes >= needed)
        print(
            f"{len(store)} candidates scored with {len(names)} model(s) in "
            f"{seconds:.1f} s; {len(accepted)} have {needed} or more votes"
        )
        print(args.out_dir / "fetch_summary.csv")
        if args.export_accepted:
            chosen = accepted.tolist()
            unpack(store, chosen, args.out_dir / "accepted_h5")
            print(args.out_dir / "accepted_h5")
    return 0


def _unpack(args) -> int:
    wanted = parse_labels(args.labels)
    with CutoutStore(args.input, recursive=args.recursive) as store:
        scores, _ = join_scores(store)
        labels = None
        if args.labels_csv:
            known = read_labels(args.labels_csv)
            labels = [known.get(name, "") for name in store.cand_ids]
        chosen = Selection(
            snr_min=args.snr_min,
            top=args.top,
            labels=wanted if labels else None,
        ).apply(store.columns, scores, labels)
        count = unpack(store, chosen.tolist(), args.out_dir)
    print(f"{count} candidates written to {args.out_dir}")
    return 0


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frost-fetch",
        description="Classify the candidate cutouts of frost with FETCH.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "input",
        nargs="+",
        help="manifest, .h5 files, a directory of them or a CSV catalogue",
    )
    common.add_argument(
        "--recursive", action="store_true", help="search directories in depth"
    )
    common.add_argument("--out-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser(
        "predict",
        parents=[common],
        help="score candidates; needs tensorflow and fetch",
    )
    predict.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=["a", "b", "c"],
        metavar="LETTER",
        help="FETCH models, a to k [a b c]",
    )
    predict.add_argument("--batch-size", type=_positive, default=64)
    predict.add_argument(
        "--chunk-size",
        type=_positive,
        default=256,
        help="candidates in memory at a time [256]",
    )
    predict.add_argument(
        "--prob-thresh",
        type=float,
        default=0.5,
        help="probability from which a model votes for a candidate [0.5]",
    )
    predict.add_argument(
        "--min-votes",
        type=_positive,
        help="votes an accepted candidate needs [2, or 1 with one model]",
    )
    predict.add_argument(
        "--export-accepted",
        action="store_true",
        help="write accepted candidates to accepted_h5/, a file each",
    )
    predict.add_argument(
        "--gpu-id",
        help="GPU to use, -1 for none [those of CUDA_VISIBLE_DEVICES]",
    )
    predict.set_defaults(run=_predict)

    out = commands.add_parser(
        "unpack", parents=[common], help="write candidates to a file each"
    )
    out.add_argument(
        "--top", type=_positive, metavar="N", help="the N of highest S/N"
    )
    out.add_argument("--snr-min", type=float)
    out.add_argument(
        "--labels-csv", metavar="CSV", help="labels exported by frost-view"
    )
    out.add_argument(
        "--labels",
        default="real",
        metavar="LIST",
        help="which of --labels-csv to write [real]",
    )
    out.set_defaults(run=_unpack)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError) as error:
        print(f"frost-fetch: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

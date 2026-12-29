"""frost-plot: diagnostic plots of candidate cutouts."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path

import matplotlib
import numpy as np

from frost_tools.catalog import (
    Selection,
    join_scores,
    parse_labels,
    read_labels,
)
from frost_tools.plotter import Style, gallery_item, save_plot, write_gallery
from frost_tools.schema import CutoutStore, FileCache

_CHUNK = 16  # candidates a worker takes at a time
_cache: FileCache | None = None  # a worker process's


def _render_in_worker(path, jobs, style, thumbnails):
    global _cache
    if _cache is None:
        _cache = FileCache()
    return _render_chunk(_cache, path, jobs, style, thumbnails)


def _render_chunk(cache, path, jobs, style, thumbnails):
    """Plot candidates of one file. A bad one does not stop the others."""
    items, errors = [], []
    for row, known, scores, label, out in jobs:
        try:
            cut = cache.get(path).read(row, known)
            thumb = save_plot(cut, out, style, scores, label, thumbnails)
            if thumbnails:
                items.append(gallery_item(cut, Path(out).name, thumb, scores))
        except Exception as error:
            errors.append(f"{path} [{row}]: {error}")
    return len(jobs) - len(errors), items, errors


def _chunks(store, chosen, scores, labels, out_dir):
    """Candidates of one file together, so that few files are opened."""
    order = chosen[np.argsort(store.file_of[chosen], kind="stable")]
    chunk, last = [], None
    for index in order.tolist():
        path, row = store.locate(index)
        if chunk and (path != last or len(chunk) == _CHUNK):
            yield last, chunk
            chunk = []
        name = store.cand_ids[index]
        chunk.append(
            (
                row,
                store.known(index),
                scores[index],
                labels.get(name, ""),
                str(out_dir / f"{name}.png"),
            )
        )
        last = path
    if chunk:
        yield last, chunk


def _run(chunks, workers, style, thumbnails):
    if workers == 1:
        with closing(FileCache()) as cache:
            for path, jobs in chunks:
                yield _render_chunk(cache, path, jobs, style, thumbnails)
        return
    # Not forked: libhdf5 and OpenMP are in use already.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [
            pool.submit(_render_in_worker, path, jobs, style, thumbnails)
            for path, jobs in chunks
        ]
        for future in as_completed(futures):
            yield future.result()


def _style(args) -> Style:
    return Style(
        cmap=args.cmap,
        dark=args.dark,
        dpi=args.dpi,
        sigma=tuple(args.clip_sigma) if args.clip_sigma else None,
    )


def _labels(args) -> dict[str, str]:
    path = args.labels_db or args.labels_csv
    return read_labels(path) if path else {}


def _show(args) -> int:
    with CutoutStore(args.input, recursive=args.recursive) as store:
        if not 0 <= args.index < len(store):
            raise IndexError(
                f"--index {args.index}: there are {len(store)} candidates"
            )
        scores, _ = join_scores(store, args.fetch_csv)
        cut = store.read(args.index)
        out = args.save or Path(f"{cut.cand_id}.png")
        save_plot(
            cut,
            out,
            _style(args),
            scores[args.index],
            _labels(args).get(cut.cand_id, ""),
        )
    print(out)
    return 0


def _batch(args) -> int:
    start = time.monotonic()
    labels = _labels(args)
    wanted = None
    if args.labels:
        if not (args.labels_db or args.labels_csv):
            raise ValueError("--labels needs --labels-db or --labels-csv")
        wanted = parse_labels(args.labels)
    with CutoutStore(args.input, recursive=args.recursive) as store:
        scores, models = join_scores(store, args.fetch_csv)
        if not models and (
            args.prob_min is not None or args.min_votes is not None
        ):
            raise ValueError("--prob-min and --min-votes need --fetch-csv")
        chosen = Selection(
            snr_min=args.snr_min,
            dm_min=args.dm_min,
            dm_max=args.dm_max,
            beam=args.beam,
            subband_only=args.subband_only,
            prob_min=args.prob_min,
            min_votes=args.min_votes,
            labels=wanted,
            repeat_dm=args.repeat_dm,
            dm_tol=args.dm_tol,
            top=args.top,
        ).apply(
            store.columns, scores, [labels.get(x, "") for x in store.cand_ids]
        )
        total = len(store)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        chunks = list(_chunks(store, chosen, scores, labels, args.out_dir))
    done, items, errors = 0, [], []
    for count, more, failed in _run(
        chunks, args.workers, _style(args), args.html_gallery
    ):
        done += count
        items += more
        errors += failed
    if args.html_gallery:
        write_gallery(items, args.out_dir / "gallery.html")
    for error in errors:
        print(f"frost-plot: {error}", file=sys.stderr)
    seconds = time.monotonic() - start
    print(
        f"{done} of {total} candidates plotted to {args.out_dir} "
        f"in {seconds:.1f} s"
    )
    return 1 if errors else 0


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _colormap(value: str) -> str:
    if value not in matplotlib.colormaps:
        raise argparse.ArgumentTypeError(f"no colour map '{value}'")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frost-plot", description="Plot the candidate cutouts of frost."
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
    common.add_argument("--dpi", type=_positive, default=120)
    common.add_argument(
        "--cmap",
        type=_colormap,
        default="inferno",
        help="matplotlib colour map [inferno]",
    )
    common.add_argument("--dark", action="store_true", help="dark background")
    common.add_argument(
        "--clip-sigma",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="colour limits in noise sigma, instead of percentiles 1 to 99.5",
    )
    common.add_argument(
        "--fetch-csv",
        nargs="+",
        metavar="CSV",
        help="FETCH results: results_<model>.csv files or fetch_summary.csv",
    )
    source = common.add_mutually_exclusive_group()
    source.add_argument(
        "--labels-db", metavar="FILE", help="label database of frost-view"
    )
    source.add_argument(
        "--labels-csv", metavar="CSV", help="labels exported by frost-view"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser(
        "show", parents=[common], help="plot one candidate"
    )
    show.add_argument(
        "--index", type=int, default=0, help="which one, from 0 [0]"
    )
    show.add_argument(
        "--save", type=Path, metavar="FILE", help="[<cand_id>.png]"
    )
    show.set_defaults(run=_show)

    batch = commands.add_parser(
        "batch", parents=[common], help="plot many candidates"
    )
    batch.add_argument("--out-dir", type=Path, required=True)
    batch.add_argument("--snr-min", type=float)
    batch.add_argument("--dm-min", type=float)
    batch.add_argument("--dm-max", type=float)
    batch.add_argument("--beam", type=int, help="beam number, from 1")
    batch.add_argument(
        "--subband-only",
        action="store_true",
        help="only candidates strongest in part of the band",
    )
    batch.add_argument(
        "--top", type=_positive, metavar="N", help="the N of highest S/N"
    )
    batch.add_argument(
        "--prob-min", type=float, help="lowest mean probability of the models"
    )
    batch.add_argument(
        "--min-votes", type=int, help="fewest models that accept it"
    )
    batch.add_argument(
        "--labels",
        metavar="LIST",
        help="labels to plot, such as real,ambiguous or unlabeled",
    )
    batch.add_argument(
        "--repeat-dm", type=float, metavar="DM", help="only near this DM"
    )
    batch.add_argument(
        "--dm-tol",
        type=float,
        default=0.05,
        help="how near, as a fraction of --repeat-dm [0.05]",
    )
    batch.add_argument(
        "--workers",
        type=_positive,
        default=min(4, os.cpu_count() or 1),
        help="processes [4, or the number of CPUs if fewer]",
    )
    batch.add_argument(
        "--html-gallery",
        action="store_true",
        help="also write gallery.html, a sortable page of thumbnails",
    )
    batch.set_defaults(run=_batch)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, IndexError) as error:
        print(f"frost-plot: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
